import socket
import json
import time
import threading
from collections import deque
import ssl
import base64
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad
from Crypto.Random import get_random_bytes
import paho.mqtt.client as mqtt


from supabase import create_client, Client

######### config ##############

LAPTOP_BIND_ADDRESS = "0.0.0.0"
LAPTOP_LISTEN_PORT = 9000

ULTRA96_SERVER_ADDRESS = "127.0.0.1"
ULTRA96_SERVER_PORT = 8888

MQTT_BROKER_ADDRESS = "127.0.0.1"
MQTT_BROKER_PORT = 1883
MQTT_TOPIC_GESTURE_RESULTS = "cg4002/gesture/results"

INFERENCE_WINDOW_SIZE_SAMPLES = 50

TLS_CERTIFICATE_FILE = "server.crt"
TLS_PRIVATE_KEY_FILE = "server.key"

HAND_DEVICE_ID = 1
LEG_DEVICE_ID = 2

MQTT_ENCRYPT_PAYLOAD = True
MQTT_SECRET_KEY = b'12345678901234567890123456789012'

# --- SUPABASE CONFIG ---
SUPABASE_URL = "https://sdffomhdncwbtbnhoexr.supabase.co"
SUPABASE_KEY = "sb_publishable_h5vWgAwoGPNSr_2keMLYpQ_YbgKpofO"
supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# --- DATA COLLECTION GLOBALS ---
current_action = "none"
action_count = 0
action_lock = threading.Lock()

#actual threshold to use
#HAND_TRIGGER_THRESHOLD = 3000  # Hand is scaled by 1000
#LEG_TRIGGER_THRESHOLD = 1000    # Leg is scaled by 100 

HAND_TRIGGER_THRESHOLD = 1000  # Hand is scaled by 1000
LEG_TRIGGER_THRESHOLD = 500    # Leg is scaled by 100 

######## shared states ###########

stop_program_event = threading.Event()

hand_samples = deque(maxlen=INFERENCE_WINDOW_SIZE_SAMPLES)
leg_samples  = deque(maxlen=INFERENCE_WINDOW_SIZE_SAMPLES)
hand_lock = threading.Lock()
leg_lock = threading.Lock()

fused_window = deque(maxlen=INFERENCE_WINDOW_SIZE_SAMPLES)
fused_lock = threading.Lock()

fusion_condition = threading.Condition()
inflight_request_event = threading.Event()

device_sockets_lock = threading.Lock()
device_sockets = {
    HAND_DEVICE_ID: None,
    LEG_DEVICE_ID: None,
}

stats_lock = threading.Lock()
total_packets = 0
total_bytes = 0

print_control_lock = threading.Lock()
print_packets_remaining = 0
print_only_device_id = None

window_counter_lock = threading.Lock()
window_counter = 0

########### functions ###########

def send_json_line(tcp_socket, message_dictionary):
    if tcp_socket is None:
        return
    data = (json.dumps(message_dictionary) + "\n").encode("utf-8")
    tcp_socket.sendall(data)

def safe_close(sock):
    if sock is None: return
    try: sock.shutdown(socket.SHUT_RDWR)
    except Exception: pass
    try: sock.close()
    except Exception: pass

def maybe_print_received_packet(message_dictionary):
    global print_packets_remaining
    with print_control_lock:
        if print_packets_remaining <= 0: return
        if print_only_device_id is not None:
            if int(message_dictionary.get("device_id", -1)) != int(print_only_device_id): return
        print_packets_remaining -= 1
    print("[packet]", message_dictionary)

def send_command_to_device(device_id, cmd, ms=None):
    with device_sockets_lock:
        sock = device_sockets.get(device_id)
    if sock is None:
        print(f"[laptop] cannot send {cmd}: device {device_id} not connected")
        return
    pkt = {"type": "cmd", "cmd": cmd}
    if ms is not None: pkt["ms"] = ms
    try: send_json_line(sock, pkt)
    except Exception as e: print(f"[laptop] failed sending cmd to device {device_id}: {e}")

def encrypt_mqtt_payload_dict(data_dict):
    raw_json = json.dumps(data_dict).encode("utf-8")
    iv = get_random_bytes(16)
    cipher = AES.new(MQTT_SECRET_KEY, AES.MODE_CBC, iv)
    encrypted_bytes = cipher.encrypt(pad(raw_json, AES.block_size))
    combined = iv + encrypted_bytes
    return base64.b64encode(combined).decode("utf-8")

def mqtt_publish_gesture(mqtt_client_object, payload_dict: dict):
    encrypted_str = encrypt_mqtt_payload_dict(payload_dict)
    mqtt_client_object.publish(MQTT_TOPIC_GESTURE_RESULTS, encrypted_str, qos=0)

# --- BACKGROUND SUPABASE UPLOADER ---
def upload_to_supabase(data_window, action_label):
    global action_count
    try:
        # Fused Array Layout (18 items):
        # [0-5: h_ax..h_gz] [6-7: h_pitch, h_roll] [8: hall] [9: fsr] 
        # [10-15: l_ax..l_gz] [16-17: l_pitch, l_roll]
        
        fsr_sum = sum(row[9] for row in data_window)  
        hall_start = data_window[0][8]   # First frame's hall state
        hall_end = data_window[-1][8]    # Last frame's hall state
        
        db_row = {
            "action": action_label,
            "fsr_avg": fsr_sum / len(data_window),
            "hall_state_start": hall_start,
            "hall_state_end": hall_end
        }
        
        # Unpack the 50 samples into the flat table schema
        for i, row in enumerate(data_window):
            idx = i + 1
            # Hand Data
            db_row[f"hand_ax{idx}"] = row[0]
            db_row[f"hand_ay{idx}"] = row[1]
            db_row[f"hand_az{idx}"] = row[2]
            db_row[f"hand_gx{idx}"] = row[3]
            db_row[f"hand_gy{idx}"] = row[4]
            db_row[f"hand_gz{idx}"] = row[5]
            db_row[f"hand_pitch{idx}"] = row[6]
            db_row[f"hand_roll{idx}"] = row[7]
            
            # Leg Data
            db_row[f"foot_ax{idx}"] = row[10]
            db_row[f"foot_ay{idx}"] = row[11]
            db_row[f"foot_az{idx}"] = row[12]
            db_row[f"foot_gx{idx}"] = row[13]
            db_row[f"foot_gy{idx}"] = row[14]
            db_row[f"foot_gz{idx}"] = row[15]
            db_row[f"foot_pitch{idx}"] = row[16]
            db_row[f"foot_roll{idx}"] = row[17]
            
        res = supabase.table("movement_data_17mar").insert(db_row).execute()
        
        with action_lock:
            action_count += 1
            print(f"\n[SUPABASE] Successfully saved '{action_label}', (Progress: {action_count}/100)\ncmd> ", end="")
            
    except Exception as e:
        print(f"\n[SUPABASE] Upload failed: {e}\ncmd> ", end="")

######## Threads ###########

def ultra96_receiver_thread(ultra96_socket, mqtt_client_object):
    buffer = ""
    ultra96_socket.settimeout(1.0)
    while not stop_program_event.is_set():
        try: chunk = ultra96_socket.recv(4096)
        except socket.timeout: continue
        except Exception as e:
            stop_program_event.set()
            with fusion_condition: fusion_condition.notify_all()
            break
        if not chunk:
            stop_program_event.set()
            with fusion_condition: fusion_condition.notify_all()
            break
        
        buffer += chunk.decode("utf-8", errors="ignore")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            if not line.strip(): continue
            try: response = json.loads(line)
            except json.JSONDecodeError: continue
            
            if response.get("type") == "inference_response":
                mqtt_payload = {
                    "type": "gesture_result",
                    "frame_id": response.get("frame_id"),
                    "gesture_id": response.get("gesture_id"),
                    "confidence": response.get("confidence"),
                }
                mqtt_publish_gesture(mqtt_client_object, mqtt_payload)
            
            inflight_request_event.clear()
            with fusion_condition: fusion_condition.notify_all()

def esp32_receiver_thread(tls_sock, assigned_device_id):
    global total_packets, total_bytes
    buffer = ""
    tls_sock.settimeout(1.0)
    print(f"[laptop] receiver started for device_id={assigned_device_id}")
    
    while not stop_program_event.is_set():
        try: chunk = tls_sock.recv(4096)
        except socket.timeout: continue
        except (ConnectionResetError, OSError, ssl.SSLError) as e:
            print(f"[laptop] device {assigned_device_id} disconnected (recv error): {e}")
            break
            
        if not chunk: 
            print(f"[laptop] device {assigned_device_id} disconnected (eof)")
            break
        
        with stats_lock: total_bytes += len(chunk)
        buffer += chunk.decode("utf-8", errors="ignore")
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            if not line.strip(): continue
            try: msg = json.loads(line)
            except json.JSONDecodeError: continue
            
            maybe_print_received_packet(msg)
            if msg.get("type") != "data": continue
            with stats_lock: total_packets += 1

            dev = int(msg.get("device_id", -1))
            if dev != assigned_device_id: continue
            
            ax = msg.get("ax"); ay = msg.get("ay"); az = msg.get("az")
            gx = msg.get("gx"); gy = msg.get("gy"); gz = msg.get("gz")
            pitch = msg.get("pitch", 0.0) 
            roll = msg.get("roll", 0.0)

            if dev == HAND_DEVICE_ID:
                hall = msg.get("hall", 0); fsr  = msg.get("fsr", 0)
                feat = [ax, ay, az, gx, gy, gz, pitch, roll, hall, fsr]
                with hand_lock: hand_samples.append(feat)
            else:
                feat = [ax, ay, az, gx, gy, gz, pitch, roll]
                with leg_lock: leg_samples.append(feat)

            with fusion_condition: fusion_condition.notify_all()

    with device_sockets_lock:
        if device_sockets.get(assigned_device_id) is tls_sock:
            device_sockets[assigned_device_id] = None
    safe_close(tls_sock)
    with fusion_condition: fusion_condition.notify_all()
    print(f"[laptop] receiver exited for device_id={assigned_device_id}")


def read_one_json_line(sock, timeout_s=5.0):
    sock.settimeout(0.5)
    start = time.time()
    buf = ""
    while time.time() - start < timeout_s and not stop_program_event.is_set():
        try: chunk = sock.recv(4096)
        except socket.timeout: continue
        if not chunk: return None
        buf += chunk.decode("utf-8", errors="ignore")
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if not line.strip(): continue
            try: return json.loads(line)
            except json.JSONDecodeError: continue
    return None

def accept_esp32_loop(server_sock, tls_context):
    print("[laptop] accepting esp32 TLS connections")
    while not stop_program_event.is_set():
        try: raw, addr = server_sock.accept()
        except OSError: break
        try: tls_sock = tls_context.wrap_socket(raw, server_side=True)
        except Exception as e:
            print("[laptop] TLS wrap failed:", e)
            safe_close(raw)
            continue

        print("[laptop] esp32 connected from", addr, "sending START to trigger data...")

        try: send_json_line(tls_sock, {"type": "cmd", "cmd": "START"})
        except Exception as e:
            print("[laptop] failed to send START:", e)
            safe_close(tls_sock)
            continue

        print("[laptop] waiting for first data packet to identify device_id...")
        
        first = read_one_json_line(tls_sock, timeout_s=10.0)
        if not first:
            print("[laptop] cant not identify device (no json), closing")
            safe_close(tls_sock)
            continue
        
        dev = int(first.get("device_id", -1))
        if dev not in (HAND_DEVICE_ID, LEG_DEVICE_ID):
            print("[laptop] unknown device_id", dev, "closing")
            safe_close(tls_sock)
            continue
        
        with device_sockets_lock:
            old = device_sockets.get(dev)
            device_sockets[dev] = tls_sock
            
        if old is not None: 
            print(f"[laptop] device {dev} reconnected; closing old socket")
            safe_close(old)

        if first.get("type") == "data":
            try:
                ax = first.get("ax"); ay = first.get("ay"); az = first.get("az")
                gx = first.get("gx"); gy = first.get("gy"); gz = first.get("gz")
                pitch = first.get("pitch", 0.0)
                roll = first.get("roll", 0.0)

                if dev == HAND_DEVICE_ID:
                    hall = first.get("hall", 0); fsr  = first.get("fsr", 0)
                    with hand_lock: hand_samples.append([ax, ay, az, gx, gy, gz, pitch, roll, hall, fsr])
                else:
                    with leg_lock: leg_samples.append([ax, ay, az, gx, gy, gz, pitch, roll])
            except Exception: pass

        print(f"[laptop] identified device_id={dev} ({'hand' if dev==1 else 'leg'})")
        threading.Thread(target=esp32_receiver_thread, args=(tls_sock, dev), daemon=True).start()
        with fusion_condition: fusion_condition.notify_all()

def fuse_and_send_thread(ultra96_socket):
    global window_counter
    
    # Track previous values for BOTH hand and leg
    prev_hax, prev_hay, prev_haz = 0, 0, 0
    prev_lax, prev_lay, prev_laz = 0, 0, 0
    prev_hall = 0
    
    is_recording = False
    recording_buffer = []
    cooldown = 0

    while not stop_program_event.is_set():
        with fusion_condition:
            fusion_condition.wait(timeout=0.5)

        if stop_program_event.is_set(): break
        
        while not stop_program_event.is_set():
            if inflight_request_event.is_set(): break
            
            with device_sockets_lock:
                hand_ok = device_sockets[HAND_DEVICE_ID] is not None
                leg_ok  = device_sockets[LEG_DEVICE_ID] is not None
            if not (hand_ok and leg_ok): break

            with hand_lock:
                if not hand_samples: break
                hf = hand_samples.popleft()
            with leg_lock:
                if not leg_samples: break
                lf = leg_samples.popleft()

            fused_features = hf + lf  
            
            # --- DATA COLLECTION TRIGGER LOGIC ---
            # Extract hand AND leg accelerations
            hax, hay, haz = hf[0], hf[1], hf[2]
            hall = hf[8] # Changed to 8 because of pitch/roll additions
            lax, lay, laz = lf[0], lf[1], lf[2] 
            
            if cooldown > 0:
                cooldown -= 1
            else:
                with action_lock:
                    active_action = current_action

                if not is_recording and active_action != "none":
                    # Calculate delta for both hand and leg
                    hand_delta = abs(hax - prev_hax) + abs(hay - prev_hay) + abs(haz - prev_haz)
                    leg_delta = abs(lax - prev_lax) + abs(lay - prev_lay) + abs(laz - prev_laz)

                    #hall_triggered = (hall != prev_hall)
                    
                    # If EITHER the hand OR the leg spikes above their specific thresholds, trigger
                    if hand_delta > HAND_TRIGGER_THRESHOLD or leg_delta > LEG_TRIGGER_THRESHOLD:
                        #if hall_triggered:
                        #    trigger_source = "HALL SENSOR"
                        if hand_delta > HAND_TRIGGER_THRESHOLD:
                            trigger_source = "HAND"
                        else:
                            trigger_source = "LEG"
                            
                        print(f"\n[TRIGGER] Big {trigger_source} movement detected. Recording 50 samples for '{active_action}'...")
                        is_recording = True
                        recording_buffer = []
                
                if is_recording:
                    recording_buffer.append(fused_features)
                    if len(recording_buffer) == INFERENCE_WINDOW_SIZE_SAMPLES:
                        upload_data = list(recording_buffer)
                        threading.Thread(target=upload_to_supabase, args=(upload_data, active_action), daemon=True).start()
                        is_recording = False
                        cooldown = 25 
            
            # Save current values for the next loop
            prev_hax, prev_hay, prev_haz = hax, hay, haz
            prev_lax, prev_lay, prev_laz = lax, lay, laz
            prev_hall = hall
            # ------------------------------------

            # --- SEND TO ULTRA96 LOGIC ---
            with fused_lock:
                fused_window.append(fused_features)
                if len(fused_window) < INFERENCE_WINDOW_SIZE_SAMPLES: continue
                window_copy = list(fused_window)
                fused_window.clear()

            with window_counter_lock:
                window_counter += 1
                frame_id = window_counter

            req = {
                "type": "inference_request",
                "frame_id": frame_id,
                "sensor_window": window_copy,
            }

            try:
                send_json_line(ultra96_socket, req)
                inflight_request_event.set()
            except Exception as e:
                print(f"[laptop] Ultra96 send error: {e}")
                stop_program_event.set()
                with fusion_condition: fusion_condition.notify_all()
                break

################## print stats #####################

stats_prev_t = time.time()
stats_prev_p = 0
stats_prev_b = 0

def print_stats_once():
    global stats_prev_t, stats_prev_p, stats_prev_b
    with stats_lock:
        p = total_packets; b = total_bytes
    now = time.time()
    dt = max(now - stats_prev_t, 1e-6)
    pps = (p - stats_prev_p) / dt
    kbps = ((b - stats_prev_b) * 8) / (dt * 1000)
    stats_prev_t = now; stats_prev_p = p; stats_prev_b = b
    print(f"[stats] pps={pps:.1f} kbps={kbps:.2f} total_packets={p} total_bytes={b}")

def main():
    global print_packets_remaining, print_only_device_id, current_action, action_count

    print("[laptop] starting pipeline")

    ultra96_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        ultra96_socket.connect((ULTRA96_SERVER_ADDRESS, ULTRA96_SERVER_PORT))
        print("[laptop] connected to ultra96")
    except:
        print("[laptop] WARNING: Ultra96 not found. Running anyway for data collection...")

    mqtt_client = mqtt.Client()
    try:
        mqtt_client.connect(MQTT_BROKER_ADDRESS, MQTT_BROKER_PORT, keepalive=60)
        mqtt_client.loop_start()
        print("[laptop] connected to mqtt broker")
    except:
        print("[laptop] WARNING: MQTT not found. Running anyway...")

    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((LAPTOP_BIND_ADDRESS, LAPTOP_LISTEN_PORT))
    server_sock.listen(5)
    print("[laptop] listening for esp32 on", (LAPTOP_BIND_ADDRESS, LAPTOP_LISTEN_PORT))

    tls_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls_context.load_cert_chain(TLS_CERTIFICATE_FILE, TLS_PRIVATE_KEY_FILE)

    threading.Thread(target=ultra96_receiver_thread, args=(ultra96_socket, mqtt_client), daemon=True).start()
    threading.Thread(target=fuse_and_send_thread, args=(ultra96_socket,), daemon=True).start()
    threading.Thread(target=accept_esp32_loop, args=(server_sock, tls_context), daemon=True).start()

    print("\n--- NEW COMMANDS FOR DATA COLLECTION ---")
    print("action <name> : Set current action and reset counter (e.g. 'action punch')")
    print("action none   : Stop collecting data")
    print("----------------------------------------")
    print("h: haptic | s: stop stream | r: start stream")
    print("p: print 1 | p10: print 10 | stats: show kbps | q: quit\n")

    try:
        while not stop_program_event.is_set():
            user_input = input("cmd> ").strip()

            if user_input.startswith("action "):
                label = user_input.split(" ", 1)[1]
                with action_lock:
                    current_action = label
                    action_count = 0
                print(f"[UI] Target action set to '{label}'. \nPerform the movement to trigger auto-recording! (Aiming for 100 times)")

            elif user_input == "h": send_command_to_device(HAND_DEVICE_ID, "HAPTIC", 80)
            elif user_input == "s":
                send_command_to_device(HAND_DEVICE_ID, "STOP")
                send_command_to_device(LEG_DEVICE_ID, "STOP")
            elif user_input == "r":
                send_command_to_device(HAND_DEVICE_ID, "START")
                send_command_to_device(LEG_DEVICE_ID, "START")
            elif user_input == "p":
                with print_control_lock: print_packets_remaining = 1; print_only_device_id = None
            elif user_input == "p1":
                with print_control_lock: print_packets_remaining = 1; print_only_device_id = HAND_DEVICE_ID
            elif user_input == "p2":
                with print_control_lock: print_packets_remaining = 1; print_only_device_id = LEG_DEVICE_ID
            elif user_input == "p10":
                with print_control_lock: print_packets_remaining = 10; print_only_device_id = None
            elif user_input == "stats": print_stats_once()
            elif user_input == "q":
                stop_program_event.set()
                with fusion_condition: fusion_condition.notify_all()
                break

    finally:
        stop_program_event.set()
        with fusion_condition: fusion_condition.notify_all()
        with device_sockets_lock:
            for dev, s in device_sockets.items():
                safe_close(s)
                device_sockets[dev] = None
        safe_close(ultra96_socket)
        safe_close(server_sock)
        mqtt_client.loop_stop()
        mqtt_client.disconnect()
        print("[laptop] closed")

if __name__ == "__main__":
    main()