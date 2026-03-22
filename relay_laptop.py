import socket
import json
import time
import threading
from collections import deque
import ssl

#encryption
import base64
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad
from Crypto.Random import get_random_bytes

import paho.mqtt.client as mqtt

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

#encryption for mqtt
MQTT_ENCRYPT_PAYLOAD = True
# 32 bytes for AES-256
MQTT_SECRET_KEY = b'12345678901234567890123456789012'

HAND_TRIGGER_THRESHOLD = 3000  # Hand is scaled by 1000
LEG_TRIGGER_THRESHOLD = 1000    # Leg is scaled by 100


######## shared states ###########

stop_program_event = threading.Event()

# per device sample queues: each entry is features:list
# keep only latest window worth of samples
hand_samples = deque(maxlen=INFERENCE_WINDOW_SIZE_SAMPLES)
leg_samples  = deque(maxlen=INFERENCE_WINDOW_SIZE_SAMPLES)
hand_lock = threading.Lock()
leg_lock = threading.Lock()

# fused window queue (one window, no stride)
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

########### funcitons ###########

def send_json_line(tcp_socket, message_dictionary):
    if tcp_socket is None:
        return
    data = (json.dumps(message_dictionary) + "\n").encode("utf-8")
    tcp_socket.sendall(data)

def safe_close(sock):
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    try:
        sock.close()
    except Exception:
        pass

def maybe_print_received_packet(message_dictionary):
    global print_packets_remaining
    with print_control_lock:
        if print_packets_remaining <= 0:
            return
        if print_only_device_id is not None:
            if int(message_dictionary.get("device_id", -1)) != int(print_only_device_id):
                return
        print_packets_remaining -= 1
    print("[packet]", message_dictionary)

def send_command_to_device(device_id, cmd, ms=None):
    with device_sockets_lock:
        sock = device_sockets.get(device_id)
    if sock is None:
        print(f"[laptop] cannot send {cmd}: device {device_id} not connected")
        return
    pkt = {"type": "cmd", "cmd": cmd}
    if ms is not None:
        pkt["ms"] = ms
    try:
        send_json_line(sock, pkt)
    except Exception as e:
        print(f"[laptop] failed sending cmd to device {device_id}: {e}")

# encrypt python dictionary with aes256 and pkcs7 padding
def encrypt_mqtt_payload_dict(data_dict):
    #convert dict to json string, then convert to bytes
    raw_json = json.dumps(data_dict).encode("utf-8")
    iv = get_random_bytes(16)

    #create aes encryption object
    cipher = AES.new(MQTT_SECRET_KEY, AES.MODE_CBC, iv)
    #encrypt it. returns a binary encrypted data
    encrypted_bytes = cipher.encrypt(pad(raw_json, AES.block_size))
    # combined = [16 byte IV][encrypted data]
    combined = iv + encrypted_bytes
    # convert bytes to string
    return base64.b64encode(combined).decode("utf-8")

def mqtt_publish_gesture(mqtt_client_object, payload_dict: dict):
    
    #encrypt dict into base64 string
    encrypted_str = encrypt_mqtt_payload_dict(payload_dict)

    mqtt_client_object.publish(
        MQTT_TOPIC_GESTURE_RESULTS,
        encrypted_str,
        qos=0
    )

def extract_model_features(window):
    # dictionary for output
    raw_input = {}
    # calculate FSR average using all 50 frames. frame[9] is index of fsr in fuses_features list
    fsr_sum = sum(frame[9] for frame in window)
    raw_input['fsr_avg'] = fsr_sum / len(window) # put in dictionary for output
    
    # hall state at start (t=0) and end (t=49)
    raw_input['hall_state_start'] = window[0][8] # 1st frame halle value
    raw_input['hall_state_end'] = window[-1][8] # last frame. hall value
    
    #get the 10 specific timesteps telfer wants
    target_timesteps = [1, 6, 11, 16, 21, 26, 31, 36, 41, 46]
    for t in target_timesteps:
        idx = t - 1
        frame = window[idx]
        
        # Hand IMU (Indices 0-7)
        raw_input[f'hand_ax{t}'] = frame[0]; raw_input[f'hand_ay{t}'] = frame[1]; raw_input[f'hand_az{t}'] = frame[2]
        raw_input[f'hand_gx{t}'] = frame[3]; raw_input[f'hand_gy{t}'] = frame[4]; raw_input[f'hand_gz{t}'] = frame[5]
        raw_input[f'hand_pitch{t}'] = frame[6]; raw_input[f'hand_roll{t}'] = frame[7]
        
        # Leg/Foot IMU (Indices 10-17)
        raw_input[f'foot_ax{t}'] = frame[10]; raw_input[f'foot_ay{t}'] = frame[11]; raw_input[f'foot_az{t}'] = frame[12]
        raw_input[f'foot_gx{t}'] = frame[13]; raw_input[f'foot_gy{t}'] = frame[14]; raw_input[f'foot_gz{t}'] = frame[15]
        raw_input[f'foot_pitch{t}'] = frame[16]; raw_input[f'foot_roll{t}'] = frame[17]
        
    return raw_input

######## Ultra receiver thread ###########

def ultra96_receiver_thread(ultra96_socket, mqtt_client_object):
    buffer = "" #store partial data until full line is recv()

    # timeout so recv dont block forever
    ultra96_socket.settimeout(1.0)

    while not stop_program_event.is_set():
        try:
            chunk = ultra96_socket.recv(4096)
        except socket.timeout: #no data yet so try again
            continue
        except Exception as e:
            print("[laptop] ultra96 recv error:", e)
            stop_program_event.set()
            with fusion_condition:
                fusion_condition.notify_all()
            break

        if not chunk:
            print("[laptop] ultra96 connection closed")
            stop_program_event.set()
            with fusion_condition: # wake other threads so they dont freeze when error happens
                fusion_condition.notify_all()
            break
        
        #convert received bytes to string and add to buffer
        buffer += chunk.decode("utf-8", errors="ignore")


        #parse 1 complete json line into "line"
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            if not line.strip():
                continue
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                continue
            
            # if response is an inference_response
            if response.get("type") == "inference_response":
                #create result dictionary
                mqtt_payload = {
                    "type": "gesture_result",
                    "frame_id": response.get("frame_id"),
                    "gesture_id": response.get("gesture_id"),
                    "confidence": response.get("confidence"),
                }
                #encrypt and publsih
                mqtt_publish_gesture(mqtt_client_object, mqtt_payload)
                print("[laptop] inference_response:", response, "to mqtt published")

            inflight_request_event.clear() #allow next inference request to be sent
            with fusion_condition: #wake fusion thread
                fusion_condition.notify_all()

######### esp32 receive thread (1 per device) #############

def esp32_receiver_thread(tls_sock, assigned_device_id):
    global total_packets, total_bytes

    buffer = ""
    tls_sock.settimeout(1.0) # so recv() dont block forever

    print(f"[laptop] receiver started for device_id={assigned_device_id}")

    while not stop_program_event.is_set():
        try:
            chunk = tls_sock.recv(4096)
        except socket.timeout:
            continue
        except (ConnectionResetError, OSError, ssl.SSLError) as e:
            print(f"[laptop] device {assigned_device_id} disconnected (recv error): {e}")
            break

        if not chunk: #recv() returned nothing
            print(f"[laptop] device {assigned_device_id} disconnected (eof)")
            break
        
        # count total bytes recv for (kbps)
        with stats_lock:
            total_bytes += len(chunk)

        #decode recv bytes and append to buffer
        buffer += chunk.decode("utf-8", errors="ignore")

        #parse all json packets untill \n
        while "\n" in buffer:
            # get first packet into "line", and remove from buffer
            line, buffer = buffer.split("\n", 1)
            if not line.strip():
                continue
            try:
                msg = json.loads(line) #convert json to dict
            except json.JSONDecodeError:
                continue
            
            #print the recv packet if keyboard have input "p1, p2, p10..."
            maybe_print_received_packet(msg)

            #ignore non sensor packets
            if msg.get("type") != "data":
                continue

            with stats_lock:
                total_packets += 1

            # check the packet's device_id matches this thread assigned device
            dev = int(msg.get("device_id", -1))
            if dev != assigned_device_id:
                continue
            
            # extract IMU values from packet
            ax = msg.get("ax"); ay = msg.get("ay"); az = msg.get("az"); gx = msg.get("gx"); gy = msg.get("gy"); gz = msg.get("gz")
            pitch = msg.get("pitch", 0.0) 
            roll = msg.get("roll", 0.0)

            # hand device got other sensors
            if dev == HAND_DEVICE_ID:
                hall = msg.get("hall", 0)
                fsr  = msg.get("fsr", 0)
                feat = [ax, ay, az, gx, gy, gz, pitch, roll, hall, fsr]
                with hand_lock:
                    hand_samples.append(feat)  # push to hand queue
            else:
                feat = [ax, ay, az, gx, gy, gz, pitch, roll]
                with leg_lock:
                    leg_samples.append(feat) #push to leg queue

            with fusion_condition: # notify fusion thread that new data has come
                fusion_condition.notify_all()


    # when a device disconnects, IT EXITS ABOVE LOOP AND REACH HERE
    # device_socket = { 1: socket_for_hand, 2: socket_for_leg}
    #if dev1 connect, device_socket[1] = socketA, so tls_sock = socketA
    # if  dev1 disconnect, device_socket[1] = none
    # but dev1 can reconnect from accept_esp32_loop, and will update device_sockets[device_id] to new socket. so if this old thread still handling the old socket, we clear it
    # if dev1 alredy reconnected, and device_sockets points to the new socket, then DONT clear it.
    with device_sockets_lock:
        if device_sockets.get(assigned_device_id) is tls_sock: #check if this device is still using this socket. if so, set the socket to none
            device_sockets[assigned_device_id] = None
    #close the current socket
    safe_close(tls_sock)
    with fusion_condition:
        fusion_condition.notify_all() # notify fusion thread so it stops waiting 

    print(f"[laptop] receiver exited for device_id={assigned_device_id}")


############# ESP32 device identification and accepting ##################

# wait for 5 seconds and return the first valid json line from this socket
# first esp32 packet after relay_latop sends "start" will have device_id
def read_one_json_line(sock, timeout_s=5.0):
    sock.settimeout(0.5)
    start = time.time()
    buf = ""
    while time.time() - start < timeout_s and not stop_program_event.is_set():
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            continue
        if not chunk:
            return None
        buf += chunk.decode("utf-8", errors="ignore")
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            if not line.strip():
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None

#accepts tls connections from esp32, send a START coommand, reads the first json sent by esp32 to see if hand or leg
#stores the socket, handle recconnect, starts a receive thread for the identified device
def accept_esp32_loop(server_sock, tls_context):
    print("[laptop] accepting esp32 TLS connections")

    while not stop_program_event.is_set():
        try:
            raw, addr = server_sock.accept() # accept raw tcp connection
        except OSError:
            break
        try:
            tls_sock = tls_context.wrap_socket(raw, server_side=True) # wrap socket with tls
        except Exception as e:
            print("[laptop] TLS wrap failed:", e)
            safe_close(raw)
            continue

        print("[laptop] esp32 connected from", addr, "sending START to trigger data...")

        # send START command after connecting
        try:
            send_json_line(tls_sock, {"type": "cmd", "cmd": "START"})
        except Exception as e:
            print("[laptop] failed to send START:", e)
            safe_close(tls_sock)
            continue
        print("[laptop] waiting for first data packet to identify device_id...")

        # read first JSON packet so can tell if HAND or LEG device
        first = read_one_json_line(tls_sock, timeout_s=10.0)
        if not first:
            print("[laptop] cant not identify device (no json), closing")
            safe_close(tls_sock)
            continue
        
        # get device id from first packet (1 = hand , 2 = leg)
        dev = int(first.get("device_id", -1))
        if dev not in (HAND_DEVICE_ID, LEG_DEVICE_ID):
            print("[laptop] unknown device_id", dev, "closing")
            safe_close(tls_sock)
            continue
        
        #store this device active socket in the shared dictionary "device_sockets"
        # if device reconnects, this will overwrite the old one
        with device_sockets_lock:
            old = device_sockets.get(dev) #previous socket (if any)
            device_sockets[dev] = tls_sock # set new socket as the active one

        # if there is an older connection, close it
        if old is not None:
            print(f"[laptop] device {dev} reconnected; closing old socket")
            safe_close(old)

        # If first packet was sensor data,push to the quee so it dont get dropped
        if first.get("type") == "data":
            try:
                maybe_print_received_packet(first)
                ax = first.get("ax"); ay = first.get("ay"); az = first.get("az"); gx = first.get("gx"); gy = first.get("gy"); gz = first.get("gz")
                pitch = first.get("pitch", 0.0)
                roll = first.get("roll", 0.0)
                if dev == HAND_DEVICE_ID:
                    hall = first.get("hall", 0)
                    fsr  = first.get("fsr", 0)
                    feat = [ax, ay, az, gx, gy, gz, pitch,roll, hall, fsr]
                    with hand_lock:
                        hand_samples.append(feat)
                else:
                    feat = [ax, ay, az, gx, gy, gz, pitch, roll]
                    with leg_lock:
                        leg_samples.append(feat)
            except Exception:
                pass

        print(f"[laptop] identified device_id={dev} ({'hand' if dev==1 else 'leg'})")

        #start esp32 receive thread for this device connection
        threading.Thread(target=esp32_receiver_thread, args=(tls_sock, dev), daemon=True).start()

        with fusion_condition:
            fusion_condition.notify_all()


########## fuse hand and leg queue, and send it ###########

def fuse_and_send_thread(ultra96_socket):
    global window_counter
    
    # track previous values to calculate delta
    prev_hax, prev_hay, prev_haz = 0, 0, 0
    prev_lax, prev_lay, prev_laz = 0, 0, 0
    
    is_recording = False
    cooldown = 0

    while not stop_program_event.is_set():
        #wait untill new data arrive or device connect/disconnect or timeout
        with fusion_condition:
            fusion_condition.wait(timeout=0.5)

        #check stop flag again after waking 
        if stop_program_event.is_set():
            break
        
        # fuse and send as many windows as possible after waiting
        while not stop_program_event.is_set():
            if inflight_request_event.is_set(): #go back to sleep if ai doing work
                break
            
            #check if both device connected
            with device_sockets_lock:
                hand_ok = device_sockets[HAND_DEVICE_ID] is not None
                leg_ok  = device_sockets[LEG_DEVICE_ID] is not None
            if not (hand_ok and leg_ok):
                break

            # pop oldest hand
            with hand_lock:
                if not hand_samples:
                    break
                hf = hand_samples.popleft()

            # pop oldest leg
            with leg_lock:
                if not leg_samples:
                    break
                lf = leg_samples.popleft()

            #fuse 1 sample
            fused_features = hf + lf  # [hand8] + [leg6] = 14 features
            
            # trigger logic
            hax, hay, haz = hf[0], hf[1], hf[2]
            lax, lay, laz = lf[0], lf[1], lf[2] 
            
            if cooldown > 0:
                cooldown -= 1
            else:
                if not is_recording:
                    hand_delta = abs(hax - prev_hax) + abs(hay - prev_hay) + abs(haz - prev_haz)
                    leg_delta = abs(lax - prev_lax) + abs(lay - prev_lay) + abs(laz - prev_laz)

                    if hand_delta > HAND_TRIGGER_THRESHOLD or leg_delta > LEG_TRIGGER_THRESHOLD:
                        if hand_delta > HAND_TRIGGER_THRESHOLD:
                            trigger_source = "HAND"
                        else:
                            trigger_source = "LEG"
                            
                        print(f"\n[TRIGGER] {trigger_source} movement detected. Grabbing 50 frames for FPGA...")
                        is_recording = True
                        with fused_lock:
                            fused_window.clear() # Clear out any old garbage
            
            # if got triggered, start saving to the window
            if is_recording:
                with fused_lock:
                    fused_window.append(fused_features)
                    
                    # once reach  50 samples, send to FPGA
                    if len(fused_window) == INFERENCE_WINDOW_SIZE_SAMPLES:
                        window_copy = list(fused_window)
                        fused_window.clear()
                        
                        # stop recording and go on cooldown
                        is_recording = False
                        cooldown = 25 
                        
                        #create id for each window
                        with window_counter_lock:
                            window_counter += 1
                            frame_id = window_counter
                        
                        extracted_features = extract_model_features(window_copy)
                        # build Inference_request packet
                        req = {
                            "type": "inference_request",
                            "frame_id": frame_id,
                            "features": extracted_features,
                        }

                        #send packet
                        try:
                            send_json_line(ultra96_socket, req)
                            inflight_request_event.set()
                            print(f"[laptop] sent inference_request frame_id={frame_id}")
                        except Exception as e:
                            print("[laptop] failed sending to ultra96:", e)
                            stop_program_event.set()
                            with fusion_condition:
                                fusion_condition.notify_all()
                            break

            # Save previous states for the next loop to check the delta
            prev_hax, prev_hay, prev_haz = hax, hay, haz
            prev_lax, prev_lay, prev_laz = lax, lay, laz


################## print stats #####################

stats_prev_t = time.time()
stats_prev_p = 0
stats_prev_b = 0

def print_stats_once():
    global stats_prev_t, stats_prev_p, stats_prev_b

    # read current totals
    with stats_lock:
        p = total_packets
        b = total_bytes

    now = time.time()
    dt = now - stats_prev_t
    if dt <= 0:
        dt = 1e-6

    pps = (p - stats_prev_p) / dt
    kbps = ((b - stats_prev_b) * 8) / (dt * 1000)

    # update saved values for next time you type "stats"
    stats_prev_t = now
    stats_prev_p = p
    stats_prev_b = b

    print(f"[stats] pps={pps:.1f} kbps={kbps:.2f} total_packets={p} total_bytes={b}")



def main():
    global print_packets_remaining, print_only_device_id

    print("[laptop] starting pipeline")

    #connect to ultra server
    ultra96_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    ultra96_socket.connect((ULTRA96_SERVER_ADDRESS, ULTRA96_SERVER_PORT))
    print("[laptop] connected to ultra96")

    #connect to MQTT broker
    mqtt_client = mqtt.Client()
    mqtt_client.connect(MQTT_BROKER_ADDRESS, MQTT_BROKER_PORT, keepalive=60)
    mqtt_client.loop_start()
    print("[laptop] connected to mqtt broker")

    #create tcp socket for esp32
    server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_sock.bind((LAPTOP_BIND_ADDRESS, LAPTOP_LISTEN_PORT))
    server_sock.listen(5) #start listening for devices. up to 5 can wait in q
    print("[laptop] listening for esp32 on", (LAPTOP_BIND_ADDRESS, LAPTOP_LISTEN_PORT))

    tls_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls_context.load_cert_chain(TLS_CERTIFICATE_FILE, TLS_PRIVATE_KEY_FILE)

    threading.Thread(target=ultra96_receiver_thread, args=(ultra96_socket, mqtt_client), daemon=True).start()
    threading.Thread(target=fuse_and_send_thread, args=(ultra96_socket,), daemon=True).start()
    threading.Thread(target=accept_esp32_loop, args=(server_sock, tls_context), daemon=True).start()

    print("\ncommands:")
    print("h: haptic on hand")
    print("s: stop streaming (both)")
    print("r: start streaming (both)")
    print("p: print next 1 packet (both)")
    print("p1: print next 1 packet (hand only)")
    print("p2: print next 1 packet (leg only)")
    print("p10: print next 10 packets (both)")
    print("stats: print stats")
    print("q: quit\n")

    try:
        while not stop_program_event.is_set():
            user_input = input("cmd> ").strip()

            if user_input == "h":
                send_command_to_device(HAND_DEVICE_ID, "HAPTIC", 80)

            elif user_input == "s":
                send_command_to_device(HAND_DEVICE_ID, "STOP")
                send_command_to_device(LEG_DEVICE_ID, "STOP")

            elif user_input == "r":
                send_command_to_device(HAND_DEVICE_ID, "START")
                send_command_to_device(LEG_DEVICE_ID, "START")

            elif user_input == "p":
                with print_control_lock:
                    print_packets_remaining = 1
                    print_only_device_id = None
                print("[ui] will print next 1 packet (both devices)")

            elif user_input == "p1":
                with print_control_lock:
                    print_packets_remaining = 1
                    print_only_device_id = HAND_DEVICE_ID
                print("[ui] will print next 1 packet (hand only)")

            elif user_input == "p2":
                with print_control_lock:
                    print_packets_remaining = 1
                    print_only_device_id = LEG_DEVICE_ID
                print("[ui] will print next 1 packet (leg only)")

            elif user_input == "p10":
                with print_control_lock:
                    print_packets_remaining = 1000
                    print_only_device_id = None
                print("[ui] will print next 10 packets (both devices)")
            
            elif user_input == "stats":
                print_stats_once()

            elif user_input == "q":
                stop_program_event.set()
                with fusion_condition:
                    fusion_condition.notify_all()
                break

    finally:
        stop_program_event.set()
        with fusion_condition:
            fusion_condition.notify_all()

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
