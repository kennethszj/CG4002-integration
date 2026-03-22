import socket
import json
import time

from test_raw import predict

# ultra96 listens on localhost because traffic arrives via ssh tunnel
server_ip_address = "127.0.0.1"
server_port_number = 8888


# [ax, ay, az, gx, gy, gz, hall, pressure]


# create tcp socket
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM) #ipv4 socket with TCP
server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server_socket.bind((server_ip_address, server_port_number))
server_socket.listen(1)

print(f"[Ultra96] listening on {server_ip_address}:{server_port_number}")

connection_socket, client_address = server_socket.accept()
print("[Ultra96] connected to laptop client:", client_address)

receive_buffer = ""

gesture_counter = 1

while True:
    received_bytes = connection_socket.recv(4096)

    if not received_bytes:
        print("[Ultra96] laptop disconnected")
        break



    # convert to json string
    receive_buffer += received_bytes.decode("utf-8")

    # parse complete json packets separated by \m
    while "\n" in receive_buffer:
        json_line, receive_buffer = receive_buffer.split("\n", 1)

        if json_line.strip() == "":
            continue
        request_message = json.loads(json_line)

        ##remove if teacher say too cluttered
        print("[Ultra96] received packet:", request_message)




        ######## check what packet type incase we need more types ##################
        packet_type = request_message.get("type", None)

        if packet_type is None:
            print("[Ultra96] packet missing 'type' field, skipped")
            continue


        if packet_type == "inference_request":

            model_input_dict = request_message.get("features", {})
            frame_id = request_message.get("frame_id", -1)

            print(f"[Ultra96] received inference_request frame_id={frame_id}")


            ################################ RUN AI MODEL HERE #########################
            ai_result = predict(model_input_dict)

            #current_gesture = gesture_counter
            response_message = {
                    "type": "inference_response",
                    "frame_id": frame_id,
                    "gesture_id": ai_result['class_idx'], 
                    "confidence": ai_result['confidence']
                }

            connection_socket.sendall((json.dumps(response_message) + "\n").encode("utf-8"))
            print("[Ultra96] sent inference_response")

            #gesture_counter = gesture_counter + 1 if gesture_counter < 6 else 1


        elif packet_type == "ping":
            print("[Ultra96] received ping")
            pong_response = {"type": "pong"}
            connection_socket.sendall((json.dumps(pong_response) + "\n").encode("utf-8"))
            continue
        else:
            print(f"[Ultra96] unknown packet type '{packet_type}', ignored")
            continue




connection_socket.close()
server_socket.close()
print("[Ultra96] server stopped")
