import os
import pyshark
import pandas as pd

# Dynamic path resolution relative to the project root directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_FOLDER = os.path.join(BASE_DIR, "Captured_Data")
PCAP_FILE = os.path.join(OUTPUT_FOLDER, "captured_traffic.pcap")


def analyze_pcap(pcap_path=PCAP_FILE):
    """
    Extracts key information from a .pcap file using PyShark.

    :param pcap_path: Path to the .pcap file.
    :return: List of parsed packet information.
    """
    if not os.path.exists(pcap_path):
        print(f"[-] Error: PCAP file not found at {pcap_path}")
        return []

    packet_data = []

    try:
        capture = pyshark.FileCapture(pcap_path)

        for packet in capture:
            try:
                timestamp = packet.sniff_time
                src_ip = packet.ip.src if hasattr(packet, "ip") else "N/A"
                dst_ip = packet.ip.dst if hasattr(packet, "ip") else "N/A"
                protocol = packet.highest_layer

                packet_info = {
                    "timestamp": str(timestamp),
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "protocol": protocol,
                }

                packet_data.append(packet_info)

            except AttributeError:
                continue

        # Moved outside the for loop so it doesn't close after the first packet
        capture.close()

    except Exception as e:
        print(f"Error analyzing pcap file: {e}")

    return packet_data


def extract_features(pcap_path=PCAP_FILE):
    """
    Extracts features from a .pcap file and saves them to a CSV file in the Captured_Data folder.

    :param pcap_path: Path to the .pcap file.
    :return: DataFrame containing the extracted features.
    """
    if not os.path.exists(pcap_path):
        print(f"[-] Error: PCAP file not found at {pcap_path}")
        return pd.DataFrame()

    capture = pyshark.FileCapture(pcap_path, display_filter="tcp or udp")
    data = []

    for packet in capture:
        try:
            features = {
                "src_ip": packet.ip.src,
                "dst_ip": packet.ip.dst,
                "src_port": packet[packet.transport_layer].srcport,
                "dst_port": packet[packet.transport_layer].dstport,
                "protocol": packet.transport_layer,
                "packet_size": int(packet.length),
                "timestamp": float(packet.sniff_timestamp),
            }
            data.append(features)
        except AttributeError:
            continue

    capture.close()

    df = pd.DataFrame(data)

    # Ensure the output folder exists
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    # Save the DataFrame to a CSV file in the output folder
    output_csv = os.path.join(OUTPUT_FOLDER, "network_data.csv")
    df.to_csv(output_csv, index=False)
    print(f"[+] CSV file saved to: {output_csv}")

    return df


# Prevents immediate execution when imported by main.py
if __name__ == "__main__":
    raw_data = extract_features(PCAP_FILE)