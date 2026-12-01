import os
import pandas as pd
import pyshark

# Dynamically locate project root (Hybrid-Intrusion-Detection-System)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_FOLDER = os.path.join(BASE_DIR, "Captured_Data")
PCAP_FILE = os.path.join(OUTPUT_FOLDER, "captured_traffic.pcap")


def analyze_pcap(pcap_path=PCAP_FILE):
  """Extracts key information from a .pcap file using PyShark.

  :param pcap_path: Path to the .pcap file.
  :return: List of parsed packet information.
  """
  if not os.path.exists(pcap_path):
    print(f"[-] Warning: PCAP file not found at {pcap_path}")
    return []

  packet_data = []

  try:
    capture = pyshark.FileCapture(pcap_path)

    for packet in capture:
      try:
        timestamp = packet.sniff_time
        src_ip = packet.ip.src if hasattr(packet, 'ip') else 'N/A'
        dst_ip = packet.ip.dst if hasattr(packet, 'ip') else 'N/A'
        protocol = packet.highest_layer

        packet_info = {
            'timestamp': str(timestamp),
            'src_ip': src_ip,
            'dst_ip': dst_ip,
            'protocol': protocol,
        }

        packet_data.append(packet_info)

      except AttributeError:
        continue

    # Properly closed outside the for loop
    capture.close()

  except Exception as e:
    print(f"Error analyzing pcap file: {e}")

  return packet_data


def extract_features(pcap_path=PCAP_FILE):
  """Extracts features from a .pcap file and saves them to a CSV file in Captured_Data.

  :param pcap_path: Path to the .pcap file.
  :return: DataFrame containing the extracted features.
  """
  if not os.path.exists(pcap_path):
    print(
        f"[-] Warning: PCAP file not found at {pcap_path}. Returning empty"
        ' DataFrame.'
    )
    return pd.DataFrame()

  capture = pyshark.FileCapture(pcap_path, display_filter='tcp or udp')
  data = []

  for packet in capture:
    try:
      features = {
          'src_ip': packet.ip.src,
          'dst_ip': packet.ip.dst,
          'src_port': packet[packet.transport_layer].srcport,
          'dst_port': packet[packet.transport_layer].dstport,
          'protocol': packet.transport_layer,
          'packet_size': int(packet.length),
          'timestamp': float(packet.sniff_timestamp),
      }
      data.append(features)
    except AttributeError:
      continue

  capture.close()

  # Convert the data to a DataFrame
  df = pd.DataFrame(data)

  if not df.empty:
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    output_csv = os.path.join(OUTPUT_FOLDER, 'network_data.csv')
    df.to_csv(output_csv, index=False)
    print(f"[+] Features successfully saved to: {output_csv}")

  return df


# Prevent automatic execution when imported by main.py / preprocess.py
if __name__ == '__main__':
  raw_data = extract_features(PCAP_FILE)