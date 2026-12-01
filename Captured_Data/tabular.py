import os
import pandas as pd
import numpy as np

# Dynamically locate the directory where tabular.py resides (Captured_Data)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(CURRENT_DIR, "processed_network_data.csv")

# Global baseline cache to compute flow metrics in real time
_last_packet_timestamp = None


def format_packet_to_df(packet_dict):
    """
    Converts a single packet dictionary (from Scapy/PyShark) into a structured 
    pandas DataFrame ready for 1D-CNN feature extraction.
    
    Expected raw packet_dict fields:
    {'src_ip', 'dst_ip', 'src_port', 'dst_port', 'protocol', 'packet_size', 'timestamp'}
    """
    global _last_packet_timestamp

    df = pd.DataFrame([packet_dict])

    # Convert timestamp to datetime if provided, else use current time
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'])
    else:
        df['timestamp'] = pd.to_datetime('now')

    # Calculate real-time flow_duration and packet_rate
    current_time = df['timestamp'].iloc[0].timestamp()
    if _last_packet_timestamp is not None:
        time_diff = max(current_time - _last_packet_timestamp, 0.0001)
    else:
        time_diff = 0.001
    
    _last_packet_timestamp = current_time

    df['flow_duration'] = time_diff
    df['packet_rate'] = 1.0 / time_diff

    # Feature engineering for temporal factors
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute
    df['day_of_week'] = df['timestamp'].dt.dayofweek

    # Fill default numeric fields if missing
    default_cols = {
        'src_port': 0,
        'dst_port': 0,
        'protocol': 6,  # Default TCP
        'packet_size': 64
    }
    for col, default_val in default_cols.items():
        if col not in df.columns:
            df[col] = default_val

    return df


def append_live_packet(packet_dict, csv_path=CSV_FILE):
    """Appends a newly captured packet to the processed CSV file for training/logging."""
    df_packet = format_packet_to_df(packet_dict)
    
    file_exists = os.path.exists(csv_path)
    df_packet.to_csv(csv_path, mode='a', header=not file_exists, index=False)
    return df_packet


def print_csv(csv_path=CSV_FILE):
    """Loads and prints the network data CSV file."""
    if not os.path.exists(csv_path):
        print(f"[-] Warning: CSV file not found at {csv_path}")
        return

    try:
        data = pd.read_csv(csv_path)
        print(data)
    except Exception as e:
        print(f"[-] Error reading CSV: {e}")


# Prevent execution when imported by main.py
if __name__ == "__main__":
    print_csv()