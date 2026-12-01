import os
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from Utils.Raw_Data import extract_features

# Dynamically set paths based on project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_FOLDER = os.path.join(BASE_DIR, "Captured_Data")
PROCESSED_CSV = os.path.join(OUTPUT_FOLDER, "processed_network_data.csv")


def extract_new_features(df):
    """Adds new features for ML-based anomaly detection."""
    # Prevent KeyError by exiting early if DataFrame is empty
    if df.empty:
        return df

    def convert_timestamp(ts):
        try:
            return pd.to_datetime(ts, unit="s")
        except (ValueError, TypeError):
            return pd.to_datetime(ts, errors="coerce")

    df["timestamp"] = df["timestamp"].apply(convert_timestamp)

    # Create flow duration feature
    df["flow_duration"] = df.groupby(["src_ip", "dst_ip"])["timestamp"].transform(
        lambda x: (x.max() - x.min()).total_seconds()
    )

    # Compute packet rate (packets per second)
    df["packet_rate"] = df.groupby(["src_ip", "dst_ip"])["timestamp"].transform(
        lambda x: x.count() / (x.max() - x.min()).total_seconds() if x.max() != x.min() else 0
    )

    return df


def preprocess_data(df, save_csv=True):
    """Prepares raw network data for ML-based anomaly detection and saves it to CSV."""
    if df.empty:
        print("[-] Warning: Empty DataFrame provided. Skipping preprocessing.")
        return df, {}, None

    print("🔄 Preprocessing data...")
    
    df = extract_new_features(df)

    label_encoders = {}
    categorical_columns = ["src_ip", "dst_ip", "protocol"]

    for col in categorical_columns:
        encoder = LabelEncoder()
        df[col] = encoder.fit_transform(df[col])
        label_encoders[col] = encoder 

    scaler = StandardScaler()
    numeric_columns = ["packet_size", "flow_duration", "packet_rate"]
    
    # Fill NaN values to prevent scaler from crashing
    df[numeric_columns] = df[numeric_columns].fillna(0)
    df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

    if save_csv:
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)
        df.to_csv(PROCESSED_CSV, index=False)
        print(f"✅ Processed data saved as '{PROCESSED_CSV}'")

    return df, label_encoders, scaler 


# Prevent execution upon import
if __name__ == "__main__":
    PCAP_FILE = os.path.join(OUTPUT_FOLDER, "captured_traffic.pcap")
    raw_df = extract_features(PCAP_FILE)
    if not raw_df.empty:
        processed_df, _, _ = preprocess_data(raw_df, save_csv=True)
        print("✅ Data preprocessing completed.")