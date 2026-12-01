import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pandas as pd

# Centralized Imports
from Capture.scapy_capture import capture_traffic
from Analysis.pyshark_analysis import analyze_pcap
from Detection.signature_based import detect_attacks
from Detection.behaviour_based import CNNAnomalyDetector
from Captured_Data.tabular import print_csv
from Visualise_anomalies import visualize_anomalies

# Import dynamic path configurations directly from your utilities
from Utils.Raw_Data import extract_features, PCAP_FILE
from Utils.preprocess import preprocess_data, PROCESSED_CSV

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSED_DATA_PATH = os.path.join(BASE_DIR, "Captured_Data", "preprocessed_network_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "Models", "cnn_detector.keras")
SCALER_PATH = os.path.join(BASE_DIR, "Models", "scaler.pkl")

def main():
    # Step 1: Capture packets
    print("[+] Starting live packet capture...")
    capture_traffic()  

    # Step 2: Analyze packets via PyShark
    print("[+] Analyzing packets for Signature Detection...")
    packet_data = analyze_pcap(PCAP_FILE) 

    # Step 3: Detect attacks using signature-based IDS
    alerts = detect_attacks(packet_data)

    if alerts:
        print("\n⚠️  Intrusion Alerts ⚠️")
        for alert in alerts:
            print(alert)
    else:
        print("\n✅ No signature-based threats detected.")

    print("\n[+] Transitioning to 1D-CNN Behaviour & Anomaly Based Detection...")

    # Step 4: Explicitly extract raw features and preprocess
    raw_data_df = extract_features(PCAP_FILE)
    
    if raw_data_df.empty:
        print("[-] Error: No data extracted from PCAP. Exiting anomaly detection.")
        return

    # Extract tuple and save to PROCESSED_CSV
    _, _, _ = preprocess_data(raw_data_df, save_csv=True)

    # Load the newly preprocessed data
    data = pd.read_csv(PROCESSED_CSV)

    # Step 5: Convert timestamps into matching ML features
    if 'timestamp' in data.columns:
        data['timestamp'] = pd.to_datetime(data['timestamp'])
        data['hour'] = data['timestamp'].dt.hour
        data['minute'] = data['timestamp'].dt.minute
        data['day_of_week'] = data['timestamp'].dt.dayofweek
        data = data.drop(columns=['timestamp'])  

    # Save the modified ML dataset
    data.to_csv(PREPROCESSED_DATA_PATH, index=False)

    # Step 6: Initialize CNN Detector & Run anomaly detection
    detector = CNNAnomalyDetector(
        model_path=MODEL_PATH,
        scaler_path=SCALER_PATH
    )
    
    anomalies = detector.detect_anomalies(PREPROCESSED_DATA_PATH)

    print(f"\n🚨 Detected Anomalies ({len(anomalies)} instances found):")
    if not anomalies.empty:
        print(anomalies[['anomaly_score', 'is_anomaly']].head(10))
    else:
        print("✅ No anomalies flagged by the 1D-CNN at current threshold.")

    # Step 7: Visualize
    user_choice = input("\nDo you want to visualize detected anomalies? (yes/no): ").strip().lower()
    if user_choice == 'yes':
        visualize_anomalies(PREPROCESSED_DATA_PATH)

if __name__ == "__main__":
    main()