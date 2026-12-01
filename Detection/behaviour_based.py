import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import joblib
import numpy as np
import pandas as pd
import keras
from keras.models import load_model

# Ensure project root is in Python path dynamically
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from Utils.preprocess import preprocess_data
except ImportError:
    preprocess_data = None


class CNNAnomalyDetector:
    def __init__(
        self,
        model_path="Models/cnn_detector.keras",
        scaler_path="Models/scaler.pkl",
        window_size=10,
        threshold=0.5,
    ):
        """
        Initializes the 1D-CNN Anomaly Detector for real-time live stream and batch packet analysis.
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.window_size = window_size
        self.threshold = threshold
        self.packet_buffer = []

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"❌ Error: CNN Model file '{self.model_path}' not found!")
        if not os.path.exists(self.scaler_path):
            raise FileNotFoundError(f"❌ Error: Scaler file '{self.scaler_path}' not found!")

        self.model = load_model(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        print("[+] 1D-CNN Model and Scaler loaded successfully.")

    def preprocess_df(self, df):
        """
        Converts tabular packet data into a preprocessed numeric feature matrix
        matching the exact column order fitted during training.
        """
        data = df.copy()

        if 'timestamp' in data.columns:
            data['timestamp'] = pd.to_datetime(data['timestamp'])
            data['hour'] = data['timestamp'].dt.hour
            data['minute'] = data['timestamp'].dt.minute
            data['day_of_week'] = data['timestamp'].dt.dayofweek
            data = data.drop(columns=['timestamp'])

        drop_cols = ['ip.src', 'ip.dst', 'src_ip', 'dst_ip', 'label', 'anomaly_score', 'is_anomaly']
        feature_cols = [c for c in data.columns if c not in drop_cols]

        if hasattr(self.scaler, "feature_names_in_"):
            expected = list(self.scaler.feature_names_in_)
            for col in expected:
                if col not in data.columns:
                    data[col] = 0
            data = data[expected]
        else:
            data = data[feature_cols]

        return data.fillna(0)

    def score_dataframe(self, df_raw, threshold=None):
        """
        Scores every row in a DataFrame and returns the annotated DataFrame
        with 'anomaly_score' (0.0 - 1.0) and binary 'is_anomaly' flags.
        """
        thresh = self.threshold if threshold is None else threshold
        df_out = df_raw.copy()
        df_processed = self.preprocess_df(df_out)

        X_scaled = self.scaler.transform(df_processed)
        X_reshaped = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)

        probabilities = self.model.predict(X_reshaped, verbose=0).flatten()
        df_out['anomaly_score'] = np.round(probabilities, 4)
        df_out['is_anomaly'] = (probabilities >= thresh).astype(int)
        return df_out

    def detect_anomalies(self, data_input, threshold=None):
        """
        Detects anomalies in a CSV file or DataFrame and returns only flagged rows.
        """
        if isinstance(data_input, str):
            if not os.path.exists(data_input):
                raise FileNotFoundError(f"Error: Input data file '{data_input}' not found!")
            df_raw = pd.read_csv(data_input)
        else:
            df_raw = data_input.copy()

        scored_df = self.score_dataframe(df_raw, threshold=threshold)
        return scored_df[scored_df['is_anomaly'] == 1]

    def process_live_packet(self, packet_features_dict, threshold=None):
        """
        Processes a single live packet from Scapy/PyShark using a rolling sequence buffer.
        """
        thresh = self.threshold if threshold is None else threshold
        df_single = pd.DataFrame([packet_features_dict])
        df_processed = self.preprocess_df(df_single)

        scaled_vector = self.scaler.transform(df_processed)[0]
        self.packet_buffer.append(scaled_vector)

        if len(self.packet_buffer) > self.window_size:
            self.packet_buffer.pop(0)

        if len(self.packet_buffer) < self.window_size:
            return None

        input_tensor = np.array([self.packet_buffer])
        prob = float(self.model.predict(input_tensor, verbose=0)[0][0])

        if prob >= thresh:
            return {
                "alert": "ANOMALY_DETECTED",
                "confidence": round(prob, 4),
                "latest_packet": packet_features_dict,
            }
        return None


if __name__ == "__main__":
    detector = CNNAnomalyDetector(
        model_path=os.path.join(project_root, "Models", "cnn_detector.keras"),
        scaler_path=os.path.join(project_root, "Models", "scaler.pkl"),
    )

    sample_csv = os.path.join(project_root, "Captured_Data", "processed_network_data.csv")
    if os.path.exists(sample_csv):
        print(f"[*] Running CNN detection on sample: {sample_csv}")
        anomalies = detector.detect_anomalies(sample_csv)
        print(f"🚨 Detected {len(anomalies)} anomalous records.")