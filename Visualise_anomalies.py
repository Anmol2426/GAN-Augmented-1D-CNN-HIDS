import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Ensure project root is accessible for standalone execution
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from Detection.behaviour_based import CNNAnomalyDetector


def visualize_anomalies(
    data_path=os.path.join(BASE_DIR, "Captured_Data", "preprocessed_network_data.csv"),
    model_path=os.path.join(BASE_DIR, "Models", "cnn_detector.keras"),
    scaler_path=os.path.join(BASE_DIR, "Models", "scaler.pkl"),
    threshold=0.5,
):
    """Loads data, applies 1D-CNN model (if scores aren't saved), and plots anomaly probabilities."""
    if not os.path.exists(data_path):
        print(f"[-] Error: Data file '{data_path}' not found.")
        return

    data = pd.read_csv(data_path)

    # Run CNN inference if anomaly_score isn't already present in the CSV
    if "anomaly_score" not in data.columns or "is_anomaly" not in data.columns:
        detector = CNNAnomalyDetector(model_path=model_path, scaler_path=scaler_path)
        processed = detector.preprocess_df(data)
        X_scaled = detector.scaler.transform(processed)
        X_reshaped = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)

        probabilities = detector.model.predict(X_reshaped, verbose=0).flatten()
        data["anomaly_score"] = probabilities
        data["is_anomaly"] = (probabilities >= threshold).astype(int)

    normal_data = data[data["is_anomaly"] == 0]
    anomalous_data = data[data["is_anomaly"] == 1]

    plt.figure(figsize=(10, 6))

    # Plot normal traffic (blue dots)
    plt.scatter(
        normal_data.index,
        normal_data["anomaly_score"],
        c="blue",
        label="Normal Traffic",
        alpha=0.6,
    )

    # Plot anomalies (red 'x' markers)
    if not anomalous_data.empty:
        plt.scatter(
            anomalous_data.index,
            anomalous_data["anomaly_score"],
            c="red",
            label="Anomalies",
            marker="x",
            s=60,
            linewidths=2,
        )

    # Plot horizontal threshold reference line
    plt.axhline(
        y=threshold,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Threshold ({threshold})",
    )

    plt.xlabel("Data Points")
    plt.ylabel("Anomaly Probability Score (0.0 - 1.0)")
    plt.title("1D-CNN Intrusion Detection: Normal vs Anomalous Traffic")
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_anomalies()