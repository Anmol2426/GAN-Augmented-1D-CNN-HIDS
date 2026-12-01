import os
import sys
import json
import datetime
import pandas as pd
import numpy as np
import joblib

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import keras
from keras.models import Sequential
from keras.layers import Input, Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from keras.regularizers import l2
from keras.callbacks import EarlyStopping
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

from models.gan_generator import NetworkAttackGAN

# Step 1: Load ALL Captured Baseline Packets
data_path = os.path.join(BASE_DIR, "Captured_Data", "preprocessed_network_data.csv")
if not os.path.exists(data_path):
    data_path = os.path.join(BASE_DIR, "Captured_Data", "processed_network_data.csv")

if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Error: Dataset not found at '{data_path}'")

data = pd.read_csv(data_path)
print("Full Captured Dataset Shape:", data.shape)

# Step 2: Keep Pure Behavioral Flow Features (Time-Invariant & IP-Anonymized)
# Filter strictly to genuine baseline captures (exclude any previously injected GAN rows)
if 'traffic_origin' in data.columns:
    data = data[data['traffic_origin'] == 'Live Capture'].copy()

drop_cols = [
    'timestamp', 'hour', 'minute', 'day_of_week',
    'ip.src', 'ip.dst', 'src_ip', 'dst_ip',
    'label', 'anomaly_score', 'is_anomaly', 'traffic_origin'
]
normal_df = data.drop(columns=[col for col in drop_cols if col in data.columns]).copy()

numeric_cols = normal_df.select_dtypes(include=['number']).columns
normal_df[numeric_cols] = normal_df[numeric_cols].fillna(normal_df[numeric_cols].median())

feature_cols = normal_df.columns.tolist()
n_normal = len(normal_df)
print(f"✅ Time-Invariant Behavioral Features ({n_normal} rows): {feature_cols}")

# Step 3: Train Enhanced 500-Epoch Tabular GAN & Compute Fidelity Metrics
print("🔄 Training Tabular GAN (500 epochs)...")
gan = NetworkAttackGAN(feature_dim=len(feature_cols), latent_dim=16)
seed_attacks = gan.generate_seed_attacks(normal_df, n_seeds=360)
gan_history = gan.train(seed_attacks, epochs=500, batch_size=32)

model_dir = os.path.join(BASE_DIR, "Models")
gan.save_artifacts(model_dir)

synthetic_attacks_df = gan.generate_synthetic_attacks(n_samples=n_normal, columns=feature_cols)
fidelity_metrics = gan.compute_fidelity_metrics(seed_attacks, synthetic_attacks_df)
print(f"✅ GAN Fidelity: {fidelity_metrics['distribution_fidelity_pct']}% (JS-Div: {fidelity_metrics['mean_js_divergence']})")

dist_comparison = {
    "normal_avg_packet_rate": round(float(normal_df["packet_rate"].mean()), 2) if "packet_rate" in normal_df else 0,
    "gan_avg_packet_rate": round(float(synthetic_attacks_df["packet_rate"].mean()), 2) if "packet_rate" in synthetic_attacks_df else 0,
    "normal_avg_packet_size": round(float(normal_df["packet_size"].mean()), 2) if "packet_size" in normal_df else 0,
    "gan_avg_packet_size": round(float(synthetic_attacks_df["packet_size"].mean()), 2) if "packet_size" in synthetic_attacks_df else 0,
}

# Combine Real Normal (0) + GAN Synthetic Attacks (1)
normal_df['label'] = 0
synthetic_attacks_df['label'] = 1

balanced_df = pd.concat([normal_df, synthetic_attacks_df], ignore_index=True).sample(frac=1, random_state=42)
X_df = balanced_df[feature_cols]
y = balanced_df['label'].values

# Step 4: Fit RobustScaler (Resilient to live browsing spikes)
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_df)

scaler_path = os.path.join(model_dir, "scaler.pkl")
joblib.dump(scaler, scaler_path)

# Step 5: Train Regularized 1D-CNN Classifier
X_reshaped = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
X_train, X_val, y_train, y_val = train_test_split(
    X_reshaped, y, test_size=0.2, random_state=42, stratify=y
)

model = Sequential([
    Input(shape=(X_scaled.shape[1], 1)),
    Conv1D(filters=32, kernel_size=2, activation='relu', kernel_regularizer=l2(1e-3)),
    MaxPooling1D(pool_size=1),
    Conv1D(filters=64, kernel_size=2, activation='relu', kernel_regularizer=l2(1e-3)),
    Dropout(0.4),
    Flatten(),
    Dense(32, activation='relu', kernel_regularizer=l2(1e-3)),
    Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
print("🔄 Training Regularized GAN-Augmented 1D-CNN...")
cnn_history = model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=32,
    validation_data=(X_val, y_val),
    callbacks=[early_stop],
    verbose=1
)

val_probs = model.predict(X_val, verbose=0).flatten()
val_preds = (val_probs >= 0.5).astype(int)
cm = confusion_matrix(y_val, val_preds)
tn, fp, fn, tp = cm.ravel()
fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
roc_auc = float(roc_auc_score(y_val, val_probs))
report = classification_report(y_val, val_preds, output_dict=True)

model_path = os.path.join(model_dir, "cnn_detector.keras")
model.save(model_path)

# Step 6: Archive Full Run History & Save Current Run Metrics
metrics_path = os.path.join(model_dir, "training_metrics.json")
previous_snapshot = None
run_history = []

if os.path.exists(metrics_path):
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            old_data = json.load(f)
        run_history = old_data.get("run_history", [])
        if "gan_training" in old_data and "cnn_training" in old_data:
            previous_snapshot = {
                "timestamp": old_data.get("trained_at", "Previous Run"),
                "epochs": old_data["gan_training"]["epochs"],
                "final_g_loss": old_data["gan_training"]["g_loss"][-1],
                "final_d_loss": old_data["gan_training"]["d_loss"][-1],
                "g_loss_curve": old_data["gan_training"]["g_loss"],
                "attack_f1": old_data["cnn_training"]["attack_f1"],
                "attack_precision": old_data["cnn_training"].get("attack_precision", 0),
                "attack_recall": old_data["cnn_training"].get("attack_recall", 0),
                "false_positive_rate": old_data["cnn_training"].get("false_positive_rate", 0),
                "sample_count": old_data.get("dataset_stats", {}).get("real_normal_samples", 0),
            }
            if not run_history:
                run_history.append(previous_snapshot)
    except Exception:
        previous_snapshot = None

current_entry = {
    "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "epochs": len(gan_history["d_loss"]),
    "final_g_loss": gan_history["g_loss"][-1],
    "final_d_loss": gan_history["d_loss"][-1],
    "attack_f1": round(float(report["1"]["f1-score"]), 4),
    "attack_precision": round(float(report["1"]["precision"]), 4),
    "attack_recall": round(float(report["1"]["recall"]), 4),
    "false_positive_rate": round(fpr, 4),
    "sample_count": int(n_normal),
}
run_history.append(current_entry)

metrics_payload = {
    "trained_at": current_entry["timestamp"],
    "previous_run": previous_snapshot,
    "run_history": run_history[-10:],
    "fidelity_metrics": fidelity_metrics,
    "distribution_comparison": dist_comparison,
    "dataset_stats": {
        "real_normal_samples": int(n_normal),
        "gan_synthetic_attacks": int(len(synthetic_attacks_df)),
        "features": feature_cols
    },
    "gan_training": {
        "epochs": len(gan_history["d_loss"]),
        "d_loss": gan_history["d_loss"],
        "g_loss": gan_history["g_loss"]
    },
    "cnn_training": {
        "accuracy": [round(float(x), 4) for x in cnn_history.history["accuracy"]],
        "val_accuracy": [round(float(x), 4) for x in cnn_history.history["val_accuracy"]],
        "loss": [round(float(x), 4) for x in cnn_history.history["loss"]],
        "val_loss": [round(float(x), 4) for x in cnn_history.history["val_loss"]],
        "final_val_accuracy": round(float(report["accuracy"]), 4),
        "attack_precision": round(float(report["1"]["precision"]), 4),
        "attack_recall": round(float(report["1"]["recall"]), 4),
        "attack_f1": round(float(report["1"]["f1-score"]), 4),
        "roc_auc": round(roc_auc, 4),
        "false_positive_rate": round(fpr, 4),
        "confusion_matrix": cm.tolist()
    },
    "sample_synthetic_attacks": synthetic_attacks_df[feature_cols].head(8).to_dict(orient="records")
}

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics_payload, f, indent=2)

print(f"🎉 Retrained on {n_normal} behavioral flows | ROC-AUC: {roc_auc:.4f} | FPR: {fpr:.4f}")