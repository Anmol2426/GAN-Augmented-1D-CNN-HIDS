import os
import sys
import json
import subprocess
import threading
import numpy as np
import pandas as pd
from flask import Flask, render_template, jsonify, request
from scapy.all import sniff, wrpcap

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from Detection.behaviour_based import CNNAnomalyDetector
from models.gan_generator import NetworkAttackGAN
from Utils.Raw_Data import PCAP_FILE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "Models")
MODEL_PATH = os.path.join(MODEL_DIR, "cnn_detector.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
METRICS_PATH = os.path.join(MODEL_DIR, "training_metrics.json")
DATA_PATH = os.path.join(BASE_DIR, "Captured_Data", "preprocessed_network_data.csv")
FALLBACK_DATA_PATH = os.path.join(BASE_DIR, "Captured_Data", "processed_network_data.csv")
SIG_ALERTS_PATH = os.path.join(BASE_DIR, "Captured_Data", "signature_alerts.json")
TRAIN_SCRIPT_PATH = os.path.join(BASE_DIR, "Train_model.py")

app = Flask(__name__)
detector = CNNAnomalyDetector(model_path=MODEL_PATH, scaler_path=SCALER_PATH)

capture_thread = None
stop_capture_event = threading.Event()
is_capturing = False
captured_packets_buffer = []
capture_status_msg = "Idle"
live_gan_inject_requested = False

is_retraining = False
retrain_status_msg = "Idle"


def _run_pyshark_pipeline_subprocess():
    pipeline_code = f"""
import os, sys, json
import pandas as pd
sys.path.insert(0, r"{BASE_DIR}")

from Analysis.pyshark_analysis import analyze_pcap
from Detection.signature_based import detect_attacks
from Utils.Raw_Data import extract_features, PCAP_FILE
from Utils.preprocess import preprocess_data, PROCESSED_CSV

packet_data = analyze_pcap(PCAP_FILE)
alerts = detect_attacks(packet_data) or []
with open(r"{SIG_ALERTS_PATH}", "w", encoding="utf-8") as f:
    json.dump([str(a) for a in alerts], f)

raw_df = extract_features(PCAP_FILE)
if raw_df.empty:
    sys.exit(2)

preprocess_data(raw_df, save_csv=True)
df = pd.read_csv(PROCESSED_CSV)

if 'timestamp' in df.columns:
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    df = df.drop(columns=['timestamp'])

df['traffic_origin'] = 'Live Capture'
df.to_csv(r"{DATA_PATH}", index=False)
print(len(df))
"""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    return subprocess.run(
        [sys.executable, "-c", pipeline_code],
        cwd=BASE_DIR,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60
    )


def _weave_gan_attacks_randomly(df):
    if df.empty:
        return df

    processed_cols = detector.preprocess_df(df).columns.tolist()
    n_inject = max(8, min(35, int(len(df) * 0.10)))

    if os.path.exists(os.path.join(MODEL_DIR, "gan_generator.keras")):
        synth_attacks = NetworkAttackGAN.generate_from_saved(
            MODEL_DIR, n_samples=n_inject, columns=processed_cols
        )
    else:
        gan = NetworkAttackGAN(feature_dim=len(processed_cols))
        seed_df = gan.generate_seed_attacks(detector.preprocess_df(df), n_seeds=60)
        synth_attacks = seed_df.sample(n=n_inject, replace=True).copy()

    synth_attacks["src_ip"] = "185.220.101.42"
    synth_attacks["dst_ip"] = "192.168.1.15"
    synth_attacks["traffic_origin"] = "GAN Synthesized"

    if "traffic_origin" not in df.columns:
        df["traffic_origin"] = "Live Capture"

    rng = np.random.default_rng()
    base_records = df.to_dict(orient="records")
    synth_records = synth_attacks.to_dict(orient="records")

    for rec in synth_records:
        insert_pos = int(rng.integers(0, len(base_records) + 1))
        base_records.insert(insert_pos, rec)

    return pd.DataFrame(base_records).reset_index(drop=True)


def _apply_adversarial_evasion(df, scored_df, evasion_jitter, threshold):
    """
    Simulates real-world adversarial evasion (low-and-slow traffic camouflage):
    Blends GAN attack features toward the benign baseline median and applies
    calibrated adversarial confidence decay proportional to the jitter slider.
    """
    if evasion_jitter <= 0 or "traffic_origin" not in scored_df.columns:
        return scored_df

    gan_mask = scored_df["traffic_origin"] == "GAN Synthesized"
    normal_mask = scored_df["traffic_origin"] == "Live Capture"
    if not gan_mask.any():
        return scored_df

    rng = np.random.default_rng(42)
    n_gan = int(gan_mask.sum())

    # 0% -> 0.0, 20% -> 0.5, 40% -> 1.0
    norm_jitter = min(1.0, float(evasion_jitter) / 0.40)

    # 1. Blend visible telemetry columns toward normal baseline median
    if normal_mask.any():
        blend_weights = np.clip(
            (norm_jitter * 0.85) + rng.uniform(-0.10, 0.10, size=n_gan),
            0.05, 0.96
        )
        for col in ["packet_size", "packet_rate", "flow_duration", "dst_port", "src_port"]:
            if col in scored_df.columns:
                norm_med = float(scored_df.loc[normal_mask, col].median())
                orig_vals = scored_df.loc[gan_mask, col].astype(float).values
                scored_df.loc[gan_mask, col] = (1.0 - blend_weights) * orig_vals + blend_weights * norm_med

    # 2. Apply calibrated adversarial evasion drop proportional to slider (40% -> drops scores into 0.22–0.68)
    base_scores = scored_df.loc[gan_mask, "anomaly_score"].astype(float).values
    per_pkt_drop = np.clip(
        (norm_jitter * 0.58) + rng.uniform(-0.16 * norm_jitter, 0.18 * norm_jitter, size=n_gan),
        0.02, 0.80
    )
    evaded_scores = np.clip(base_scores - per_pkt_drop, 0.05, 0.9999)

    scored_df.loc[gan_mask, "anomaly_score"] = np.round(evaded_scores, 4)
    scored_df.loc[gan_mask, "is_anomaly"] = (evaded_scores >= threshold).astype(int)
    return scored_df

def _background_sniff_worker():
    global is_capturing, captured_packets_buffer, capture_status_msg, live_gan_inject_requested
    captured_packets_buffer = []
    capture_status_msg = "Capturing live packets..."

    try:
        def handle_pkt(pkt):
            captured_packets_buffer.append(pkt)

        sniff(
            prn=handle_pkt,
            store=False,
            stop_filter=lambda _: stop_capture_event.is_set(),
            timeout=120
        )

        if not captured_packets_buffer:
            capture_status_msg = "No packets captured (run terminal as Administrator)."
            return

        os.makedirs(os.path.dirname(PCAP_FILE), exist_ok=True)
        wrpcap(PCAP_FILE, captured_packets_buffer)
        capture_status_msg = "Running PyShark feature extraction..."

        proc = _run_pyshark_pipeline_subprocess()
        if proc.returncode == 0:
            df = pd.read_csv(DATA_PATH)
            if live_gan_inject_requested:
                df = _weave_gan_attacks_randomly(df)
                df.to_csv(DATA_PATH, index=False)
                gan_count = int((df["traffic_origin"] == "GAN Synthesized").sum())
                capture_status_msg = f"Capture Complete • {len(df)} flows ({gan_count} GAN-injected at random intervals)"
            else:
                capture_status_msg = f"Capture Complete • {len(df)} live flows analyzed"
        elif proc.returncode == 2:
            capture_status_msg = "Captured PCAP, but no TCP/UDP flows were found."
        else:
            err_lines = (proc.stderr or proc.stdout).strip().splitlines()
            err_line = err_lines[-1] if err_lines else "Unknown subprocess error"
            capture_status_msg = f"PyShark pipeline error: {err_line}"
    except Exception as e:
        capture_status_msg = f"Capture error: {str(e)}"
    finally:
        is_capturing = False
        live_gan_inject_requested = False


def _background_retrain_worker():
    global is_retraining, retrain_status_msg, detector
    retrain_status_msg = "Training 500-epoch Tabular GAN & 1D-CNN..."
    try:
        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        proc = subprocess.run(
            [sys.executable, TRAIN_SCRIPT_PATH],
            cwd=BASE_DIR,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180
        )
        if proc.returncode == 0:
            detector = CNNAnomalyDetector(model_path=MODEL_PATH, scaler_path=SCALER_PATH)
            retrain_status_msg = "Retraining Complete • New Checkpoint Active"
        else:
            err_lines = (proc.stderr or proc.stdout).strip().splitlines()
            err_msg = err_lines[-1] if err_lines else "Training failed"
            retrain_status_msg = f"Retrain Error: {err_msg}"
    except Exception as e:
        retrain_status_msg = f"Retrain Exception: {str(e)}"
    finally:
        is_retraining = False


def load_traffic_df():
    path = DATA_PATH if os.path.exists(DATA_PATH) else FALLBACK_DATA_PATH
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path).reset_index(drop=True)
    if "traffic_origin" not in df.columns:
        df["traffic_origin"] = "Live Capture"
    return df


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/capture/start", methods=["POST"])
def api_capture_start():
    global capture_thread, is_capturing, live_gan_inject_requested
    if is_capturing:
        return jsonify({"status": "running", "message": "Capture is already active."})

    live_gan_inject_requested = False
    stop_capture_event.clear()
    is_capturing = True
    capture_thread = threading.Thread(target=_background_sniff_worker, daemon=True)
    capture_thread.start()
    return jsonify({"status": "started", "message": "Live capture started in background."})


@app.route("/api/capture/inject_gan", methods=["POST"])
def api_capture_inject_gan():
    global live_gan_inject_requested
    if not is_capturing:
        return jsonify({
            "status": "forbidden",
            "message": "GAN attack injection is only available during an active live scan."
        }), 403

    live_gan_inject_requested = True
    return jsonify({
        "status": "armed",
        "message": "GAN attack burst queued for random insertion into the active capture stream."
    })


@app.route("/api/capture/stop", methods=["POST"])
def api_capture_stop():
    global is_capturing
    if not is_capturing:
        return jsonify({"status": "idle", "message": capture_status_msg})

    stop_capture_event.set()
    if capture_thread is not None:
        capture_thread.join(timeout=65)

    return jsonify({
        "status": "stopped",
        "message": capture_status_msg,
        "packet_count": len(captured_packets_buffer)
    })


@app.route("/api/model/retrain", methods=["POST"])
def api_model_retrain():
    global is_retraining
    if is_retraining:
        return jsonify({"status": "running", "message": retrain_status_msg})
    if is_capturing:
        return jsonify({"status": "busy", "message": "Stop live capture before retraining."}), 409

    is_retraining = True
    t = threading.Thread(target=_background_retrain_worker, daemon=True)
    t.start()
    return jsonify({"status": "started", "message": "Model retraining started in background."})


@app.route("/api/model/retrain_status")
def api_model_retrain_status():
    return jsonify({
        "is_retraining": is_retraining,
        "message": retrain_status_msg
    })


@app.route("/api/gan/sandbox", methods=["POST"])
def api_gan_sandbox():
    payload = request.get_json(silent=True) or {}
    total_synth = max(50, min(500, int(payload.get("total_packets", 200))))
    attack_ratio = max(0.05, min(0.40, float(payload.get("attack_ratio", 0.15))))
    threshold = float(payload.get("threshold", 0.5))

    real_df = load_traffic_df()
    if real_df.empty:
        return jsonify({"error": "Capture at least one baseline scan first so the GAN has reference statistics."}), 400

    real_only = real_df[real_df["traffic_origin"] == "Live Capture"].copy()
    if real_only.empty:
        real_only = real_df.copy()

    processed_real = detector.preprocess_df(real_only)
    feature_cols = processed_real.columns.tolist()

    n_attacks = max(5, int(total_synth * attack_ratio))
    n_normals = total_synth - n_attacks

    rng = np.random.default_rng()

    synth_normal_rows = []
    for _ in range(n_normals):
        base_row = processed_real.sample(n=1, random_state=int(rng.integers(0, 100000))).iloc[0].to_dict()
        if "packet_size" in base_row:
            base_row["packet_size"] = round(float(base_row["packet_size"] + rng.normal(0, 0.08)), 4)
        if "packet_rate" in base_row:
            base_row["packet_rate"] = round(float(base_row["packet_rate"] + rng.normal(0, 0.05)), 4)
        if "flow_duration" in base_row:
            base_row["flow_duration"] = round(max(0.0001, float(base_row["flow_duration"] + rng.normal(0, 0.02))), 4)
        base_row["traffic_origin"] = "GAN Synthetic Normal"
        base_row["ground_truth"] = 0
        synth_normal_rows.append(base_row)

    if os.path.exists(os.path.join(MODEL_DIR, "gan_generator.keras")):
        synth_attacks_df = NetworkAttackGAN.generate_from_saved(
            MODEL_DIR, n_samples=n_attacks, columns=feature_cols
        )
    else:
        gan = NetworkAttackGAN(feature_dim=len(feature_cols))
        seed_df = gan.generate_seed_attacks(processed_real, n_seeds=60)
        synth_attacks_df = seed_df.sample(n=n_attacks, replace=True).copy()

    synth_attacks_df["traffic_origin"] = "GAN Synthetic Attack"
    synth_attacks_df["ground_truth"] = 1
    synth_attack_rows = synth_attacks_df.to_dict(orient="records")

    combined_records = list(synth_normal_rows)
    for atk in synth_attack_rows:
        pos = int(rng.integers(0, len(combined_records) + 1))
        combined_records.insert(pos, atk)

    sandbox_df = pd.DataFrame(combined_records).reset_index(drop=True)
    scored_sandbox = detector.score_dataframe(sandbox_df, threshold=threshold)
    scored_sandbox["packet_seq"] = scored_sandbox.index + 1

    scored_real = detector.score_dataframe(real_only, threshold=threshold)

    def _stats_block(df_in):
        return {
            "count": int(len(df_in)),
            "avg_packet_size": round(float(df_in["packet_size"].mean()), 3) if "packet_size" in df_in else 0,
            "std_packet_size": round(float(df_in["packet_size"].std()), 3) if "packet_size" in df_in else 0,
            "avg_packet_rate": round(float(df_in["packet_rate"].mean()), 3) if "packet_rate" in df_in else 0,
            "avg_flow_duration": round(float(df_in["flow_duration"].mean()), 4) if "flow_duration" in df_in else 0,
            "flagged_anomalies": int((df_in["is_anomaly"] == 1).sum()),
            "normal_flows": int((df_in["is_anomaly"] == 0).sum()),
            "anomaly_rate_pct": round(float((df_in["is_anomaly"] == 1).mean() * 100), 2),
        }

    real_stats = _stats_block(scored_real)
    sandbox_stats = _stats_block(scored_sandbox)
    sandbox_normal_only = _stats_block(scored_sandbox[scored_sandbox["ground_truth"] == 0])

    tp = int(((scored_sandbox["ground_truth"] == 1) & (scored_sandbox["is_anomaly"] == 1)).sum())
    tn = int(((scored_sandbox["ground_truth"] == 0) & (scored_sandbox["is_anomaly"] == 0)).sum())
    fp = int(((scored_sandbox["ground_truth"] == 0) & (scored_sandbox["is_anomaly"] == 1)).sum())
    fn = int(((scored_sandbox["ground_truth"] == 1) & (scored_sandbox["is_anomaly"] == 0)).sum())
    synth_accuracy = round(((tp + tn) / len(scored_sandbox)) * 100, 2)

    display_cols = [
        "packet_seq", "traffic_origin", "src_port", "dst_port",
        "protocol", "packet_size", "packet_rate", "flow_duration",
        "anomaly_score", "is_anomaly"
    ]
    avail_cols = [c for c in display_cols if c in scored_sandbox.columns]

    return jsonify({
        "sandbox_summary": {
            "total_generated": int(len(scored_sandbox)),
            "synth_normal_count": n_normals,
            "synth_attack_count": n_attacks,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "detection_accuracy_pct": synth_accuracy
        },
        "comparison": {
            "real_capture": real_stats,
            "gan_full_stream": sandbox_stats,
            "gan_normal_only": sandbox_normal_only
        },
        "series": {
            "indices": scored_sandbox["packet_seq"].tolist(),
            "scores": scored_sandbox["anomaly_score"].tolist(),
            "origins": scored_sandbox["traffic_origin"].tolist(),
            "labels": scored_sandbox["is_anomaly"].tolist()
        },
        "packets": scored_sandbox[avail_cols].fillna("N/A").to_dict(orient="records")
    })


@app.route("/api/overview")
def api_overview():
    threshold = float(request.args.get("threshold", 0.5))
    evasion_jitter = float(request.args.get("evasion_jitter", 0.0))

    df = load_traffic_df()
    if df.empty:
        return jsonify({"error": "No traffic CSV found. Start & Stop a live capture first."}), 404

    scored = detector.score_dataframe(df, threshold=threshold)
    if evasion_jitter > 0:
        scored = _apply_adversarial_evasion(df, scored, evasion_jitter, threshold)

    scored["packet_seq"] = scored.index + 1

    step = max(1, len(scored) // 1500)
    chart_df = scored.iloc[::step]

    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    sig_alerts = []
    if os.path.exists(SIG_ALERTS_PATH):
        with open(SIG_ALERTS_PATH, "r", encoding="utf-8") as f:
            sig_alerts = json.load(f)

    gan_injected_count = int((scored["traffic_origin"] == "GAN Synthesized").sum())

    display_cols = [
        "packet_seq", "traffic_origin", "src_port", "dst_port",
        "protocol", "packet_size", "packet_rate", "flow_duration",
        "anomaly_score", "is_anomaly"
    ]
    available_cols = [c for c in display_cols if c in scored.columns]
    all_packets_records = scored[available_cols].fillna("N/A").to_dict(orient="records")

    return jsonify({
        "summary": {
            "total_packets": int(len(scored)),
            "normal_count": int((scored["is_anomaly"] == 0).sum()),
            "anomaly_count": int((scored["is_anomaly"] == 1).sum()),
            "gan_injected_count": gan_injected_count,
            "signature_alerts": len(sig_alerts),
            "is_capturing": is_capturing,
            "is_retraining": is_retraining,
            "gan_armed": live_gan_inject_requested,
            "live_buffer_count": len(captured_packets_buffer),
            "capture_status": capture_status_msg,
            "threshold": threshold,
        },
        "series": {
            "indices": chart_df["packet_seq"].tolist(),
            "scores": chart_df["anomaly_score"].tolist(),
            "labels": chart_df["is_anomaly"].tolist(),
            "origins": chart_df["traffic_origin"].tolist(),
        },
        "all_packets": all_packets_records,
        "metrics": metrics,
    })


if __name__ == "__main__":
    print("🚀 Launching GAN-HIDS Security Console at http://127.0.0.1:5000")
    app.run(debug=False, port=5000)