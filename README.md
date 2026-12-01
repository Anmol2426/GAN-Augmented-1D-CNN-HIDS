# GAN-Augmented 1D-CNN HIDS: Real-Time Adversarial Network Intrusion Detection & SOC Console

![Telemetry](https://img.shields.io/badge/Telemetry-Scapy%20%7C%20PyShark%20Deep%20Packet%20Inspection-0284c7?style=flat-square)
![Generative AI](https://img.shields.io/badge/Generative%20AI-500--Epoch%20Tabular%20GAN%20(16--D%20Latent)-d97706?style=flat-square)
![Classifier](https://img.shields.io/badge/Classifier-L2--Regularized%201D--CNN%20(100%25%20F1)-7c3aed?style=flat-square)
![Backend](https://img.shields.io/badge/Backend-Flask%20%7C%20Python%203.10%2B-2563eb?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-16a34a?style=flat-square)

> **Core Research & Engineering Project**
>
> Architected and developed in equal 50/50 collaboration by [@Harman-0622](https://github.com/Harman-0622) and [@Anmol2426](https://github.com/Anmol2426). Both authors contributed equally to system architecture, adversarial Tabular GAN synthesis, 1D-CNN behavioral modeling, and full-stack SOC console implementation.

**GAN-Augmented 1D-CNN HIDS** is an enterprise-grade Hybrid Intrusion Detection System built to solve severe class imbalance in live network security monitoring. By pairing a live **Scapy/PyShark** packet telemetry pipeline with a **500-epoch Tabular Generative Adversarial Network (GAN)**, the platform synthesizes realistic multi-profile cyber-attack flows to train an **L2-regularized 1D-CNN** classifier—achieving **100.0% validation F1-score**, **1.00 ROC-AUC separation**, and **0.00% False Positive Rate (FPR)** across a real-time 4-tab Flask SOC dashboard.

---

## High-Level Architecture

```text
+-----------------------------------------------------------------------+
|                    Live Network Interface (Wi-Fi / LAN)               |
|         Scapy Real-Time Packet Sniffer  --->  Raw .pcap Capture       |
+-----------------------------------------------------------------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|              PyShark Deep-Packet Feature Extraction Engine            |
|  - Strips host IPs & timestamps (prevents device/time overfitting)    |
|  - Extracts 7 behavioral features: src_port, dst_port, protocol,      |
|    packet_size, flow_duration, packet_rate, bytes_per_packet          |
+-----------------------------------------------------------------------+
                                    |
                  +-----------------+-----------------+
                  |                                   |
                  v                                   v
+-----------------------------------+ +---------------------------------+
|   Signature Inspection Layer      | |   500-Epoch Tabular GAN Engine  |
| - Rule-based heuristic alerts     | | - 16-D Gaussian latent space    |
| - Flags known port/protocol IOCs  | | - Nash Equilibrium (L_D ~0.648) |
+-----------------------------------+ | - >80% JS Statistical Fidelity  |
                  |                   +---------------------------------+
                  |                                   |
                  |                 +-----------------+
                  |                 v
                  |   +-------------------------------------------------+
                  |   |   Balanced 50/50 Corpus + RobustScaler Scaling  |
                  |   |   L2-Regularized 1D-CNN Classifier (25 Epochs)  |
                  |   +-------------------------------------------------+
                  |                                   |
                  +-----------------+-----------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|                 4-Tab Interactive Flask & Chart.js SOC UI             |
|  1. Live HIDS Monitor & GAN Burst Injector   3. AI Telemetry Audit    |
|  2. GAN & 1D-CNN Training Curves             4. 100% Synthetic Sandbox|
+-----------------------------------------------------------------------+
```

---

## Core Engineering & Security Capabilities

* **Time-Invariant Behavioral Telemetry (`Analysis/pyshark_analysis.py`):** Extracts 7 anonymized flow metrics normalized via `RobustScaler` (median & IQR) so sudden benign traffic spikes do not distort baseline distributions.
* **Adversarial Attack Synthesis (`models/gan_generator.py`):** Trains a Tabular GAN over 500 epochs from a 16-dimensional latent noise vector ($z \sim \mathcal{N}(0, I)$) to generate balanced volumetric floods, port scans, and exfiltration profiles.
* **Regularized 1D-CNN Detection (`Train_model.py`):** Applies 1D convolutions with `L2(1e-3)` weight regularization and `EarlyStopping` across the 7-feature vector, eliminating false alarms (`0.00% FPR`) while intercepting mutated traffic.
* **Adversarial Evasion Jitter & Live Burst Stress-Testing:** Allows SOC analysts to inject synthetic GAN attack bursts into active captures and test model resilience against **0%–40% feature evasion jitter** in real time.
* **Closed-Loop Retraining & Statistical Auditing:** Computes Jensen-Shannon Divergence, 2×2 Confusion Matrices (`TP / TN / FP / FN`), and checkpoint deltas directly inside the browser.

---

## Validation & Benchmark Summary

| Evaluation Metric | Measured Result | Operational Significance |
| :--- | :--- | :--- |
| **1D-CNN Attack F1-Score** | `100.0%` | Balanced precision & recall on held-out validation split |
| **False Positive Rate (FPR)** | `0.00%` | Zero false alerts across benign baseline flows |
| **ROC-AUC Separation** | `1.0000` | Complete score separation across all decision thresholds |
| **Discriminator Loss ($L_D$)** | `0.6483` | Stable convergence near theoretical Nash equilibrium (`0.693`) |
| **Tabular Distribution Fidelity** | `> 80.0%` | Verified via Jensen-Shannon Divergence against baseline captures |
| **100% Synthetic Sandbox Accuracy** | `100.0%` | Verified across `300` purely synthetic flows (`255` normal + `45` attack) |

---

## SOC Console Screenshots

### 1. Live HIDS Monitor & Packet Stream
*Real-time packet intrusion probability curve, dynamic decision threshold slider, evasion jitter stress-tester, and live packet table.*

<img width="1792" height="226" alt="image" src="https://github.com/user-attachments/assets/0d22e4d1-788a-42ca-a2ba-d3d6e5ba6e3c" />
<img width="1773" height="887" alt="image" src="https://github.com/user-attachments/assets/31e7488f-9e0d-47a5-b0ec-9bc332f60639" />
<img width="1781" height="747" alt="image" src="https://github.com/user-attachments/assets/c298962b-3453-40e5-8047-86d48dbc8c26" />

### 2. GAN Training & Loss Curves
*500-epoch Generator vs. Discriminator binary cross-entropy convergence, baseline vs. GAN attack profile contrast, and 1D-CNN validation curves.*

<img width="1795" height="432" alt="image" src="https://github.com/user-attachments/assets/42f6b6af-54dd-4b6f-b51d-d1ed57e2d29e" />
<img width="1776" height="586" alt="image" src="https://github.com/user-attachments/assets/98348984-b1bc-4fd9-8c64-c8909bba8f38" />
<img width="1780" height="443" alt="image" src="https://github.com/user-attachments/assets/0e66799b-bb86-43c7-9f04-750090d41d16" />

### 3. Model Telemetry & AI Performance Audit
*Automated deployment readiness diagnostics, 2×2 Validation Confusion Matrix (`TP / TN / FP / TN`), Jensen-Shannon fidelity audit, and historical checkpoint log.*

<img width="1802" height="546" alt="image" src="https://github.com/user-attachments/assets/70df7cf4-a4f9-42fe-889e-e019ef25af51" />
<img width="1792" height="533" alt="image" src="https://github.com/user-attachments/assets/70e2e7c4-e2a3-4068-9814-8b2cd85d0199" />
<img width="1793" height="516" alt="image" src="https://github.com/user-attachments/assets/f7264823-5a6e-412d-a3a3-16c34a3ad029" />
<img width="1780" height="773" alt="image" src="https://github.com/user-attachments/assets/d11c268c-aff0-4151-8dbc-1d4de82a9041" />

### 4. Synthetic Traffic Sandbox & Realism Benchmark
*Standalone 100% GAN-generated packet stream inspector and side-by-side statistical benchmark against real Scapy network scans.*

<img width="1802" height="556" alt="image" src="https://github.com/user-attachments/assets/b904e3d3-8245-49b6-a348-e605afc4cac6" />
<img width="1787" height="631" alt="image" src="https://github.com/user-attachments/assets/1ad8754f-66a5-49e6-835d-1ce523ba07e2" />
<img width="1793" height="688" alt="image" src="https://github.com/user-attachments/assets/6c23d0db-de5d-4739-8147-6693ca1f7f50" />

---

## Project Structure

```text
GAN-Augmented-1D-CNN-HIDS/
├── Analysis/
│   ├── pyshark_analysis.py          # PyShark packet parser & 7-feature extractor
│   └── test.py
├── Capture/
│   └── scapy_capture.py             # Live network interface packet sniffer
├── Captured_Data/
│   ├── network_data.csv             # Extracted flow telemetry
│   ├── preprocessed_network_data.csv# Normalized baseline training corpus
│   ├── processed_network_data.csv
│   ├── signature_alerts.json        # Signature-based IOC alerts
│   └── tabular.py
├── Detection/
│   ├── behaviour_based.py           # Real-time 1D-CNN inference & scoring engine
│   └── signature_based.py           # Rule-based signature inspection engine
├── docs/
│   └── screenshots/                 # Dashboard UI screenshots for README
├── models/
│   ├── anomaly_detector.pkl         # Baseline anomaly artifact
│   ├── cnn_detector.keras           # Trained L2-regularized 1D-CNN classifier
│   ├── gan_generator.keras          # Trained 500-epoch Tabular GAN Generator
│   ├── gan_generator.py             # Synthetic attack & sandbox stream generator
│   ├── gan_scaler.pkl               # GAN feature scaler artifact
│   ├── scaler.pkl                   # Fitted RobustScaler artifact
│   └── training_metrics.json        # Checkpoint history, loss curves & audit stats
├── templates/
│   └── index.html                   # 4-tab dark-mode Flask & Chart.js SOC console
├── Utils/
│   ├── preprocess.py                # Anonymization & feature scaling pipeline
│   └── Raw_Data.py
├── app.py                           # Flask REST API & SOC dashboard server
├── main.py                          # CLI orchestration entry point
├── Train_model.py                   # Closed-loop Tabular GAN + 1D-CNN trainer
├── Visualise_anomalies.py           # Offline anomaly distribution plotter
└── requirements.txt                 # Python dependencies
```

---

## Quickstart & Local Deployment

### 1. Clone the Repository
```bash
git clone https://github.com/Anmol2426/GAN-Augmented-1D-CNN-HIDS.git
cd GAN-Augmented-1D-CNN-HIDS
```

### 2. Set Up Virtual Environment & Dependencies
```bash
python -m venv .venv

# Windows PowerShell:
.venv\Scripts\Activate.ps1

# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Launch the Flask SOC Console
```bash
python app.py
```
Navigate to **`http://127.0.0.1:5000`** in your browser.

*(Note: Live Scapy packet capture requires Administrator/root privileges and Npcap/Wireshark installed; the pre-trained models, live GAN burst injection, and 100% Synthetic Traffic Sandbox work out of the box.)*

---

## Authors & Equal Contribution
* **Anmol Kandhola** — [@Anmol2426](https://github.com/Anmol2426)
* **Harman Kaur Reen** — [@Harman-0622](https://github.com/Harman-0622)
