# Network Intrusion Detection System (NIDS) using Machine Learning

A machine learning project to detect and classify malicious network traffic on the **NSL-KDD** benchmark dataset. The project includes data preprocessing, feature engineering, baseline comparison across multiple classifiers, hyperparameter tuning, model explainability (SHAP), multi-class attack classification, and an interactive Streamlit web dashboard.

---

### Quick Project Summary
- **Domain**: Cybersecurity & Network Anomaly Detection
- **Dataset**: NSL-KDD (125,973 training records, 22,544 test records)
- **Best Model**: Tuned XGBoost Classifier
- **Key Metrics**: **93.91% Test Accuracy**, **99.14% Attack Precision**, **0.9358 F1-Score**
- **Deployment**: Interactive Streamlit Web UI (`app.py`) with real-time inference and report downloads

---

## 1. Problem Statement & Motivation

Traditional firewalls and intrusion detection systems mostly rely on static signature matching (like checking for known malicious byte patterns). While effective against known exploits, signature-based systems fail against zero-day attacks, new attack variants, or stealthy port scanning activities.

The goal of this project is to build an anomaly detection system using Machine Learning that can:
1. Detect whether an incoming network connection is **Normal** or an **Attack** (Binary Classification).
2. Categorize detected attacks into specific families: **DoS**, **Probe**, **R2L**, or **U2R** (Multi-Class Classification).
3. Evaluate how well the model generalizes to **unseen attack types** that never appeared in the training data.
4. Provide explainability using SHAP (Shapley Additive Explanations) so security analysts know *why* an alert was triggered.

---

## 2. Dataset Overview (NSL-KDD)

I used the **NSL-KDD** dataset, an improved benchmark over the older KDD'99 dataset. It eliminates redundant and duplicate connection records so that machine learning models do not get biased toward frequent harmless traffic.

- **Training set (`kdd_train.csv`)**: 125,973 connection records
- **Test set (`kdd_test.csv`)**: 22,544 connection records
- **Features**: 41 original network attributes
  - **3 Categorical**: `protocol_type` (TCP, UDP, ICMP), `service` (HTTP, FTP, SMTP, private, etc.), and `flag` (SF, S0, REJ, etc.)
  - **38 Numeric**: connection duration, byte counts (`src_bytes`, `dst_bytes`), error rates (`serror_rate`, `rerror_rate`), and host-based traffic rates (`count`, `srv_count`, etc.)
- **The Generalization Test**: The test file contains **14 novel attack types** that never appear in the training file (such as `mailbomb`, `mscan`, `saint`, `apache2`, `udpstorm`). This acts as a real-world test to evaluate if the model can catch zero-day attacks.

### Attack Families:
- **DoS (Denial of Service)**: Flooding the target to disrupt services (`neptune`, `smurf`, `back`, `teardrop`, `pod`, `apache2`, `mailbomb`)
- **Probe (Surveillance / Scanning)**: Port scans and network mapping (`ipsweep`, `portsweep`, `nmap`, `satan`, `mscan`)
- **R2L (Remote to Local)**: Gaining unauthorized local access remotely (`guess_passwd`, `warezclient`, `warezmaster`, `ftp_write`)
- **U2R (User to Root)**: Privilege escalation from regular user to root/admin (`buffer_overflow`, `rootkit`, `loadmodule`)

---

## 3. Workflow & Pipeline Architecture

The system is organized into modular scripts inside `src/`:

1. **Step 1 — Exploratory Data Analysis (`src/step1_eda.py`)**:
   Analyzed class distributions, severe class imbalances, feature correlations, and protocol frequencies. Saved visual plots in `reports/eda/`.

2. **Step 2 — Feature Engineering & Preprocessing (`src/step2_preprocess.py`)**:
   - Engineered 8 domain features: `bytes_ratio`, `total_error_rate`, `srv_total_error_rate`, `has_failed_login`, `high_count`, `high_srv_count`, `root_activity`, and `dst_srv_diversity`.
   - Used a leak-free `ColumnTransformer` (One-Hot Encoding for categories, `StandardScaler` for numeric values) fit strictly on the training set.

3. **Step 3 — Baseline Model Training (`src/step3_train_binary.py`)**:
   Trained and benchmarked 4 classifiers using 5-fold Stratified Cross-Validation:
   - Logistic Regression (linear baseline)
   - Multi-Layer Perceptron / MLP (neural network baseline)
   - Random Forest (ensemble bagging)
   - XGBoost (gradient boosting)

4. **Step 4 — Hyperparameter Tuning (`src/step4_tune.py`)**:
   Used Stratified `RandomizedSearchCV` on Random Forest and XGBoost to find optimal parameters (tree depth, learning rate, subsample ratios) for F1-score.

5. **Step 5 — Model Explainability (`src/step5_explain.py`)**:
   Computed SHAP (Shapley Additive Explanations) values using `TreeExplainer` on test samples to rank global feature importances and generate single-prediction waterfall breakdowns.

6. **Step 6 — Multi-Class Classification (`src/step6_multiclass.py`)**:
   Trained multi-class classifiers to predict the exact attack family (Normal, DoS, Probe, R2L, U2R).

7. **Step 7 — Comprehensive Report (`src/step7_report.py`)**:
   Compiles all confusion matrices, ROC curves, performance tables, and SHAP charts into a standalone interactive HTML dashboard (`reports/final_report.html`).

---

## 4. Key Results & Observations

### 1. Binary Classification (Test Set Performance)

| Model | CV F1 (Train) | Test Accuracy | Precision (Attack) | Recall (Attack) | Test F1 | Test ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **XGBoost (Tuned)** | **0.9980** | **93.91%** | **99.14%** | **88.62%** | **0.9358** | **0.9929** |
| **Random Forest (Tuned)** | 0.9979 | 93.68% | 99.13% | 88.17% | 0.9333 | 0.9949 |
| **Random Forest (Default)**| 0.9989 | 93.24% | 99.16% | 87.26% | 0.9283 | 0.9943 |
| **MLP Neural Network** | 0.9968 | 93.41% | 98.01% | 88.65% | 0.9310 | 0.9699 |
| **Logistic Regression** | 0.9710 | 90.55% | 96.26% | 84.42% | 0.8995 | 0.9335 |

**Core Takeaways**:
- **Why is there a gap between Train CV (99.8%) and Test (93.9%)?** The test dataset contains 14 new attack types that the model never encountered in training. A 93.91% score on brand new attack types proves genuine generalization.
- **Low False Alarms**: The attack precision is **99.14%**, meaning the false alarm rate is less than 0.8%—crucial in real-world SOCs to avoid alert fatigue.

### 2. Multi-Class Classification (Attack Families)

| Model | Test Accuracy | Macro F1 | Weighted F1 | Notes |
|---|:---:|:---:|:---:|---|
| **XGBoost MC** | **93.12%** | **0.7252** | **0.9200** | High recall on DoS (95.5%) and Probe (87.7%) |
| **Random Forest MC** | 92.37% | 0.7072 | 0.9114 | Balanced detection across common attack categories |

---

## 5. Project Directory Structure

```text
nids-project/
├── app.py                      # Interactive Streamlit dashboard
├── run_pipeline.py             # Pipeline runner (steps 1 to 7)
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── data/
│   ├── kdd_train.csv           # NSL-KDD Training data (125,973 rows)
│   ├── kdd_test.csv            # NSL-KDD Test data (22,544 rows)
│   └── sample_template.csv     # Sample CSV template for testing uploads
├── models/
│   ├── preprocessor.joblib     # Preprocessor pipeline (OHE + Scaler)
│   ├── label_encoder.joblib    # Attack category encoder
│   ├── xgb_tuned.joblib        # Best tuned binary model (XGBoost)
│   ├── rf_tuned.joblib         # Tuned Random Forest model
│   ├── xgboost_mc.joblib       # 5-class XGBoost model
│   └── random_forest_mc.joblib # 5-class Random Forest model
├── reports/
│   ├── final_report.html       # Standalone HTML report
│   ├── results.csv             # Model comparison metrics
│   ├── eda/                    # EDA charts
│   └── shap/                   # SHAP explainability plots
└── src/
    ├── step1_eda.py            # Data exploration
    ├── step2_preprocess.py     # Preprocessor pipeline
    ├── step3_train_binary.py   # Baseline model training
    ├── step4_tune.py           # Hyperparameter tuning
    ├── step5_explain.py        # SHAP explainability
    ├── step6_multiclass.py     # Multi-class attack family training
    └── step7_report.py         # Compiles final HTML report
```

---

## 6. How to Run

### 1. Installation
```bash
# Clone the repository and navigate inside
git clone <your-repo-url>
cd nids-project

# Install required packages
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web App
```bash
streamlit run app.py
```
- Open `http://localhost:8501` in your browser.
- Select any model from the sidebar (e.g., `Xgb Tuned` or `Xgboost Mc`).
- Click **"📂 Use NSL-KDD Test File (demo)"** or upload any test connection CSV.
- View real-time predictions, probability graphs, ground-truth accuracy, and download prediction outputs.

---

## 7. Limitations & Future Scope

### Current Limitations
1. **Historical Dataset**: NSL-KDD is based on 1999 network traffic. Modern protocols (such as HTTPS/TLS encrypted traffic and IPv6) require evaluation on newer datasets like **CIC-IDS2017** or **UNSW-NB15**.
2. **Imbalanced Classes**: U2R and R2L attacks represent less than 1% of the dataset. Exploring cost-sensitive learning or Deep Autoencoders could further improve sensitivity to rare intrusions.
3. **Batch Inference**: The current web application operates on uploaded CSV connection logs rather than directly sniffing physical network packets.

### Future Scope: Real-Time Network Traffic Inspection
To evolve this project into an active **Real-Time Network Intrusion Prevention System (NIPS)**:
1. **Live Packet Ingestion**: Connect Python's `Scapy` or `libpcap` to passively capture live frames from physical network cards or router SPAN ports without adding latency.
2. **Streaming Flow Aggregation**: Use `CICFlowMeter` to compute bidirectional connection metrics over sliding 2-second time windows.
3. **Low-Latency Inference**: Serve the XGBoost model via an asynchronous API (FastAPI) or message queue (Kafka), evaluating flows in under 2 milliseconds.
4. **Active Defense Integration**: Automatically trigger firewall rules (`iptables` / `nftables` on Linux) to block malicious IPs when attack confidence exceeds 90%.
5. **SIEM Integration**: Forward security alerts to enterprise platforms like the ELK Stack (Elasticsearch, Logstash, Kibana) or Splunk with automated notifications.
