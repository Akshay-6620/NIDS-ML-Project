# Network Intrusion Detection System (NIDS) using Machine Learning

A machine learning project to detect and classify malicious network traffic on the **NSL-KDD** benchmark dataset. The project includes data preprocessing, feature engineering, baseline comparison across multiple classifiers, hyperparameter tuning, model explainability (SHAP), multi-class attack classification, and an interactive Streamlit web app.

---

## 1. Problem Statement & Motivation

Traditional firewalls and intrusion detection systems mostly rely on signature-based detection (like matching known byte sequences or rules). While this works well for known exploits, it fails against zero-day attacks, new attack variations, or subtle port scanning activities.

The goal of this project is to build an anomaly and signature detection pipeline using Machine Learning that can:
1. Detect whether an incoming network connection is **Normal** or an **Attack** (Binary Classification).
2. Categorize detected attacks into specific families: **DoS**, **Probe**, **R2L**, or **U2R** (Multi-Class Classification).
3. Evaluate how well the model generalizes to **unseen attack types** that never appeared in the training data.
4. Explain *why* a particular connection was flagged using SHAP (Shapley Additive Explanations).

---

## 2. Dataset Overview (NSL-KDD)

I used the **NSL-KDD** dataset, which is an improved version of the classic KDD'99 dataset. It solves several inherent problems of KDD'99 by removing duplicate records and adjusting the difficulty level so models don't become biased toward frequent redundant records.

- **Training set (`kdd_train.csv`)**: 125,973 connection records
- **Test set (`kdd_test.csv`)**: 22,544 connection records
- **Features**: 41 original attributes
  - 3 categorical features: `protocol_type` (tcp, udp, icmp), `service` (http, ftp, smtp, private, etc.), and `flag` (SF, S0, REJ, etc.)
  - 38 continuous/numeric features: connection duration, byte counts (`src_bytes`, `dst_bytes`), error rates (`serror_rate`, `rerror_rate`), and host-based traffic statistics (`count`, `srv_count`, etc.)
- **Key Challenge**: The official test set includes **14 novel attack types** (like `mailbomb`, `mscan`, `saint`, `udpstorm`, `apache2`) that are intentionally absent from the training set. This tests the model's true generalization ability on unfamiliar traffic.

### Attack Family Mapping:
- **DoS (Denial of Service)**: `neptune`, `smurf`, `back`, `teardrop`, `pod`, `land`, `apache2`, `mailbomb`, `processtable`, `udpstorm`
- **Probe (Surveillance / Scanning)**: `ipsweep`, `portsweep`, `nmap`, `satan`, `mscan`, `saint`
- **R2L (Remote to Local / Unauthorized Access)**: `guess_passwd`, `warezclient`, `warezmaster`, `ftp_write`, `imap`, `phf`, `spy`, `httptunnel`, `sendmail`
- **U2R (User to Root / Privilege Escalation)**: `buffer_overflow`, `rootkit`, `loadmodule`, `perl`, `sqlattack`, `xterm`

---

## 3. Project Workflow & Pipeline

The project is structured into modular steps inside `src/`:

1. **Exploratory Data Analysis (`src/step1_eda.py`)**:
   Analyzed label distributions, class imbalance, correlations, and protocol frequencies. Generated distribution and correlation charts saved in `reports/eda/`.

2. **Feature Engineering & Preprocessing (`src/step2_preprocess.py`)**:
   - Built 8 domain-specific features: `bytes_ratio` (src to dst ratio), `total_error_rate`, `srv_total_error_rate`, `has_failed_login`, `high_count`, `high_srv_count`, `root_activity`, and `dst_srv_diversity`.
   - Used scikit-learn's `ColumnTransformer` to one-hot encode categorical features and standard-scale numeric features.
   - The preprocessor is fit strictly on training data to prevent any data leakage.

3. **Baseline Model Training (`src/step3_train_binary.py`)**:
   Trained four different classifiers using 5-fold Stratified Cross-Validation on the training set and evaluated them on the official test set:
   - Logistic Regression (linear baseline)
   - Multi-Layer Perceptron / MLP (neural network baseline)
   - Random Forest (ensemble bagging)
   - XGBoost (gradient boosting)

4. **Hyperparameter Tuning (`src/step4_tune.py`)**:
   Tuned Random Forest and XGBoost using Stratified `RandomizedSearchCV` optimizing for F1-score. The tuned estimators were refit on the full training dataset.

5. **Model Explainability with SHAP (`src/step5_explain.py`)**:
   Applied `shap.TreeExplainer` on the best model to generate global beeswarm summaries, feature importance plots, dependence curves, and single-connection waterfall explanations in `reports/shap/`.

6. **Multi-Class Classification (`src/step6_multiclass.py`)**:
   Trained multi-class classifiers to predict the exact attack family (Normal, DoS, Probe, R2L, U2R). Evaluated using per-class precision, recall, F1, and confusion matrices.

7. **Report Generation (`src/step7_report.py`)**:
   Compiles all evaluation tables, ROC curves, confusion matrices, and SHAP plots into a standalone HTML dashboard report (`reports/final_report.html`).

---

## 4. Key Results

### Binary Classification (Test Set Performance)

| Model | CV F1 (Train) | Test Accuracy | Precision (Attack) | Recall (Attack) | Test F1 | Test ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **XGBoost (Tuned)** | **0.9980** | **93.91%** | **99.14%** | **88.62%** | **0.9358** | **0.9929** |
| **Random Forest (Tuned)** | 0.9979 | 93.68% | 99.13% | 88.17% | 0.9333 | 0.9949 |
| **Random Forest (Default)**| 0.9989 | 93.24% | 99.16% | 87.26% | 0.9283 | 0.9943 |
| **MLP (Neural Net)** | 0.9968 | 93.41% | 98.01% | 88.65% | 0.9310 | 0.9699 |
| **Logistic Regression** | 0.9710 | 90.55% | 96.26% | 84.42% | 0.8995 | 0.9335 |

**Observations**:
- XGBoost achieved the best overall balance of F1-score (0.9358) and accuracy (93.91%).
- While cross-validation on the training set reached ~99.8% F1, the test set scored ~93.6%. This gap is expected and realistic because the test set contains 14 new attack types that were never seen during training.
- Precision on attacks remained very high (> 99%), keeping false alarm rates under 0.8%.

### Multi-Class Classification (Attack Families)

| Model | Test Accuracy | Macro F1 | Weighted F1 | Notes |
|---|:---:|:---:|:---:|---|
| **XGBoost MC** | **93.12%** | **0.7252** | **0.9200** | High recall on DoS (95.5%) and Probe (87.7%) |
| **Random Forest MC** | 92.37% | 0.7072 | 0.9114 | Consistent performance, slightly lower on R2L |

*Note: R2L and U2R have lower recall because they make up less than 1% of the training dataset (severe real-world imbalance).*

---

## 5. Project Directory Structure

```text
nids-project/
├── app.py                      # Interactive Streamlit web application
├── run_pipeline.py             # Master script to run steps 1 to 7 sequentially
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── data/
│   ├── kdd_train.csv           # NSL-KDD Training data (125,973 rows)
│   ├── kdd_test.csv            # NSL-KDD Test data (22,544 rows)
│   └── sample_template.csv     # 25-row sample template for testing uploads
├── models/
│   ├── preprocessor.joblib     # Fitted ColumnTransformer (OHE + Scaler)
│   ├── label_encoder.joblib    # Multi-class attack family encoder
│   ├── xgb_tuned.joblib        # Best binary classifier (Tuned XGBoost)
│   ├── rf_tuned.joblib         # Tuned Random Forest model
│   ├── xgboost_mc.joblib       # 5-class XGBoost model
│   └── random_forest_mc.joblib # 5-class Random Forest model
├── reports/
│   ├── final_report.html       # Standalone HTML report
│   ├── results.csv             # Baseline model comparison numbers
│   ├── tuning_results.csv      # Hyperparameter search results
│   ├── multiclass_results.csv  # 5-class evaluation results
│   ├── eda/                    # Visualizations from exploratory data analysis
│   └── shap/                   # Feature importance & explainability plots
└── src/
    ├── step1_eda.py            # Data exploration & plotting
    ├── step2_preprocess.py     # Feature engineering & preprocessing pipeline
    ├── step3_train_binary.py   # Training 4 baseline models
    ├── step4_tune.py           # RandomizedSearchCV hyperparameter tuning
    ├── step5_explain.py        # SHAP explainability analysis
    ├── step6_multiclass.py     # Multi-class attack family classification
    └── step7_report.py         # Compiles final HTML dashboard
```

---

## 6. How to Run the Project

### Prerequisites
Make sure Python 3.10+ is installed.

```bash
# 1. Clone or navigate to the project directory
cd nids-project

# 2. Install dependencies
pip install -r requirements.txt
```

### Running the Web Dashboard (Recommended for Demo)
To launch the interactive user interface:
```bash
streamlit run app.py
```
- Open `http://localhost:8501` in your browser.
- Select any trained model from the sidebar (e.g., `Xgb Tuned` or `Xgboost Mc`).
- Click **"📂 Use NSL-KDD Test File (demo)"** to test immediately, or upload any connection CSV.
- Download predictions, view probability distributions, or download the full HTML report.

### Re-running the Full Training Pipeline (Optional)
All models and reports are already trained and saved in `models/` and `reports/`. However, if you want to retrain from scratch:
```bash
# Run all 7 steps end-to-end
python run_pipeline.py

# Or run individual steps
python src/step4_tune.py
python src/step5_explain.py
python src/step6_multiclass.py
```

---

## 7. Limitations & Future Scope

### Current Limitations
1. **Dataset Age**: NSL-KDD is derived from the classic DARPA/KDD'99 benchmark. While it remains one of the most widely cited datasets in academic literature, modern encrypted traffic (HTTPS/TLS 1.3) and IPv6 traffic are not fully captured. Testing the pipeline on newer datasets such as **CIC-IDS2017** or **UNSW-NB15** is a natural next step.
2. **Class Imbalance in Rare Exploits**: Attacks like User-to-Root (U2R) and Remote-to-Local (R2L) represent less than 1% of the training dataset. Consequently, while DoS and Probe achieve >90% recall, rare classes remain harder to detect. Techniques like SMOTE, focal loss, or semi-supervised anomaly detection (e.g., Deep Autoencoders) could be explored to boost rare-attack sensitivity.
3. **Offline Batch Processing**: The current prototype performs batch inference on uploaded CSV logs rather than live, inline packet inspection.

### Future Scope: Real-Time Network Traffic Inspection Architecture
To transition this project from an offline research prototype into an active, enterprise-grade **Real-Time Network Intrusion Prevention System (NIPS)**, the following modules can be implemented:

1. **Live Packet Sniffing & Ingestion**:
   - Integrate raw packet capture tools using Python libraries like **`Scapy`** or native packet capture drivers via **`libpcap` / `tcpdump`**.
   - Deploy network sensors on gateway routers or mirror ports (SPAN) to passively listen to inbound and outbound Ethernet/Wi-Fi frames without introducing network latency.

2. **Real-Time Flow Aggregation (Streaming Feature Extraction)**:
   - Use an automated flow engine (such as **`CICFlowMeter`** or custom socket buffers) to aggregate raw individual IP packets into bidirectional network flows.
   - Compute the 41 statistical connection metrics (such as connection duration, byte counts, TCP flag distributions, error rates, and host-frequency counters) over dynamic sliding time windows (e.g., 2-second intervals).

3. **Sub-Millisecond Inference Pipeline**:
   - Stream the extracted connection vectors into an inference microservice (using **FastAPI** or a message broker like **Apache Kafka / RabbitMQ**).
   - The compiled XGBoost model (`xgb_tuned.joblib`) executes predictions in under 2 milliseconds, making real-time inline evaluation feasible even under high gigabit throughput.

4. **Automated Active Defense (IPS & Firewall Triggering)**:
   - Close the loop from passive detection to active prevention: when a connection's predicted attack probability exceeds a threshold (e.g., $p > 0.90$), automatically trigger firewall commands:
     - On Linux: dynamically append rules to **`iptables`** or **`nftables`** to drop packets from the offending source IP address.
     - In software-defined networks (SDN): push OpenFlow flow-removal rules to network switches to quarantine compromised hosts.

5. **SIEM Integration & Real-Time Alerting**:
   - Stream flagged intrusion events into central Security Information and Event Management (SIEM) platforms like **Elasticsearch / Logstash / Kibana (ELK Stack)** or **Splunk**.
   - Set up automated webhook notifications (via Slack, Discord, or email alerts) to notify system administrators of suspicious activity in real time.
