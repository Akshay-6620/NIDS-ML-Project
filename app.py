"""
app.py — NIDS Streamlit Dashboard (Enhanced)
=============================================
Features:
  • Upload a CSV → get binary predictions + attack family predictions
  • Select any trained model (binary or multi-class)
  • Interactive metrics dashboard
  • Download predictions CSV
  • SHAP explanation preview (if shap installed)

Run:
    streamlit run app.py
"""

import glob
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NIDS — Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  [data-testid="stAppViewContainer"] { background: #0f1117; }
  [data-testid="stSidebar"] { background: #1a1d2e; }
  .metric-card {
    background: #1a1d2e; border: 1px solid #2d3356;
    border-radius: 12px; padding: 1.25rem; text-align: center;
  }
  .metric-card .val {
    font-size: 2.2rem; font-weight: 800;
    background: linear-gradient(90deg, #6366f1, #22d3ee);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }
  .metric-card .lbl { color: #94a3b8; font-size: .85rem; }
  .attack-badge {
    display: inline-block; padding: .2rem .7rem;
    border-radius: 999px; font-size: .8rem; font-weight: 700;
    background: #7f1d1d; color: #fca5a5;
  }
  .normal-badge {
    display: inline-block; padding: .2rem .7rem;
    border-radius: 999px; font-size: .8rem; font-weight: 700;
    background: #14532d; color: #86efac;
  }
</style>
""", unsafe_allow_html=True)

# ── Canonical NSL-KDD Features ────────────────────────────────────────────────
CANONICAL_FEATURES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds',
    'is_host_login', 'is_guest_login', 'count', 'srv_count', 'serror_rate',
    'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
    'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate',
    'dst_host_serror_rate', 'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
    'dst_host_srv_rerror_rate'
]

# ── Helper: load feature engineering ──────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Ensure base columns exist for feature engineering
    for col in ["src_bytes", "dst_bytes", "serror_rate", "rerror_rate",
                "srv_serror_rate", "srv_rerror_rate", "num_failed_logins",
                "count", "srv_count", "root_shell", "num_root",
                "dst_host_srv_count", "dst_host_count"]:
        if col not in df.columns:
            df[col] = 0.0

    df["bytes_ratio"]          = df["src_bytes"].fillna(0) / (df["dst_bytes"].fillna(0) + 1.0)
    df["total_error_rate"]     = df["serror_rate"].fillna(0) + df["rerror_rate"].fillna(0)
    df["srv_total_error_rate"] = df["srv_serror_rate"].fillna(0) + df["srv_rerror_rate"].fillna(0)
    df["has_failed_login"]     = (df["num_failed_logins"].fillna(0) > 0).astype(int)
    df["high_count"]           = (df["count"].fillna(0) > 100).astype(int)
    df["high_srv_count"]       = (df["srv_count"].fillna(0) > 100).astype(int)
    df["root_activity"]        = ((df["root_shell"].fillna(0) > 0) | (df["num_root"].fillna(0) > 0)).astype(int)
    df["dst_srv_diversity"]    = df["dst_host_srv_count"].fillna(0) / (df["dst_host_count"].fillna(0) + 1.0)
    return df


def prepare_uploaded_dataframe(df_raw: pd.DataFrame):
    """
    Standardize, clean, and validate any uploaded CSV:
    - Auto-detects headerless NSL-KDD / KDD99 files
    - Normalizes column names (case-insensitive, whitespace-trimmed)
    - Isolates label / ground truth columns
    - Drops auxiliary non-feature columns
    - Imputes missing columns gracefully or warns if completely incompatible
    """
    df = df_raw.copy()

    # 1. Detect if the CSV has NO header row
    first_row_vals = [str(x).lower().strip() for x in df.columns[:5]]
    looks_headerless = any(p in first_row_vals for p in ["tcp", "udp", "icmp"]) or \
                       all(str(c).isdigit() for c in df.columns)

    if looks_headerless and len(df.columns) in [41, 42, 43]:
        # Reset column names
        cols = list(CANONICAL_FEATURES)
        if len(df.columns) >= 42:
            cols.append("labels")
        if len(df.columns) == 43:
            cols.append("difficulty")
        df.columns = cols

    # 2. Normalize column names (strip whitespace and lowercase)
    df.columns = [str(c).strip().lower() for c in df.columns]

    # 3. Detect and extract ground truth label column
    true_labels = None
    for cand in ["labels", "label", "class", "attack", "attack_type", "target", "outcome", "category"]:
        if cand in df.columns:
            true_labels = df[cand].values
            df = df.drop(columns=[cand])
            break

    # 4. Remove unneeded metadata columns
    for meta_col in ["unnamed: 0", "id", "index", "difficulty", "difficulty_level", "timestamp", "time", "date"]:
        if meta_col in df.columns:
            df = df.drop(columns=[meta_col])

    # 5. Check compatibility with network traffic feature set
    matched_features = [c for c in CANONICAL_FEATURES if c in df.columns]

    if len(matched_features) < 5:
        # Incompatible file
        return None, None, {
            "status": "incompatible",
            "found_cols": list(df.columns),
            "matched_count": len(matched_features)
        }

    # 6. Auto-impute missing features with safe defaults
    imputed_count = 0
    for col in CANONICAL_FEATURES:
        if col not in df.columns:
            imputed_count += 1
            if col == "protocol_type":
                df[col] = "tcp"
            elif col == "service":
                df[col] = "other"
            elif col == "flag":
                df[col] = "SF"
            else:
                df[col] = 0.0

    # Fill NaNs if present
    for col in df.columns:
        if col in ["protocol_type", "service", "flag"]:
            df[col] = df[col].fillna("other").astype(str)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # 7. Apply domain feature engineering
    df_eng = engineer_features(df)

    # 8. Align strictly to preprocessor feature expectations
    if os.path.exists("models/preprocessor.joblib"):
        pre = joblib.load("models/preprocessor.joblib")
        if hasattr(pre, "feature_names_in_"):
            for exp_col in pre.feature_names_in_:
                if exp_col not in df_eng.columns:
                    df_eng[exp_col] = 0.0
            df_eng = df_eng[list(pre.feature_names_in_)]

    return df, df_eng, {
        "status": "ok",
        "imputed_count": imputed_count,
        "true_labels": true_labels
    }


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ NIDS Dashboard")
    st.markdown("---")

    # Gather all trained models
    model_paths = sorted(glob.glob("models/*.joblib"))
    model_paths = [p for p in model_paths
                   if not any(x in p for x in ["preprocessor", "meta", "label_encoder"])]

    if not model_paths:
        st.error("No trained models found.\nRun: `python run_pipeline.py`")
        st.stop()

    model_choice = st.selectbox(
        "🤖 Select Model",
        model_paths,
        format_func=lambda x: os.path.basename(x).replace(".joblib", "").replace("_", " ").title()
    )

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
    **Dataset**: NSL-KDD  
    **Task**: Binary (Normal/Attack) + Multi-class (Attack Family)  
    **Features**: 41 original + 8 engineered  
    """)

    st.markdown("---")
    if os.path.exists("reports/final_report.html"):
        with open("reports/final_report.html", "rb") as f:
            st.download_button(
                "📄 Download Full Report",
                data=f.read(),
                file_name="nids_report.html",
                mime="text/html",
            )

# ── Main header ────────────────────────────────────────────────────────────────
st.markdown("# 🛡️ Network Intrusion Detection System")
st.markdown("**Upload a CSV of network connections to detect intrusions in real-time.**")

# ── Load model ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(path):
    return joblib.load(path)

model = load_model(model_choice)
model_name = os.path.basename(model_choice).replace(".joblib", "").replace("_", " ").title()
st.info(f"🤖 Active model: **{model_name}**")

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_predict, tab_results, tab_about = st.tabs(["🔍 Predict", "📊 Results", "📋 About"])

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1: PREDICT
# ════════════════════════════════════════════════════════════════════════════════
with tab_predict:
    st.markdown("### Upload Network Connections CSV")
    st.markdown("The CSV should have the same columns as the NSL-KDD dataset "
                "(41 feature columns). A `labels` column is optional.")

    uploaded = st.file_uploader("Choose a CSV file", type=["csv"], key="upload")

    # Demo & Template download buttons
    col_demo, col_tmpl = st.columns([1, 1])
    with col_demo:
        if st.button("📂 Use NSL-KDD Test File (demo)") and os.path.exists("data/kdd_test.csv"):
            sample_df = pd.read_csv("data/kdd_test.csv").head(500)
            st.session_state["demo_df"] = sample_df
            st.success("Loaded first 500 rows of kdd_test.csv as demo data.")
    with col_tmpl:
        if os.path.exists("data/sample_template.csv"):
            with open("data/sample_template.csv", "rb") as f:
                st.download_button(
                    "📥 Download Sample CSV Template",
                    data=f.read(),
                    file_name="nids_sample_template.csv",
                    mime="text/csv",
                    help="Download a valid 25-row CSV formatted with the exact columns expected by the models."
                )

    df_input = None
    if uploaded:
        try:
            df_input = pd.read_csv(uploaded)
        except Exception as e:
            st.error(f"Could not parse uploaded CSV file: {e}")
            st.stop()
    elif "demo_df" in st.session_state:
        df_input = st.session_state["demo_df"]

    if df_input is not None:
        # Standardize, clean, and align input
        clean_df, X_eng, prep_info = prepare_uploaded_dataframe(df_input)

        if prep_info.get("status") == "incompatible":
            st.error("❌ **Incompatible CSV Columns**")
            found = prep_info.get("found_cols", [])
            st.warning(
                f"The uploaded CSV has columns: `{found[:8]}` (total {len(found)} columns).\n\n"
                f"This Machine Learning model is specifically trained on **network intrusion traffic features** "
                f"(`duration`, `protocol_type`, `service`, `flag`, `src_bytes`, `dst_bytes`, `count`, etc.).\n\n"
                f"💡 **How to fix:** Click **'📥 Download Sample CSV Template'** above to view or use the exact expected columns."
            )
            st.stop()

        if prep_info.get("imputed_count", 0) > 0:
            st.info(f"ℹ️ Note: Auto-filled {prep_info['imputed_count']} missing feature(s) with standard default values.")

        true_labels = prep_info.get("true_labels")
        X = clean_df.copy()

        # Feature inference
        try:
            pred = model.predict(X_eng)
            proba_all = model.predict_proba(X_eng)

            # Is it a multi-class model?
            is_multiclass = hasattr(model.named_steps.get("clf"), "n_classes_") and \
                            model.named_steps["clf"].n_classes_ > 2

            if is_multiclass:
                if os.path.exists("models/label_encoder.joblib"):
                    le = joblib.load("models/label_encoder.joblib")
                    normal_idx = list(le.classes_).index("Normal") if "Normal" in le.classes_ else 1
                    family_pred = le.inverse_transform(pred)
                else:
                    normal_idx = 1
                    family_pred = np.array([f"Class {p}" for p in pred])
                proba = 1.0 - proba_all[:, normal_idx]
            else:
                proba = proba_all[:, 1]
                family_pred = np.where(pred == 1, "Attack", "Normal")
        except Exception as e:
            st.error(f"Prediction error: {e}")
            st.info("Ensure the CSV values are numeric or standard network traffic values.")
            st.stop()

        # Build output dataframe
        out = X.copy()
        out["prediction"]         = family_pred if is_multiclass else np.where(pred == 1, "ATTACK", "normal")
        out["attack_probability"] = proba.round(4)
        if true_labels is not None:
            out["true_label"] = true_labels

        # ── KPI metrics row ────────────────────────────────────────────────
        n_attack  = int((family_pred != "Normal").sum()) if is_multiclass else int((pred == 1).sum())
        n_normal  = len(pred) - n_attack
        attack_pct = n_attack / len(pred)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📦 Total Records",     f"{len(out):,}")
        col2.metric("🔴 Flagged as Attack", f"{n_attack:,}")
        col3.metric("🟢 Normal",            f"{n_normal:,}")
        col4.metric("⚠️ Attack Share",      f"{attack_pct:.1%}")

        # ── Charts ────────────────────────────────────────────────────────
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(4, 3), facecolor="#1a1d2e")
            ax.set_facecolor("#1a1d2e")
            labels_pie = ["Normal", "Attack"]
            sizes_pie  = [n_normal, n_attack]
            colors_pie = ["#22c55e", "#ef4444"]
            wedges, texts, autotexts = ax.pie(
                sizes_pie, labels=labels_pie, autopct="%1.1f%%",
                colors=colors_pie, startangle=90,
                wedgeprops=dict(edgecolor="#0f1117", linewidth=2)
            )
            for t in texts + autotexts:
                t.set_color("white")
            ax.set_title("Prediction Distribution", color="white", fontweight="bold")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        with c2:
            fig, ax = plt.subplots(figsize=(4, 3), facecolor="#1a1d2e")
            ax.set_facecolor("#1a1d2e")
            ax.hist(proba, bins=50, color="#6366f1", alpha=0.85, edgecolor="#0f1117")
            ax.axvline(0.5, color="#ef4444", lw=1.5, linestyle="--", label="threshold=0.5")
            ax.set_xlabel("Attack Probability", color="white")
            ax.set_ylabel("Count", color="white")
            ax.set_title("Probability Distribution", color="white", fontweight="bold")
            ax.tick_params(colors="white")
            ax.spines[["top", "right", "bottom", "left"]].set_color("#2d3356")
            ax.legend(facecolor="#1a1d2e", labelcolor="white")
            st.pyplot(fig, use_container_width=True)
            plt.close()

        # ── Results table ──────────────────────────────────────────────────
        st.markdown("### 📋 Prediction Results")
        st.markdown("*Sorted by attack probability (highest risk first)*")
        st.dataframe(
            out.sort_values("attack_probability", ascending=False),
            use_container_width=True,
            height=400,
        )

        # ── Download ───────────────────────────────────────────────────────
        st.download_button(
            "⬇️ Download Predictions CSV",
            data=out.to_csv(index=False),
            file_name="nids_predictions.csv",
            mime="text/csv",
        )

        # ── True label accuracy (if labels provided) ───────────────────────
        if true_labels is not None:
            st.markdown("### ✅ Ground-Truth Comparison")
            y_true_bin = (pd.Series(true_labels) != "normal").astype(int).values
            y_pred_bin = (family_pred != "Normal").astype(int) if is_multiclass else (pred == 1).astype(int)
            from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
            acc = accuracy_score(y_true_bin, y_pred_bin)
            f1  = f1_score(y_true_bin, y_pred_bin, zero_division=0)
            auc = roc_auc_score(y_true_bin, proba)
            m1, m2, m3 = st.columns(3)
            m1.metric("Detection Accuracy", f"{acc:.4f}")
            m2.metric("Detection F1 Score", f"{f1:.4f}")
            m3.metric("ROC-AUC",            f"{auc:.4f}")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2: RESULTS
# ════════════════════════════════════════════════════════════════════════════════
with tab_results:
    st.markdown("### 📊 Training Results")

    if os.path.exists("reports/results.csv"):
        st.markdown("#### Binary Classification")
        st.dataframe(pd.read_csv("reports/results.csv"), use_container_width=True)
    if os.path.exists("reports/tuning_results.csv"):
        st.markdown("#### Hyperparameter Tuning")
        st.dataframe(pd.read_csv("reports/tuning_results.csv"), use_container_width=True)
    if os.path.exists("reports/multiclass_results.csv"):
        st.markdown("#### Multi-Class (Attack Family)")
        st.dataframe(pd.read_csv("reports/multiclass_results.csv"), use_container_width=True)

    st.markdown("### 📈 Plots")
    plot_files = sorted(glob.glob("reports/*.png"))
    if plot_files:
        cols = st.columns(2)
        for i, pf in enumerate(plot_files):
            cols[i % 2].image(pf, caption=os.path.basename(pf), use_container_width=True)
    else:
        st.info("Run the pipeline first: `python run_pipeline.py`")

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3: ABOUT
# ════════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown("""
    ## 🛡️ NIDS — ML Pipeline

    ### Dataset
    **NSL-KDD** — 125,973 training / 22,544 test samples  
    41 features (3 categorical + 38 numeric) + 8 engineered features

    ### Pipeline Steps
    | Step | Script | Description |
    |---|---|---|
    | 1 | `step1_eda.py` | Exploratory Data Analysis |
    | 2 | `step2_preprocess.py` | Feature Engineering + Preprocessing |
    | 3 | `step3_train_binary.py` | Binary Model Training (4 models) |
    | 4 | `step4_tune.py` | Hyperparameter Tuning (RandomizedSearchCV) |
    | 5 | `step5_explain.py` | SHAP Explainability |
    | 6 | `step6_multiclass.py` | Multi-Class Attack Family Detection |
    | 7 | `step7_report.py` | Final HTML Report Generation |

    ### Attack Families
    | Family | Examples |
    |---|---|
    | 🟢 Normal | Legitimate traffic |
    | 🔴 DoS | neptune, smurf, teardrop, back |
    | 🟡 Probe | ipsweep, nmap, portsweep, satan |
    | 🟣 R2L | guess_passwd, warezclient, warezmaster |
    | 🟠 U2R | buffer_overflow, rootkit, loadmodule |

    ### Run the pipeline
    ```bash
    pip install -r requirements.txt
    python run_pipeline.py
    streamlit run app.py
    ```
    """)
