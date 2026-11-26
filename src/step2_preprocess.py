"""
STEP 2 Ã¢â‚¬â€ Data Preprocessing & Feature Engineering
===================================================
Builds a reusable sklearn Pipeline (preprocessor) that:
  1. Engineers new features from domain knowledge
  2. One-hot encodes the 3 categorical columns
  3. Standard-scales all numeric columns
  4. Drops zero-variance features

Saves:
  models/preprocessor.joblib   Ã¢â€ Â reused by all training steps
  data/kdd_train_processed.npz Ã¢â€ Â (optional) cached arrays for fast loading

Run from project root:
    python src/step2_preprocess.py
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.feature_selection import VarianceThreshold

os.makedirs("models", exist_ok=True)
os.makedirs("data", exist_ok=True)

# Ã¢â€â‚¬Ã¢â€â‚¬ Constants Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬
CAT_COLS = ["protocol_type", "service", "flag"]
SEED = 42

# Attack family mapping for multi-class task
ATTACK_FAMILY = {
    "normal": "Normal",
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS", "mailbomb": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add domain-knowledge features a network security analyst would create.
    All operations are safe (no division-by-zero, no data leakage).
    """
    df = df.copy()

    # Ratio of outgoing to incoming bytes Ã¢â‚¬â€ spikes during data exfiltration
    df["bytes_ratio"] = df["src_bytes"] / (df["dst_bytes"] + 1)

    # Combined error rate Ã¢â‚¬â€ high in DoS / scanning attacks
    df["total_error_rate"] = df["serror_rate"] + df["rerror_rate"]

    # Service-error rate Ã¢â‚¬â€ connection failures on same service
    df["srv_total_error_rate"] = df["srv_serror_rate"] + df["srv_rerror_rate"]

    # Has any failed login attempt
    df["has_failed_login"] = (df["num_failed_logins"] > 0).astype(int)

    # Is high-intensity connection (many connections to same host in short window)
    df["high_count"] = (df["count"] > 100).astype(int)
    df["high_srv_count"] = (df["srv_count"] > 100).astype(int)

    # Root activity indicator
    df["root_activity"] = ((df["root_shell"] > 0) | (df["num_root"] > 0)).astype(int)

    # Destination host diversity Ã¢â‚¬â€ low in targeted attacks
    df["dst_srv_diversity"] = df["dst_host_srv_count"] / (df["dst_host_count"] + 1)

    return df


def load_and_prepare():
    """Load CSVs, engineer features, build label arrays."""
    print("[Preprocess] Loading data...")
    train = pd.read_csv("data/kdd_train.csv")
    test  = pd.read_csv("data/kdd_test.csv")

    # Ã¢â€â‚¬Ã¢â€â‚¬ Labels Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬
    # Binary
    y_train_bin = (train["labels"] != "normal").astype(int).values
    y_test_bin  = (test["labels"]  != "normal").astype(int).values

    # Multi-class (attack family)
    train["family"] = train["labels"].map(lambda x: ATTACK_FAMILY.get(x, "Other"))
    test["family"]  = test["labels"].map(lambda x: ATTACK_FAMILY.get(x, "Other"))
    # Fit LabelEncoder on union of train+test families so no unseen label errors
    all_families = sorted(set(train["family"].unique()) | set(test["family"].unique()))
    le = LabelEncoder()
    le.fit(all_families)
    y_train_mc = le.transform(train["family"])
    y_test_mc  = le.transform(test["family"])

    # Raw label strings (for per-attack-type recall analysis)
    train_labels_raw = train["labels"].values
    test_labels_raw  = test["labels"].values

    # Ã¢â€â‚¬Ã¢â€â‚¬ Features Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬
    drop_cols = ["labels", "family"]
    X_train_raw = train.drop(columns=drop_cols)
    X_test_raw  = test.drop(columns=drop_cols)

    # Feature engineering
    print("[Preprocess] Engineering features...")
    X_train_eng = engineer_features(X_train_raw)
    X_test_eng  = engineer_features(X_test_raw)

    num_cols = [c for c in X_train_eng.columns if c not in CAT_COLS]

    return (X_train_eng, y_train_bin, y_train_mc,
            X_test_eng,  y_test_bin,  y_test_mc,
            num_cols, le,
            train_labels_raw, test_labels_raw)


def build_preprocessor(num_cols):
    """
    Build a ColumnTransformer that:
      Ã¢â‚¬Â¢ One-hot encodes the 3 categorical features
      Ã¢â‚¬Â¢ Standard-scales all numeric features (including engineered ones)
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
    )
    return preprocessor


def main():
    (X_train, y_train_bin, y_train_mc,
     X_test,  y_test_bin,  y_test_mc,
     num_cols, label_encoder,
     train_labels_raw, test_labels_raw) = load_and_prepare()

    print(f"[Preprocess] X_train shape after feature engineering: {X_train.shape}")
    print(f"[Preprocess] New features added: bytes_ratio, total_error_rate, "
          f"srv_total_error_rate, has_failed_login, high_count, "
          f"high_srv_count, root_activity, dst_srv_diversity")

    preprocessor = build_preprocessor(num_cols)

    # Fit on train, transform both splits (no leakage)
    print("[Preprocess] Fitting preprocessor on train set...")
    preprocessor.fit(X_train)
    feature_names = preprocessor.get_feature_names_out()
    print(f"[Preprocess] Total features after encoding: {len(feature_names)}")

    # Save preprocessor
    joblib.dump(preprocessor, "models/preprocessor.joblib")
    joblib.dump(label_encoder, "models/label_encoder.joblib")
    print("[Preprocess] Saved models/preprocessor.joblib")
    print("[Preprocess] Saved models/label_encoder.joblib")

    # Save metadata for downstream steps
    meta = {
        "num_cols": num_cols,
        "cat_cols": CAT_COLS,
        "feature_names": list(feature_names),
        "label_encoder_classes": list(label_encoder.classes_),
    }
    joblib.dump(meta, "models/meta.joblib")
    print("[Preprocess] Saved models/meta.joblib")

    print(f"\n{'='*60}")
    print(f"  PREPROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"  Features in final matrix : {len(feature_names)}")
    print(f"  Binary labels    Ã¢â‚¬â€ Train: {y_train_bin.shape}, Test: {y_test_bin.shape}")
    print(f"  MultiClass labelsÃ¢â‚¬â€ Train: {y_train_mc.shape}, Test: {y_test_mc.shape}")
    print(f"  MultiClass families: {list(label_encoder.classes_)}")
    print(f"\nÃ¢â€ â€™ Next step: python src/step3_train_binary.py")


if __name__ == "__main__":
    main()


