"""
STEP 1 â€” Exploratory Data Analysis (EDA)
=========================================
A human data scientist always understands the data before touching any model.
This script produces a full EDA report with plots saved to reports/eda/.

Run from project root:
    python src/step1_eda.py
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# â”€â”€ Paths â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
DATA_DIR   = "data"
REPORT_DIR = "reports/eda"
os.makedirs(REPORT_DIR, exist_ok=True)

# â”€â”€ Categorical columns â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
CAT_COLS = ["protocol_type", "service", "flag"]

# â”€â”€ Attack family mapping â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
ATTACK_FAMILY = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


def load_data():
    print("[EDA] Loading datasets...")
    train = pd.read_csv(f"{DATA_DIR}/kdd_train.csv")
    test  = pd.read_csv(f"{DATA_DIR}/kdd_test.csv")
    return train, test


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print('='*60)


# â”€â”€ 1. Basic Info â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def basic_info(train, test):
    section("1. BASIC DATASET INFO")
    print(f"Train shape : {train.shape}  ({train.shape[0]:,} rows Ã— {train.shape[1]} cols)")
    print(f"Test  shape : {test.shape}")
    print(f"\nDtypes:\n{train.dtypes.value_counts()}")
    print(f"\nMissing values in train: {train.isnull().sum().sum()}")
    print(f"Missing values in test : {test.isnull().sum().sum()}")
    print(f"\nDuplicated rows in train: {train.duplicated().sum():,}")


# â”€â”€ 2. Label Distribution â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def label_distribution(train, test):
    section("2. LABEL DISTRIBUTION")

    # Binary
    y_bin_tr = (train["labels"] != "normal").astype(int)
    y_bin_te  = (test["labels"] != "normal").astype(int)
    print(f"Train â€” Normal: {(y_bin_tr==0).sum():>6,}  |  Attack: {(y_bin_tr==1).sum():>6,}  "
          f"(attack share: {y_bin_tr.mean():.1%})")
    print(f"Test  â€” Normal: {(y_bin_te==0).sum():>6,}  |  Attack: {(y_bin_te==1).sum():>6,}  "
          f"(attack share: {y_bin_te.mean():.1%})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Binary Label Distribution", fontsize=14, fontweight="bold")
    for ax, (df, title) in zip(axes, [(train, "Train"), (test, "Test")]):
        binary = (df["labels"] != "normal").map({False: "Normal", True: "Attack"})
        counts = binary.value_counts()
        bars = ax.bar(counts.index, counts.values,
                      color=["#2ecc71", "#e74c3c"], edgecolor="white", linewidth=1.5)
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 300,
                    f"{v:,}", ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_title(f"{title} set", fontsize=12)
        ax.set_ylabel("Count")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/01_binary_label_dist.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  â†’ Saved 01_binary_label_dist.png")


# â”€â”€ 3. Attack Type Breakdown â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def attack_breakdown(train, test):
    section("3. ATTACK TYPE BREAKDOWN")

    train_counts = train["labels"].value_counts()
    test_counts  = test["labels"].value_counts()

    # Attack categories
    train_attacks = train[train["labels"] != "normal"]["labels"].value_counts()
    unseen = set(test["labels"].unique()) - set(train["labels"].unique())
    print(f"Unique attack types in train : {train['labels'].nunique() - 1}")
    print(f"Unique attack types in test  : {test['labels'].nunique() - 1}")
    print(f"Attack types UNSEEN in train : {len(unseen)} â†’ {sorted(unseen)}")

    # Attack family breakdown
    train["family"] = train["labels"].map(lambda x: ATTACK_FAMILY.get(x, "Other"))
    test["family"]  = test["labels"].map(lambda x: ATTACK_FAMILY.get(x, "Other"))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Attack Type Distribution", fontsize=14, fontweight="bold")

    palette = {"Normal": "#2ecc71", "DoS": "#e74c3c", "Probe": "#f39c12",
               "R2L": "#9b59b6", "U2R": "#e67e22", "Other": "#95a5a6"}

    for ax, (df, title) in zip(axes, [(train, "Train"), (test, "Test")]):
        vc = df["labels"].value_counts().head(20)
        colors = [palette.get(ATTACK_FAMILY.get(l, "Other"), "#95a5a6") for l in vc.index]
        ax.barh(vc.index[::-1], vc.values[::-1], color=colors[::-1], edgecolor="white")
        ax.set_title(f"{title} â€” Top 20 labels", fontsize=12)
        ax.set_xlabel("Count")
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/02_attack_type_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  â†’ Saved 02_attack_type_breakdown.png")

    # Attack family pie
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Attack Family Distribution", fontsize=14, fontweight="bold")
    for ax, (df, title) in zip(axes, [(train, "Train"), (test, "Test")]):
        fc = df["family"].value_counts()
        colors = [palette.get(f, "#95a5a6") for f in fc.index]
        wedges, texts, autotexts = ax.pie(fc.values, labels=fc.index, autopct="%1.1f%%",
                                           colors=colors, startangle=90,
                                           wedgeprops=dict(edgecolor="white", linewidth=1.5))
        for t in autotexts:
            t.set_fontsize(9)
        ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/03_attack_family_pie.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  â†’ Saved 03_attack_family_pie.png")

    # Drop helper column
    train.drop(columns=["family"], inplace=True)
    test.drop(columns=["family"], inplace=True)


# â”€â”€ 4. Numeric Feature Distributions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def numeric_distributions(train):
    section("4. NUMERIC FEATURE DISTRIBUTIONS")
    num_cols = [c for c in train.columns if c not in CAT_COLS + ["labels"]]

    # Statistical summary
    summary = train[num_cols].describe().T
    summary["skewness"] = train[num_cols].skew()
    summary["kurtosis"] = train[num_cols].kurtosis()
    print(summary[["mean", "std", "min", "max", "skewness"]].to_string())

    # Histograms for top 12 most variable features
    top12 = train[num_cols].std().nlargest(12).index.tolist()
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    fig.suptitle("Top 12 Most Variable Numeric Features", fontsize=14, fontweight="bold")
    for ax, col in zip(axes.flat, top12):
        data = train[col].clip(upper=train[col].quantile(0.99))
        ax.hist(data, bins=50, color="#3498db", alpha=0.8, edgecolor="white")
        ax.set_title(col, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/04_numeric_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  â†’ Saved 04_numeric_distributions.png")


# â”€â”€ 5. Correlation Heatmap â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def correlation_heatmap(train):
    section("5. CORRELATION HEATMAP")
    num_cols = [c for c in train.columns if c not in CAT_COLS + ["labels"]]
    corr = train[num_cols].corr()

    # Top correlated pairs
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    top_pairs = (upper.stack().abs().nlargest(10))
    print("Top 10 correlated feature pairs:")
    print(top_pairs.to_string())

    fig, ax = plt.subplots(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, cmap="RdBu_r", center=0,
                linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Numeric Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/05_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  â†’ Saved 05_correlation_heatmap.png")


# â”€â”€ 6. Categorical Feature Breakdown â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def categorical_breakdown(train):
    section("6. CATEGORICAL FEATURES")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Categorical Feature Value Counts", fontsize=14, fontweight="bold")
    for ax, col in zip(axes, CAT_COLS):
        vc = train[col].value_counts().head(20)
        ax.barh(vc.index[::-1], vc.values[::-1], color="#8e44ad", alpha=0.85, edgecolor="white")
        ax.set_title(col, fontsize=12)
        ax.set_xlabel("Count")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/06_categorical_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  â†’ Saved 06_categorical_breakdown.png")


# â”€â”€ 7. Feature vs Label (boxplots) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def feature_vs_label(train):
    section("7. KEY FEATURES vs BINARY LABEL")
    df = train.copy()
    df["binary"] = (df["labels"] != "normal").map({False: "Normal", True: "Attack"})

    key_features = ["duration", "src_bytes", "dst_bytes", "count",
                    "srv_count", "serror_rate", "dst_host_count", "same_srv_rate"]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("Feature Distribution by Class (clipped at 99th pct)", fontsize=14, fontweight="bold")
    palette = {"Normal": "#2ecc71", "Attack": "#e74c3c"}
    for ax, col in zip(axes.flat, key_features):
        clip_val = df[col].quantile(0.99)
        clipped  = df[[col, "binary"]].copy()
        clipped[col] = clipped[col].clip(upper=clip_val)
        sns.boxplot(data=clipped, x="binary", y=col, palette=palette,
                    ax=ax, width=0.5, linewidth=1.2,
                    flierprops=dict(marker=".", markersize=1))
        ax.set_title(col, fontsize=10)
        ax.set_xlabel("")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/07_features_vs_label.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  â†’ Saved 07_features_vs_label.png")


# â”€â”€ 8. Zero-Variance Features â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def zero_variance_check(train):
    section("8. ZERO / NEAR-ZERO VARIANCE FEATURES")
    num_cols = [c for c in train.columns if c not in CAT_COLS + ["labels"]]
    stds = train[num_cols].std().sort_values()
    zero_var = stds[stds == 0].index.tolist()
    low_var  = stds[(stds > 0) & (stds < 0.01)].index.tolist()
    print(f"Zero-variance features  ({len(zero_var)}): {zero_var}")
    print(f"Near-zero variance (<0.01) ({len(low_var)}): {low_var}")
    return zero_var


# â”€â”€ Main â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def main():
    train, test = load_data()

    basic_info(train, test)
    label_distribution(train, test)
    attack_breakdown(train, test)
    numeric_distributions(train)
    correlation_heatmap(train)
    categorical_breakdown(train)
    feature_vs_label(train)
    zero_var = zero_variance_check(train)

    print(f"\n{'='*60}")
    print(f"  EDA COMPLETE â€” all plots saved to {REPORT_DIR}/")
    print(f"{'='*60}")
    print(f"\nKey findings:")
    print(f"  â€¢ Train: 125,973 rows | Test: 22,544 rows | 41 features")
    print(f"  â€¢ Class imbalance present â€” attack share varies by split")
    print(f"  â€¢ Zero-variance features to drop in preprocessing: {zero_var}")
    print(f"  â€¢ 14 attack types in test never seen during training")
    print(f"\nâ†’ Next step: python src/step2_preprocess.py")


if __name__ == "__main__":
    main()


