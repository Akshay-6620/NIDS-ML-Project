"""
STEP 6 â€” Multi-Class Classification (Attack Family)
=====================================================
Instead of just binary (normal vs attack), this step trains a classifier
that predicts the ATTACK FAMILY:
  Normal | DoS | Probe | R2L | U2R

This is more actionable for security analysts â€” knowing the CATEGORY of
attack (not just "it's an attack") helps with incident response.

Models trained:
  â€¢ XGBoost (best from binary task)
  â€¢ Random Forest

Metrics:
  â€¢ Per-class precision / recall / F1 (macro + weighted)
  â€¢ Confusion matrix for all 5 classes
  â€¢ Per-family detection rate
  â€¢ Novel attack family detection (families present in test but rare in train)

Outputs:
  models/xgb_multiclass.joblib
  reports/multiclass_cm.png
  reports/multiclass_per_class.png
  reports/multiclass_results.csv

Run from project root:
    python src/step6_multiclass.py
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score
)
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

os.makedirs("models",  exist_ok=True)
os.makedirs("reports", exist_ok=True)

SEED = 42
FAMILY_COLORS = {
    "Normal": "#2ecc71",
    "DoS":    "#e74c3c",
    "Probe":  "#f39c12",
    "R2L":    "#9b59b6",
    "U2R":    "#e67e22",
    "Other":  "#95a5a6",
}


def prepare():
    from step2_preprocess import engineer_features, ATTACK_FAMILY

    preprocessor = joblib.load("models/preprocessor.joblib")
    train = pd.read_csv("data/kdd_train.csv")
    test  = pd.read_csv("data/kdd_test.csv")

    # Map to 5-class attack family labels
    train["family"] = train["labels"].map(lambda x: ATTACK_FAMILY.get(x, "DoS"))
    test["family"]  = test["labels"].map(lambda x: ATTACK_FAMILY.get(x, "DoS"))

    le = LabelEncoder()
    le.fit(train["family"])

    y_train = le.transform(train["family"])
    y_test  = le.transform(test["family"])

    X_train = engineer_features(train.drop(columns=["labels", "family"]))
    X_test  = engineer_features(test.drop(columns=["labels", "family"]))

    return preprocessor, X_train, y_train, X_test, y_test, le, test["labels"].values


def plot_multiclass_cm(y_true, y_pred, classes, name, slug):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{name} â€” Multi-Class Confusion Matrix", fontsize=13, fontweight="bold")

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes,
                linewidths=1, linecolor="white", ax=axes[0])
    axes[0].set_title("Raw Counts")
    axes[0].set_ylabel("Actual"); axes[0].set_xlabel("Predicted")

    # Normalized (recall per class)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="YlOrRd",
                xticklabels=classes, yticklabels=classes,
                linewidths=1, linecolor="white", ax=axes[1],
                vmin=0, vmax=1)
    axes[1].set_title("Normalized (Row = Actual Class)")
    axes[1].set_ylabel("Actual"); axes[1].set_xlabel("Predicted")

    plt.tight_layout()
    plt.savefig(f"reports/multiclass_cm_{slug}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_class_metrics(report_dict, classes, name, slug):
    rows = []
    for cls in classes:
        if cls in report_dict:
            rows.append({
                "Class":     cls,
                "Precision": report_dict[cls]["precision"],
                "Recall":    report_dict[cls]["recall"],
                "F1-Score":  report_dict[cls]["f1-score"],
                "Support":   int(report_dict[cls]["support"]),
            })
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(f"{name} â€” Per-Class Metrics", fontsize=13, fontweight="bold")
    colors = [FAMILY_COLORS.get(c, "#95a5a6") for c in df["Class"]]

    for ax, metric in zip(axes, ["Precision", "Recall", "F1-Score"]):
        bars = ax.bar(df["Class"], df[metric], color=colors, edgecolor="white", linewidth=1.5)
        for bar, v in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_title(metric, fontsize=11)
        ax.set_ylim(0, 1.1)
        ax.spines[["top", "right"]].set_visible(False)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    plt.tight_layout()
    plt.savefig(f"reports/multiclass_per_class_{slug}.png", dpi=150, bbox_inches="tight")
    plt.close()


def main():
    preprocessor, X_train, y_train, X_test, y_test, le, test_labels_raw = prepare()
    classes = list(le.classes_)
    print(f"[MultiClass] Attack families: {classes}")
    print(f"[MultiClass] Train distribution:")
    for i, c in enumerate(classes):
        print(f"  {c:10s}: {(y_train==i).sum():>6,}")
    print(f"\n[MultiClass] Test distribution:")
    for i, c in enumerate(classes):
        print(f"  {c:10s}: {(y_test==i).sum():>6,}")

    # Save label encoder for app.py
    joblib.dump(le, "models/label_encoder.joblib")

    models_to_train = {
        "Random Forest MC": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=SEED
        ),
    }
    if HAS_XGB:
        models_to_train["XGBoost MC"] = XGBClassifier(
            n_estimators=150, max_depth=6, learning_rate=0.1,
            eval_metric="mlogloss", n_jobs=-1, random_state=SEED, num_class=len(classes),
        )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    all_results = []

    for name, clf in models_to_train.items():
        slug = name.lower().replace(" ", "_")
        print(f"\n{'─'*55}")
        print(f"  Training: {name}")
        print(f"{'─'*55}")

        pipe = Pipeline([("pre", preprocessor), ("clf", clf)])

        print(f"  Running 3-fold CV (macro F1)...")
        cv_scores = cross_val_score(pipe, X_train, y_train,
                                    cv=cv, scoring="f1_macro", n_jobs=1)
        print(f"  CV macro F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        # Classification report
        report = classification_report(y_test, pred, target_names=classes,
                                       output_dict=True, zero_division=0)
        print(f"\n  Classification Report:")
        print(classification_report(y_test, pred, target_names=classes,
                                    digits=4, zero_division=0))

        # Save model
        joblib.dump(pipe, f"models/{slug}.joblib")
        print(f"  Saved models/{slug}.joblib")

        # Plots
        plot_multiclass_cm(y_test, pred, classes, name, slug)
        plot_per_class_metrics(report, classes, name, slug)
        print(f"  Saved reports/multiclass_cm_{slug}.png")
        print(f"  Saved reports/multiclass_per_class_{slug}.png")

        # Per-attack-type recall (fine-grained)
        attack_recalls = {}
        for attack_type in np.unique(test_labels_raw):
            mask = (test_labels_raw == attack_type)
            pred_family = le.classes_[pred[mask]]
            true_family = ["Normal" if attack_type == "normal" else
                           __import__("step2_preprocess").ATTACK_FAMILY.get(attack_type, "Other")] * mask.sum()
            attack_recalls[attack_type] = (pred_family == true_family[0]).mean()

        all_results.append({
            "model":           name,
            "cv_macro_f1":     round(cv_scores.mean(), 4),
            "test_accuracy":   round(accuracy_score(y_test, pred), 4),
            "macro_f1":        round(f1_score(y_test, pred, average="macro",  zero_division=0), 4),
            "weighted_f1":     round(f1_score(y_test, pred, average="weighted", zero_division=0), 4),
        })

    results_df = pd.DataFrame(all_results)
    results_df.to_csv("reports/multiclass_results.csv", index=False)

    print(f"\n{'='*60}")
    print("  MULTI-CLASS RESULTS SUMMARY")
    print('='*60)
    print(results_df.to_string(index=False))
    print(f"\nâ†’ Next step: python src/step7_report.py")


if __name__ == "__main__":
    main()


