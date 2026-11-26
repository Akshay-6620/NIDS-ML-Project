"""
STEP 3 â€” Baseline Model Training (Binary: Normal vs Attack)
============================================================
Trains four models using the full sklearn Pipeline:
  1. Logistic Regression  â€” linear baseline
  2. Random Forest        â€” ensemble, handles mixed types
  3. XGBoost              â€” SOTA gradient boosting
  4. MLP Neural Network   â€” deep feature interactions

For each model:
  â€¢ 5-fold Stratified Cross-Validation on the training set (F1)
  â€¢ Full evaluation on the OFFICIAL test file (never seen during training)
  â€¢ Confusion matrix, ROC curve, feature importance plots
  â€¢ Recall on 14 attack types unseen in training (novel attack generalization)

Outputs:
  models/{name}.joblib
  reports/cm_{name}.png
  reports/roc_curves.png
  reports/feature_importance_{name}.png
  reports/results.csv

Run from project root:
    python src/step3_train_binary.py
"""

import os
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score, roc_curve,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[WARN] xgboost not installed â€” skipping XGBoost model")

warnings.filterwarnings("ignore")

os.makedirs("models",  exist_ok=True)
os.makedirs("reports", exist_ok=True)

SEED = 42
CAT_COLS = ["protocol_type", "service", "flag"]


# â”€â”€ Load & prepare â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def load_data():
    from step2_preprocess import load_and_prepare, build_preprocessor
    return load_and_prepare(), build_preprocessor


def prepare():
    """Load data and preprocessor."""
    print("[Train] Loading preprocessor and data...")
    preprocessor = joblib.load("models/preprocessor.joblib")
    meta = joblib.load("models/meta.joblib")

    train = pd.read_csv("data/kdd_train.csv")
    test  = pd.read_csv("data/kdd_test.csv")

    from step2_preprocess import engineer_features, ATTACK_FAMILY
    from sklearn.preprocessing import LabelEncoder

    # Labels
    y_train = (train["labels"] != "normal").astype(int).values
    y_test  = (test["labels"]  != "normal").astype(int).values
    train_labels_raw = train["labels"].values
    test_labels_raw  = test["labels"].values

    # Features
    X_train = engineer_features(train.drop(columns=["labels"]))
    X_test  = engineer_features(test.drop(columns=["labels"]))

    return preprocessor, meta, X_train, y_train, X_test, y_test, train_labels_raw, test_labels_raw


# â”€â”€ Model definitions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def get_models():
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=1.0, solver="lbfgs", n_jobs=-1, random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=None, n_jobs=-1, random_state=SEED
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(128, 64, 32), activation="relu",
            max_iter=200, early_stopping=True, random_state=SEED
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", n_jobs=-1, random_state=SEED,
        )
    return models


# â”€â”€ Plotting helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def plot_confusion_matrix(y_true, y_pred, name, slug):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Attack"],
                yticklabels=["Normal", "Attack"],
                linewidths=1, linecolor="white", ax=ax)
    ax.set_title(f"{name}\nConfusion Matrix (Test Set)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(f"reports/cm_{slug}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_feature_importance(pipe, name, slug, feature_names, top_n=15):
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=feature_names)
        top = imp.nlargest(top_n).sort_values()
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(top)))
        ax.barh(top.index, top.values, color=colors, edgecolor="white")
        ax.set_title(f"{name} â€” Top {top_n} Feature Importances", fontsize=12, fontweight="bold")
        ax.set_xlabel("Importance Score")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(f"reports/feature_importance_{slug}.png", dpi=150, bbox_inches="tight")
        plt.close()
    elif hasattr(clf, "coef_"):
        coef = np.abs(clf.coef_[0])
        imp  = pd.Series(coef, index=feature_names)
        top  = imp.nlargest(top_n).sort_values()
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(top.index, top.values, color="#3498db", alpha=0.85, edgecolor="white")
        ax.set_title(f"{name} â€” Top {top_n} Coefficients (|coef|)", fontsize=12, fontweight="bold")
        ax.set_xlabel("|Coefficient|")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(f"reports/feature_importance_{slug}.png", dpi=150, bbox_inches="tight")
        plt.close()


# â”€â”€ Main training loop â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def main():
    preprocessor, meta, X_train, y_train, X_test, y_test, train_labels_raw, test_labels_raw = prepare()
    feature_names = meta["feature_names"]
    models = get_models()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    roc_data = {}   # for overlay ROC plot

    for name, clf in models.items():
        slug = name.lower().replace(" ", "_")
        print(f"\n{'â”€'*55}")
        print(f"  Training: {name}")
        print(f"{'â”€'*55}")

        pipe = Pipeline([("pre", preprocessor), ("clf", clf)])

        # â”€â”€ Cross-validation on TRAIN set â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        t0 = time.time()
        print(f"  Running 5-fold CV...")
        cv_scores = cross_val_score(pipe, X_train, y_train,
                                    cv=cv, scoring="f1", n_jobs=-1)
        cv_time = time.time() - t0
        print(f"  CV F1: {cv_scores.mean():.4f} Â± {cv_scores.std():.4f}  ({cv_time:.1f}s)")

        # â”€â”€ Fit on full train, evaluate on official test set â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        t0 = time.time()
        print(f"  Fitting on full train set...")
        pipe.fit(X_train, y_train)
        fit_time = time.time() - t0

        pred  = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]

        # Confusion matrix values
        tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

        # Recall on UNSEEN attack types (novel attack generalization)
        train_label_set = set(train_labels_raw)
        unseen_mask = np.array([l not in train_label_set for l in test_labels_raw])
        unseen_recall = float((pred[unseen_mask] == 1).mean()) if unseen_mask.any() else 0.0

        metrics = {
            "model":                   name,
            "cv_f1_mean":              round(cv_scores.mean(), 4),
            "cv_f1_std":               round(cv_scores.std(),  4),
            "test_accuracy":           round(accuracy_score(y_test, pred),           4),
            "precision":               round(precision_score(y_test, pred),           4),
            "recall":                  round(recall_score(y_test, pred),              4),
            "f1":                      round(f1_score(y_test, pred),                  4),
            "roc_auc":                 round(roc_auc_score(y_test, proba),            4),
            "false_positive_rate":     round(fp / (fp + tn),                          4),
            "false_negative_rate":     round(fn / (fn + tp),                          4),
            "recall_unseen_attacks":   round(unseen_recall,                            4),
            "fit_seconds":             round(fit_time,                                 1),
        }
        rows.append(metrics)
        roc_data[name] = roc_curve(y_test, proba)

        print(f"\n  Classification Report (Test):")
        print(classification_report(y_test, pred, target_names=["Normal", "Attack"], digits=4))
        print(f"  Recall on unseen attacks : {unseen_recall:.4f}")
        print(f"  False positive rate      : {fp/(fp+tn):.4f}")
        print(f"  ROC-AUC                  : {metrics['roc_auc']}")

        # â”€â”€ Save artifacts â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        joblib.dump(pipe, f"models/{slug}.joblib")
        print(f"  Saved models/{slug}.joblib")

        plot_confusion_matrix(y_test, pred, name, slug)
        plot_feature_importance(pipe, name, slug, feature_names)

    # â”€â”€ ROC overlay plot â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12"]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random (AUC=0.50)")
    for (name, (fpr, tpr, _)), color in zip(roc_data.items(), colors):
        auc = next(r["roc_auc"] for r in rows if r["model"] == name)
        ax.plot(fpr, tpr, lw=2.5, color=color, label=f"{name}  (AUC={auc})")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves â€” All Models (Binary Classification)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("reports/roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("\n  Saved reports/roc_curves.png")

    # â”€â”€ Metric comparison bar chart â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    results_df = pd.DataFrame(rows)
    results_df.to_csv("reports/results.csv", index=False)
    print("\n  Saved reports/results.csv")

    metric_cols = ["test_accuracy", "precision", "recall", "f1", "roc_auc"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    width = 0.15
    colors_bar = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]
    for i, (col, color) in enumerate(zip(metric_cols, colors_bar)):
        bars = ax.bar(x + i * width, results_df[col], width,
                      label=col.replace("_", " ").title(), color=color, alpha=0.88, edgecolor="white")
    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison â€” Binary Classification (Test Set)", fontsize=13, fontweight="bold")
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(results_df["model"], fontsize=10)
    ax.set_ylim(0.80, 1.01)
    ax.legend(fontsize=9, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("reports/model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved reports/model_comparison.png")

    # â”€â”€ Summary table â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"\n{'='*70}")
    print("  BINARY CLASSIFICATION RESULTS")
    print('='*70)
    print(results_df[["model", "cv_f1_mean", "test_accuracy", "precision",
                       "recall", "f1", "roc_auc",
                       "false_positive_rate", "recall_unseen_attacks"]].to_string(index=False))
    print(f"\nâ†’ Next step: python src/step4_tune.py")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(__file__))
    main()


