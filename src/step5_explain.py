"""
STEP 5 â€” SHAP Explainability
==============================
Uses SHAP (SHapley Additive exPlanations) to explain the best model's predictions.

A human data scientist always asks:
  "WHY did the model flag this connection as an attack?"
SHAP gives mathematically rigorous, per-feature answers.

Plots generated:
  1. SHAP Summary (beeswarm)   â€” global feature importance across all test samples
  2. SHAP Bar Plot             â€” mean |SHAP| per feature (compact bar chart)
  3. SHAP Waterfall Plot       â€” single-prediction explanation (top confidence attack)
  4. SHAP Dependence Plot      â€” how src_bytes SHAP value varies with feature value
  5. SHAP Force Plot (HTML)    â€” interactive single-prediction breakdown

Saved to: reports/shap/

Run from project root:
    python src/step5_explain.py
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

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

os.makedirs("reports/shap", exist_ok=True)

SAMPLE_SIZE = 500   # SHAP is O(n*features) â€” use a sample for speed
SEED = 42
np.random.seed(SEED)


def prepare():
    from step2_preprocess import engineer_features

    preprocessor = joblib.load("models/preprocessor.joblib")
    meta = joblib.load("models/meta.joblib")

    test  = pd.read_csv("data/kdd_test.csv")
    y_test  = (test["labels"] != "normal").astype(int).values
    X_test  = engineer_features(test.drop(columns=["labels"]))

    return preprocessor, meta, X_test, y_test, test["labels"].values


def pick_best_model():
    """Pick the best available model â€” prefer xgb_tuned, then rf_tuned, then xgboost, then random_forest."""
    for path in ["models/xgb_tuned.joblib", "models/rf_tuned.joblib",
                 "models/xgboost.joblib", "models/random_forest.joblib"]:
        if os.path.exists(path):
            print(f"[SHAP] Using model: {path}")
            return joblib.load(path), path
    raise FileNotFoundError("No trained model found. Run step3_train_binary.py first.")


def main():
    try:
        import shap
    except ImportError:
        print("[ERROR] shap not installed. Run:  pip install shap")
        return

    preprocessor, meta, X_test, y_test, test_labels = prepare()
    pipe, model_path = pick_best_model()
    feature_names = meta["feature_names"]

    # â”€â”€ Preprocess the test data â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("[SHAP] Transforming test data...")
    X_test_transformed = preprocessor.transform(X_test)

    # â”€â”€ Sample for SHAP speed â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    idx = np.random.choice(len(X_test_transformed), size=min(SAMPLE_SIZE, len(X_test_transformed)),
                           replace=False)
    X_sample = X_test_transformed[idx]
    y_sample = y_test[idx]

    clf = pipe.named_steps["clf"]
    clf_name = type(clf).__name__

    print(f"[SHAP] Computing SHAP values for {clf_name} on {len(X_sample)} samples...")

    # Choose correct SHAP explainer
    if hasattr(clf, "get_booster"):      # XGBoost
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_sample)
        expected_value = explainer.expected_value
    elif hasattr(clf, "estimators_"):    # Random Forest
        explainer = shap.TreeExplainer(clf)
        shap_values = explainer.shap_values(X_sample)
        expected_value = explainer.expected_value
    else:                                # Fallback: KernelExplainer
        predict_fn = lambda x: clf.predict_proba(x)[:, 1]
        background = shap.sample(X_sample, 50, random_state=SEED)
        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(X_sample[:100])
        expected_value = explainer.expected_value

    if isinstance(shap_values, list):
        shap_values = shap_values[1]
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1]
    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]
        if isinstance(expected_value, (list, np.ndarray)):
            expected_value = expected_value[1]

    print(f"[SHAP] SHAP values computed. Shape: {np.array(shap_values).shape}")

    # â”€â”€ 1. Summary plot (beeswarm) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("[SHAP] Plotting summary (beeswarm)...")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample,
                      feature_names=feature_names,
                      max_display=20, show=False, plot_type="dot")
    plt.title("SHAP Summary â€” Global Feature Impact on Attack Detection",
              fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig("reports/shap/shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved reports/shap/shap_summary.png")

    # â”€â”€ 2. Bar plot (mean |SHAP|) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_sample,
                      feature_names=feature_names,
                      max_display=20, show=False, plot_type="bar")
    plt.title("SHAP Feature Importance (Mean |SHAP Value|)",
              fontsize=12, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig("reports/shap/shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved reports/shap/shap_bar.png")

    # â”€â”€ 3. Waterfall plot (single high-confidence attack) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Find the sample with highest predicted attack probability
    proba_sample = pipe.predict_proba(X_test.iloc[idx])[:, 1]
    top_attack_idx = np.argmax(proba_sample)

    print(f"[SHAP] Plotting waterfall for top attack (p={proba_sample[top_attack_idx]:.4f})...")
    shap_exp = shap.Explanation(
        values=shap_values[top_attack_idx],
        base_values=float(expected_value),
        data=X_sample[top_attack_idx],
        feature_names=feature_names,
    )
    plt.figure(figsize=(10, 7))
    shap.waterfall_plot(shap_exp, max_display=15, show=False)
    plt.title(f"SHAP Waterfall â€” Highest-Confidence Attack (p={proba_sample[top_attack_idx]:.4f})",
              fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig("reports/shap/shap_waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved reports/shap/shap_waterfall.png")

    # â”€â”€ 4. Dependence plot â€” src_bytes â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    # Find the feature index for src_bytes (or bytes_ratio)
    dep_feature = None
    for candidate in ["num__src_bytes", "num__bytes_ratio", "num__dst_host_count"]:
        if candidate in feature_names:
            dep_feature = feature_names.index(candidate)
            dep_name    = candidate
            break

    if dep_feature is not None:
        print(f"[SHAP] Plotting dependence for '{dep_name}'...")
        fig, ax = plt.subplots(figsize=(8, 5))
        shap.dependence_plot(dep_feature, shap_values, X_sample,
                             feature_names=feature_names,
                             ax=ax, show=False)
        ax.set_title(f"SHAP Dependence â€” {dep_name}", fontsize=12, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig("reports/shap/shap_dependence.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved reports/shap/shap_dependence.png")

    # â”€â”€ 5. Per-class SHAP contribution summary â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_features_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values("mean_abs_shap", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    colors = plt.cm.plasma(np.linspace(0.2, 0.9, len(top_features_df)))
    ax.barh(top_features_df["feature"][::-1],
            top_features_df["mean_abs_shap"][::-1],
            color=colors[::-1], edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
    ax.set_title("Top 20 Features by Mean |SHAP| (Global Importance)", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("reports/shap/shap_global_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved reports/shap/shap_global_importance.png")

    print(f"\n{'='*60}")
    print(f"  SHAP EXPLAINABILITY COMPLETE")
    print(f"{'='*60}")
    print(f"  Top 10 most impactful features:")
    print(top_features_df.head(10).to_string(index=False))
    print(f"\nâ†’ Next step: python src/step6_multiclass.py")


if __name__ == "__main__":
    main()


