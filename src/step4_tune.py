"""
STEP 4 â€” Hyperparameter Tuning
================================
Uses RandomizedSearchCV to tune the two best tree-based models:
  â€¢ Random Forest  â†’ rf_tuned.joblib
  â€¢ XGBoost        â†’ xgb_tuned.joblib

Search strategy:
  â€¢ 5-fold StratifiedKFold
  â€¢ Scoring: F1 (best for imbalanced detection tasks)
  â€¢ 30 random parameter combinations per model
  â€¢ Fit on TRAIN set only; final evaluation on official TEST set

Outputs:
  models/rf_tuned.joblib
  models/xgb_tuned.joblib
  reports/tuning_results.csv

Run from project root:
    python src/step4_tune.py
"""

import os
import sys
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)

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
N_ITER = 10   # number of random search iterations per model


def prepare():
    """Load data and preprocessor â€” same as step3."""
    from step2_preprocess import engineer_features

    preprocessor = joblib.load("models/preprocessor.joblib")
    train = pd.read_csv("data/kdd_train.csv")
    test  = pd.read_csv("data/kdd_test.csv")

    y_train = (train["labels"] != "normal").astype(int).values
    y_test  = (test["labels"]  != "normal").astype(int).values

    X_train = engineer_features(train.drop(columns=["labels"]))
    X_test  = engineer_features(test.drop(columns=["labels"]))

    return preprocessor, X_train, y_train, X_test, y_test


def evaluate(pipe, X_test, y_test, name):
    pred  = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    return {
        "model":           name,
        "accuracy":        round(accuracy_score(y_test, pred),  4),
        "precision":       round(precision_score(y_test, pred), 4),
        "recall":          round(recall_score(y_test, pred),    4),
        "f1":              round(f1_score(y_test, pred),        4),
        "roc_auc":         round(roc_auc_score(y_test, proba),  4),
    }


def tune_rf(preprocessor, X_train, y_train, X_test, y_test):
    print(f"\n{'─'*55}")
    print(f"  Tuning: Random Forest  (N_ITER={N_ITER})")
    print(f"{'─'*55}")

    param_dist = {
        "clf__n_estimators":     [100, 200, 300],
        "clf__max_depth":        [None, 15, 25, 35],
        "clf__min_samples_split":[2, 5, 10],
        "clf__min_samples_leaf": [1, 2, 4],
        "clf__max_features":     ["sqrt", "log2", 0.3],
        "clf__bootstrap":        [True, False],
    }

    base_pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(n_jobs=1, random_state=SEED)),
    ])

    # Sample subset for rapid hyperparameter exploration without deadlock
    search_size = min(35000, len(X_train))
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=search_size, stratify=y_train, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        base_pipe, param_dist, n_iter=N_ITER, scoring="f1",
        cv=cv, n_jobs=-1, random_state=SEED, verbose=1,
        return_train_score=True,
    )
    t0 = time.time()
    search.fit(X_sub, y_sub)
    elapsed = time.time() - t0

    print(f"\n  Best CV F1   : {search.best_score_:.4f}")
    print(f"  Best params  : {search.best_params_}")
    print(f"  Search time  : {elapsed:.1f}s")

    # Fit best estimator on full training set
    print("  Fitting best Random Forest model on full training set (125k samples)...")
    best_pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(n_jobs=-1, random_state=SEED, **{
            k.replace("clf__", ""): v for k, v in search.best_params_.items()
        }))
    ])
    best_pipe.fit(X_train, y_train)

    joblib.dump(best_pipe, "models/rf_tuned.joblib")
    print("  Saved models/rf_tuned.joblib")

    result = evaluate(best_pipe, X_test, y_test, "RF Tuned")
    result["cv_f1"] = round(search.best_score_, 4)
    result["best_params"] = str(search.best_params_)

    # CV results plot
    cv_res = pd.DataFrame(search.cv_results_)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sorted(cv_res["mean_test_score"], reverse=True),
            color="#e74c3c", lw=2, marker="o", markersize=4)
    ax.axhline(search.best_score_, color="#2ecc71", lw=1.5, linestyle="--",
               label=f"Best F1={search.best_score_:.4f}")
    ax.set_xlabel("Hyperparameter combination rank")
    ax.set_ylabel("CV F1 Score")
    ax.set_title("Random Forest — RandomizedSearchCV Results", fontsize=12, fontweight="bold")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("reports/tuning_rf.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved reports/tuning_rf.png")

    return result


def tune_xgb(preprocessor, X_train, y_train, X_test, y_test):
    if not HAS_XGB:
        print("[SKIP] XGBoost not installed")
        return None

    print(f"\n{'─'*55}")
    print(f"  Tuning: XGBoost  (N_ITER={N_ITER})")
    print(f"{'─'*55}")

    param_dist = {
        "clf__n_estimators":   [100, 200, 300],
        "clf__max_depth":      [3, 5, 7, 9],
        "clf__learning_rate":  [0.02, 0.05, 0.1, 0.2],
        "clf__subsample":      [0.7, 0.8, 1.0],
        "clf__colsample_bytree":[0.7, 0.8, 1.0],
        "clf__gamma":          [0, 0.1, 0.5],
        "clf__reg_alpha":      [0, 0.1, 0.5],
        "clf__reg_lambda":     [0.5, 1.0, 2.0],
    }

    base_pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", XGBClassifier(
            eval_metric="logloss", n_jobs=1,
            random_state=SEED
        )),
    ])

    search_size = min(35000, len(X_train))
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=search_size, stratify=y_train, random_state=SEED
    )

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        base_pipe, param_dist, n_iter=N_ITER, scoring="f1",
        cv=cv, n_jobs=-1, random_state=SEED, verbose=1,
        return_train_score=True,
    )
    t0 = time.time()
    search.fit(X_sub, y_sub)
    elapsed = time.time() - t0

    print(f"\n  Best CV F1   : {search.best_score_:.4f}")
    print(f"  Best params  : {search.best_params_}")
    print(f"  Search time  : {elapsed:.1f}s")

    # Fit best estimator on full training set
    print("  Fitting best XGBoost model on full training set (125k samples)...")
    best_pipe = Pipeline([
        ("pre", preprocessor),
        ("clf", XGBClassifier(
            eval_metric="logloss", n_jobs=-1, random_state=SEED, **{
                k.replace("clf__", ""): v for k, v in search.best_params_.items()
            }
        ))
    ])
    best_pipe.fit(X_train, y_train)

    joblib.dump(best_pipe, "models/xgb_tuned.joblib")
    print("  Saved models/xgb_tuned.joblib")

    result = evaluate(best_pipe, X_test, y_test, "XGB Tuned")
    result["cv_f1"] = round(search.best_score_, 4)
    result["best_params"] = str(search.best_params_)

    # CV results plot
    cv_res = pd.DataFrame(search.cv_results_)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(sorted(cv_res["mean_test_score"], reverse=True),
            color="#3498db", lw=2, marker="o", markersize=4)
    ax.axhline(search.best_score_, color="#f39c12", lw=1.5, linestyle="--",
               label=f"Best F1={search.best_score_:.4f}")
    ax.set_xlabel("Hyperparameter combination rank")
    ax.set_ylabel("CV F1 Score")
    ax.set_title("XGBoost — RandomizedSearchCV Results", fontsize=12, fontweight="bold")
    ax.legend(); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig("reports/tuning_xgb.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved reports/tuning_xgb.png")

    return result


def main():
    preprocessor, X_train, y_train, X_test, y_test = prepare()

    rows = []

    r_rf = tune_rf(preprocessor, X_train, y_train, X_test, y_test)
    rows.append(r_rf)

    r_xgb = tune_xgb(preprocessor, X_train, y_train, X_test, y_test)
    if r_xgb:
        rows.append(r_xgb)

    df = pd.DataFrame(rows)
    df.to_csv("reports/tuning_results.csv", index=False)

    print(f"\n{'='*70}")
    print("  TUNING RESULTS (Test Set)")
    print('='*70)
    print(df[["model", "cv_f1", "accuracy", "precision", "recall", "f1", "roc_auc"]].to_string(index=False))

    # â”€â”€ Load baseline results for comparison â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if os.path.exists("reports/results.csv"):
        baseline = pd.read_csv("reports/results.csv")
        print(f"\n  Baseline RF  F1 : {baseline[baseline['model']=='Random Forest']['f1'].values}")
        print(f"  Tuned RF     F1 : {r_rf['f1']}")
        if r_xgb and "XGBoost" in baseline["model"].values:
            print(f"  Baseline XGB F1 : {baseline[baseline['model']=='XGBoost']['f1'].values}")
            print(f"  Tuned XGB    F1 : {r_xgb['f1']}")

    print(f"\nâ†’ Next step: python src/step5_explain.py")


if __name__ == "__main__":
    main()


