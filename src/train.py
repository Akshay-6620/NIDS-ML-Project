"""NSL-KDD intrusion detection: trains Random Forest and XGBoost (binary: normal vs attack).

Run from the project root:  python src/train.py
Outputs: models/*.joblib, reports/*.png, reports/results.csv
"""
import time
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # xgboost optional so the script still runs without it
    XGBClassifier = None

CAT = ["protocol_type", "service", "flag"]
SEED = 42


def load():
    train = pd.read_csv("data/kdd_train.csv")
    test = pd.read_csv("data/kdd_test.csv")
    ytr = (train["labels"] != "normal").astype(int)   # 0 = normal, 1 = attack
    yte = (test["labels"] != "normal").astype(int)
    return (train.drop(columns="labels"), ytr,
            test.drop(columns="labels"), yte, test["labels"], set(train["labels"]))


def build(clf, num_cols):
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), num_cols),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def main():
    Xtr, ytr, Xte, yte, test_labels, train_labels = load()
    num_cols = [c for c in Xtr.columns if c not in CAT]

    models = {"Random Forest": RandomForestClassifier(
        n_estimators=200, n_jobs=-1, random_state=SEED)}
    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1,
            eval_metric="logloss", n_jobs=-1, random_state=SEED)

    rows = []
    for name, clf in models.items():
        pipe = build(clf, num_cols)
        t = time.time()
        # CV on the TRAIN file only; the official test file stays untouched
        cv = cross_val_score(pipe, Xtr, ytr,
                             cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                             scoring="f1")
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        proba = pipe.predict_proba(Xte)[:, 1]
        tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()

        # Recall on attack types that never appear in the training file
        unseen = (~test_labels.isin(train_labels)).values
        unseen_recall = float((pred[unseen] == 1).mean())

        rows.append({
            "model": name,
            "cv_f1_train": round(cv.mean(), 4),
            "test_accuracy": round(accuracy_score(yte, pred), 4),
            "precision": round(precision_score(yte, pred), 4),
            "recall": round(recall_score(yte, pred), 4),
            "f1": round(f1_score(yte, pred), 4),
            "roc_auc": round(roc_auc_score(yte, proba), 4),
            "false_positive_rate": round(fp / (fp + tn), 4),
            "false_negative_rate": round(fn / (fn + tp), 4),
            "recall_on_unseen_attacks": round(unseen_recall, 4),
            "seconds": round(time.time() - t, 1),
        })
        print(f"\n=== {name} ===")
        print(classification_report(yte, pred, target_names=["normal", "attack"]))

        slug = name.lower().replace(" ", "_")
        joblib.dump(pipe, f"models/{slug}.joblib")

        plt.figure(figsize=(4, 3.5))
        sns.heatmap(confusion_matrix(yte, pred), annot=True, fmt="d", cmap="Blues",
                    xticklabels=["normal", "attack"], yticklabels=["normal", "attack"])
        plt.title(f"{name} - confusion matrix (test)")
        plt.ylabel("actual"); plt.xlabel("predicted"); plt.tight_layout()
        plt.savefig(f"reports/cm_{slug}.png", dpi=150); plt.close()

        names = pipe.named_steps["pre"].get_feature_names_out()
        imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
        imp.nlargest(15).sort_values().plot.barh(figsize=(6, 5))
        plt.title(f"{name} - top 15 features"); plt.tight_layout()
        plt.savefig(f"reports/features_{slug}.png", dpi=150); plt.close()

    res = pd.DataFrame(rows)
    res.to_csv("reports/results.csv", index=False)
    print("\n", res.to_string(index=False))

    res.set_index("model")[["test_accuracy", "precision", "recall", "f1"]].plot.bar(
        figsize=(6, 4), ylim=(0.8, 1))
    plt.title("Model comparison (official NSL-KDD test file)")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig("reports/model_comparison.png", dpi=150); plt.close()


if __name__ == "__main__":
    main()
