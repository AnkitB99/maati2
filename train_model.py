"""
train_model.py
--------------
Data module + Model module + Testing module of the project.

Pipeline (matches the Methodology slide):
  1. Load labelled dataset            (data/soil_data.csv, generated if missing)
  2. Inspect / clean                  (drop duplicates, bad labels, out-of-range rows; median-impute NaN)
  3. Select features pH, moisture, N, P, K
  4. Stratified train / test split    (80 / 20)
  5. Train baseline (Logistic Regression) and Random Forest
  6. Evaluate: accuracy, precision, recall, F1, confusion matrix (+ 5-fold CV)
  7. Save best model + metrics + plots into model/

Run:  python train_model.py            (or)   python train_model.py --data my.csv
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import soil_core as sc

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "data" / "soil_data.csv"
MODEL_DIR = BASE / "model"
MODEL_PATH = MODEL_DIR / "soil_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
CM_PATH = MODEL_DIR / "confusion_matrix.png"
FI_PATH = MODEL_DIR / "feature_importance.png"


def load_and_clean(path: Path):
    if not path.exists():
        from generate_dataset import generate
        path.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(path, index=False)
        print(f"[data] {path} not found - generated synthetic dataset.")

    df = pd.read_csv(path)
    missing_cols = [c for c in sc.FEATURES + ["label"] if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"Dataset is missing required columns: {missing_cols}")

    report = {"rows_raw": int(len(df))}
    df = df[sc.FEATURES + ["label"]].copy()
    df["label"] = df["label"].astype(str).str.strip().str.title()
    df = df[df["label"].isin(sc.CLASSES)]
    report["rows_after_label_filter"] = int(len(df))

    for f in sc.FEATURES:
        df[f] = pd.to_numeric(df[f], errors="coerce")
    report["missing_values_before"] = {f: int(df[f].isna().sum()) for f in sc.FEATURES}

    df = df.drop_duplicates()
    for f in sc.FEATURES:                       # out-of-range -> treat as missing
        _, _, lo, hi, _ = sc.FEATURE_INFO[f]
        df.loc[(df[f] < lo) | (df[f] > hi), f] = np.nan
    df = df[df[sc.FEATURES].isna().sum(axis=1) <= 2].reset_index(drop=True)  # drop rows with >2 gaps
    report["rows_final"] = int(len(df))
    return df, report


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }, pred


def plot_confusion(cm, path):
    fig, ax = plt.subplots(figsize=(4.6, 4))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(sc.CLASSES)), sc.CLASSES)
    ax.set_yticks(range(len(sc.CLASSES)), sc.CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix (test set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(names, imps, path):
    order = np.argsort(imps)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.barh([names[i] for i in order], [imps[i] for i in order], color="#3b7d3a")
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest feature importance")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(data_path: Path = DATA_PATH, seed: int = 42) -> dict:
    df, clean_report = load_and_clean(Path(data_path))
    X, y = df[sc.FEATURES], df["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)

    baseline = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    forest = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                       random_state=seed, n_jobs=-1)),
    ])

    results = []
    for name, model in (("Baseline: Logistic Regression", baseline),
                        ("Random Forest", forest)):
        model.fit(X_train, y_train)
        m, _ = evaluate(name, model, X_test, y_test)
        m["cv_f1_macro_5fold"] = float(cross_val_score(
            model, X_train, y_train, cv=5, scoring="f1_macro").mean())
        results.append(m)

    best_name = max(results, key=lambda r: r["f1_macro"])["model"]
    best = forest if best_name == "Random Forest" else baseline
    pred = best.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=sc.CLASSES)
    per_class = classification_report(y_test, pred, labels=sc.CLASSES,
                                      output_dict=True, zero_division=0)

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": best, "classes": list(best.classes_), "features": sc.FEATURES,
                 "name": best_name}, MODEL_PATH)
    plot_confusion(cm, CM_PATH)
    clf = forest.named_steps["clf"]
    plot_importance(sc.FEATURES, clf.feature_importances_, FI_PATH)

    metrics = {
        "dataset": str(Path(data_path).name),
        "cleaning": clean_report,
        "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
        "class_distribution": y.value_counts().to_dict(),
        "comparison": results,
        "selected_model": best_name,
        "confusion_matrix": {"labels": sc.CLASSES, "matrix": cm.tolist()},
        "per_class": {c: {k: float(v) for k, v in per_class[c].items()} for c in sc.CLASSES},
        "feature_importance": dict(zip(sc.FEATURES, map(float, clf.feature_importances_))),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    m = train(Path(a.data), a.seed)
    print("\nDataset cleaning:", json.dumps(m["cleaning"]))
    print(f"Train/Test rows: {m['train_rows']}/{m['test_rows']}\n")
    for r in m["comparison"]:
        print(f"{r['model']:<32} acc={r['accuracy']:.3f}  P={r['precision_macro']:.3f}  "
              f"R={r['recall_macro']:.3f}  F1={r['f1_macro']:.3f}  CV-F1={r['cv_f1_macro_5fold']:.3f}")
    print(f"\nSelected model: {m['selected_model']}")
    print("Confusion matrix (rows=actual, cols=predicted; order Poor/Moderate/Good):")
    for row in m["confusion_matrix"]["matrix"]:
        print("  ", row)
    print(f"\nSaved model + plots to {MODEL_DIR}")
