"""Standalone Google Colab training script for PaySim Digital Fraud Detection.

How to use in Google Colab
--------------------------
1. Install dependencies in a Colab cell (if not already installed):
       !pip install -q imbalanced-learn xgboost lightgbm shap lime joblib seaborn

2. Upload ``transactions.csv`` to ``/content/transactions.csv`` (or set the
   ``DATA_PATH`` environment variable to your Google Drive path, e.g.
   ``/content/drive/MyDrive/transactions.csv``).

3. Paste this script into a Colab cell (or upload it and run
   ``!python colab_train.py``).

4. Download the generated ``/content/fraud_models.zip`` and extract its files
   into ``fraud_detection_xai/models/`` on your local Windows machine.
"""

from __future__ import annotations

import os
import time
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Configuration (override via environment variables if desired)
# ---------------------------------------------------------------------------
DATA_PATH = os.environ.get("DATA_PATH", "/content/transactions.csv")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/content/models"))
ZIP_PATH = Path(os.environ.get("ZIP_PATH", "/content/fraud_models.zip"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "300000"))
TEST_SIZE = 0.20
BACKGROUND_SAMPLE_SIZE = 500
RANDOM_STATE = 42

NUMERIC_COLS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]
CAT_COL = "type"
TARGET_COL = "isFraud"
REQUIRED_COLS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
]


def load_and_clean_data(data_path: str, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    """Load PaySim CSV, clean target/features, and apply optional stratified cap."""
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Upload transactions.csv to Colab "
            "or set DATA_PATH to its location."
        )

    print(f"[1/6] Loading dataset from {path} ...")
    df = pd.read_csv(path)
    df.columns = [str(col).strip() for col in df.columns]

    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required PaySim columns: {missing}")

    # Keep only the modeling columns (drops nameOrig, nameDest, isFlaggedFraud if present).
    df = df[REQUIRED_COLS].copy()
    initial_rows = len(df)

    # Deduplicate and sanitize infinities.
    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan)

    # Coerce target to numeric, drop missing target rows, and cast to int.
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    df = df[df[TARGET_COL].isin([0, 1])].copy()

    print(
        f"      Cleaned rows: {len(df):,} (removed {initial_rows - len(df):,} "
        f"duplicates/invalid rows) | Fraud rate: {df[TARGET_COL].mean():.4%}"
    )

    # Stratified sample cap to keep Colab fast and comfortably within RAM.
    if max_rows > 0 and len(df) > max_rows:
        print(f"      Applying stratified sample cap of {max_rows:,} rows ...")
        df, _ = train_test_split(
            df,
            train_size=max_rows,
            stratify=df[TARGET_COL],
            random_state=RANDOM_STATE,
        )
        df = df.reset_index(drop=True)
        print(
            f"      Sampled rows: {len(df):,} | Fraud count: {int(df[TARGET_COL].sum()):,} "
            f"({df[TARGET_COL].mean():.4%})"
        )

    # Fill missing feature values safely.
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median_val = df[col].median()
        fill_val = 0.0 if pd.isna(median_val) else float(median_val)
        df[col] = df[col].fillna(fill_val)

    mode_series = df[CAT_COL].dropna().astype(str).str.strip().str.upper()
    cat_fill = mode_series.mode().iloc[0] if not mode_series.empty else "UNKNOWN"
    df[CAT_COL] = (
        df[CAT_COL]
        .fillna(cat_fill)
        .astype(str)
        .str.strip()
        .str.upper()
    )

    return df


def preprocess_and_split(df: pd.DataFrame):
    """One-hot encode, stratified train/test split, scale, and SMOTE train only."""
    print("[2/6] Encoding features, splitting (80/20 stratified), scaling, and SMOTE ...")
    X = df.drop(columns=[TARGET_COL]).copy()
    y = df[TARGET_COL].astype(int).copy()

    # One-hot encode transaction type with drop_first=True.
    X = pd.get_dummies(X, columns=[CAT_COL], drop_first=True, dtype=float)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    feature_names = [str(col) for col in X.columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Fit StandardScaler strictly on X_train.
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=feature_names,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=feature_names,
        index=X_test.index,
    )

    # Apply SMOTE strictly on scaled training data (never on test data).
    minority_count = int((y_train == 1).sum())
    if minority_count < 2:
        raise ValueError(
            f"Need at least 2 fraud rows in training split for SMOTE, found {minority_count}."
        )
    k_neighbors = min(5, minority_count - 1)
    smote = SMOTE(k_neighbors=k_neighbors, random_state=RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
    X_train_res = pd.DataFrame(X_train_res, columns=feature_names)

    print(
        f"      Train (before SMOTE): {len(X_train_scaled):,} "
        f"(fraud={minority_count:,})"
    )
    print(
        f"      Train (after  SMOTE): {len(X_train_res):,} "
        f"(fraud={int((y_train_res == 1).sum()):,})"
    )
    print(
        f"      Test  (untouched)   : {len(X_test_scaled):,} "
        f"(fraud={int((y_test == 1).sum()):,})"
    )
    print(f"      Features ({len(feature_names)}): {feature_names}")

    return (
        X_train_scaled,
        X_train_res,
        y_train,
        y_train_res,
        X_test_scaled,
        y_test,
        scaler,
        feature_names,
    )


def build_models() -> dict[str, object]:
    """Instantiate candidate classifiers for fraud detection comparison."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBClassifier": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "LGBMClassifier": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
    }


def train_and_evaluate(
    X_train_res: pd.DataFrame,
    y_train_res: pd.Series,
    X_test_scaled: pd.DataFrame,
    y_test: pd.Series,
):
    """Train all candidate models and evaluate on the untouched test split."""
    print("[3/6] Training and comparing models ...")
    models = build_models()
    results = []
    fitted_models = {}
    test_probabilities = {}

    for name, model in models.items():
        start = time.time()
        print(f"      -> Training {name} ...")
        model.fit(X_train_res, y_train_res)
        elapsed = time.time() - start

        probs = model.predict_proba(X_test_scaled)[:, 1]
        preds = (probs >= 0.5).astype(int)

        metrics = {
            "Model": name,
            "Accuracy": round(float(accuracy_score(y_test, preds)), 6),
            "Precision": round(float(precision_score(y_test, preds, zero_division=0)), 6),
            "Recall": round(float(recall_score(y_test, preds, zero_division=0)), 6),
            "F1": round(float(f1_score(y_test, preds, zero_division=0)), 6),
            "ROC_AUC": round(float(roc_auc_score(y_test, probs)), 6),
            "PR_AUC": round(float(average_precision_score(y_test, probs)), 6),
            "Train_Time_Sec": round(float(elapsed), 2),
        }
        results.append(metrics)
        fitted_models[name] = model
        test_probabilities[name] = probs

        print(
            f"         PR_AUC={metrics['PR_AUC']:.4f} | ROC_AUC={metrics['ROC_AUC']:.4f} | "
            f"Precision={metrics['Precision']:.4f} | Recall={metrics['Recall']:.4f} | "
            f"F1={metrics['F1']:.4f} | Acc={metrics['Accuracy']:.4f} ({elapsed:.1f}s)"
        )

    metrics_df = pd.DataFrame(results).sort_values(by="PR_AUC", ascending=False).reset_index(drop=True)
    best_name = str(metrics_df.loc[0, "Model"])
    best_model = fitted_models[best_name]
    best_probs = test_probabilities[best_name]

    print(f"\n[4/6] Best model by PR_AUC: {best_name} (PR_AUC={metrics_df.loc[0, 'PR_AUC']:.4f})")
    print(
        classification_report(
            y_test,
            (best_probs >= 0.5).astype(int),
            target_names=["Legitimate", "Fraud"],
            digits=4,
            zero_division=0,
        )
    )

    return metrics_df, best_name, best_model, test_probabilities


def save_plots(
    output_dir: Path,
    y_test: pd.Series,
    best_name: str,
    test_probabilities: dict[str, np.ndarray],
) -> None:
    """Save confusion matrix heatmap and multi-model Precision-Recall curve."""
    print("[5/6] Saving evaluation plots ...")
    sns.set_theme(style="whitegrid")

    # 1. Confusion Matrix for Best Model (threshold = 0.5).
    best_preds = (test_probabilities[best_name] >= 0.5).astype(int)
    cm = confusion_matrix(y_test, best_preds, labels=[0, 1])
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    annot = np.array(
        [
            [f"{cm[i, j]:,}\n({cm_pct[i, j]:.1%})" for j in range(2)]
            for i in range(2)
        ]
    )

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred: Legitimate", "Pred: Fraud"],
        yticklabels=["True: Legitimate", "True: Fraud"],
        linewidths=1.0,
        linecolor="#e2e8f0",
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_name} (Threshold = 0.50)", fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Actual Class", fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=10)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. Multi-model Precision-Recall Curve.
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for name, probs in test_probabilities.items():
        precision, recall, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        is_best = name == best_name
        ax.plot(
            recall,
            precision,
            label=f"{name} (PR-AUC = {ap:.4f})" + (" [BEST]" if is_best else ""),
            linewidth=2.6 if is_best else 1.5,
            alpha=1.0 if is_best else 0.78,
        )

    baseline = float(y_test.mean())
    ax.axhline(
        baseline,
        color="#64748b",
        linestyle="--",
        linewidth=1.1,
        label=f"No-Skill Baseline ({baseline:.4f})",
    )
    ax.set_title("Precision–Recall Curve Comparison", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Recall (Fraud Detection Rate)", fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="lower left", fontsize=9, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    fig.savefig(output_dir / "pr_curve.png", dpi=150)
    plt.close(fig)


def save_background_sample(
    output_dir: Path,
    X_train_scaled: pd.DataFrame,
    y_train: pd.Series,
    sample_size: int = BACKGROUND_SAMPLE_SIZE,
) -> None:
    """Save up to ``sample_size`` scaled real-distribution rows for SHAP/LIME."""
    if len(X_train_scaled) <= sample_size:
        bg_df = X_train_scaled.copy()
    else:
        bg_df, _ = train_test_split(
            X_train_scaled,
            train_size=sample_size,
            stratify=y_train,
            random_state=RANDOM_STATE,
        )
    bg_df.reset_index(drop=True).to_csv(output_dir / "background_sample.csv", index=False)


def zip_artifacts(output_dir: Path, zip_path: Path) -> None:
    """Bundle all artifacts into a single zip file for easy download from Colab."""
    artifact_files = [
        "best_model.pkl",
        "scaler.pkl",
        "feature_names.pkl",
        "metrics.csv",
        "background_sample.csv",
        "confusion_matrix.png",
        "pr_curve.png",
    ]
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in artifact_files:
            fpath = output_dir / fname
            if fpath.is_file():
                zf.write(fpath, arcname=fname)
    print(f"      Bundled artifacts into: {zip_path}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_data(DATA_PATH, max_rows=MAX_ROWS)
    (
        X_train_scaled,
        X_train_res,
        y_train,
        y_train_res,
        X_test_scaled,
        y_test,
        scaler,
        feature_names,
    ) = preprocess_and_split(df)

    metrics_df, best_name, best_model, test_probabilities = train_and_evaluate(
        X_train_res=X_train_res,
        y_train_res=y_train_res,
        X_test_scaled=X_test_scaled,
        y_test=y_test,
    )

    save_plots(
        output_dir=OUTPUT_DIR,
        y_test=y_test,
        best_name=best_name,
        test_probabilities=test_probabilities,
    )

    print(f"[6/6] Saving artifacts to {OUTPUT_DIR} ...")
    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    joblib.dump(best_model, OUTPUT_DIR / "best_model.pkl")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
    joblib.dump(feature_names, OUTPUT_DIR / "feature_names.pkl")
    save_background_sample(OUTPUT_DIR, X_train_scaled, y_train, sample_size=BACKGROUND_SAMPLE_SIZE)
    zip_artifacts(OUTPUT_DIR, ZIP_PATH)

    print("\nDone! Summary of metrics:")
    print(metrics_df.to_string(index=False))

    # Optional convenience download when running inside Google Colab.
    try:
        from google.colab import files  # type: ignore

        print("\nDetected Google Colab environment — download ready:")
        print(f"  Run `files.download('{ZIP_PATH}')` if the browser prompt does not start.")
        files.download(str(ZIP_PATH))
    except Exception:
        pass


if __name__ == "__main__":
    main()
