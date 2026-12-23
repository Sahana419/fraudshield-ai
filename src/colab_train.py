"""Improved Google Colab training script for PaySim Digital Fraud Detection.

Addresses high false-positive rates and low precision:
1. Default ``IMBALANCE_MODE=class_weight`` (instead of distorting class priors with 50/50 SMOTE).
   Compare modes via env var: ``class_weight`` | ``smote`` | ``none``.
2. Proper 3-way stratified split:
   - Train (60%) -> fits models
   - Validation (20%) -> optimizes decision threshold (F1 & recall-weighted F2)
   - Independent Test (20%) -> completely untouched final evaluation (+ exported as CSV)
3. Compares LightGBM, XGBoost, Random Forest, and Logistic Regression on
   PR-AUC, ROC-AUC, Recall, Precision, F1, FPR, FNR (at 0.50 AND at optimal threshold).
4. Saves ``confusion_matrix.png``, ``confusion_matrix_opt.png``, ``pr_curve.png``,
   ``roc_curve.png``, ``threshold_curve.png``, and ``independent_test.csv``.

How to use in Google Colab
--------------------------
1. !pip install -q imbalanced-learn xgboost lightgbm joblib seaborn
2. Upload ``transactions.csv`` to ``/content/transactions.csv`` (or set ``DATA_PATH``).
3. !python colab_train.py
4. Download ``/content/fraud_models.zip`` and extract into ``models/``.
   Upload ``independent_test.csv`` into the website's Metrics -> Independent Test Evaluator!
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
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Configuration (override via environment variables)
# ---------------------------------------------------------------------------
DATA_PATH = os.environ.get("DATA_PATH", "/content/transactions.csv")
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/content/models"))
ZIP_PATH = Path(os.environ.get("ZIP_PATH", "/content/fraud_models.zip"))
MAX_ROWS = int(os.environ.get("MAX_ROWS", "300000"))
IMBALANCE_MODE = os.environ.get("IMBALANCE_MODE", "class_weight").strip().lower()  # class_weight | smote | none
USE_ENGINEERED_FEATURES = os.environ.get("USE_ENGINEERED_FEATURES", "0") == "1"
VAL_SIZE = 0.20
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


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Optional domain features capturing balance-drain anomalies (opt-in)."""
    out = df.copy()
    out["errorBalanceOrig"] = out["oldbalanceOrg"] - out["amount"] - out["newbalanceOrig"]
    out["errorBalanceDest"] = out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"]
    out["isDrain"] = ((out["oldbalanceOrg"] > 0) & (out["newbalanceOrig"] == 0)).astype(float)
    out["isDestZero"] = ((out["oldbalanceDest"] == 0) & (out["newbalanceDest"] == 0)).astype(float)
    return out


def compute_full_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    acc = accuracy_score(y_true, preds)
    f2 = (5 * prec * rec / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "Accuracy": float(acc),
        "Precision": float(prec),
        "Recall": float(rec),
        "F1": float(f1),
        "F2": float(f2),
        "FPR": float(fpr),
        "FNR": float(fnr),
    }


def optimize_threshold(y_val: np.ndarray, val_probs: np.ndarray, beta: float = 1.0) -> dict[str, float]:
    """Select the threshold on validation data maximizing F-beta (F1 reduces FP; F2 boosts recall)."""
    best_score = -1.0
    best_metrics = compute_full_metrics(y_val, val_probs, 0.50)
    b2 = beta * beta
    for thr in np.arange(0.05, 0.99, 0.01):
        m = compute_full_metrics(y_val, val_probs, float(thr))
        denom = b2 * m["Precision"] + m["Recall"]
        score = ((1 + b2) * m["Precision"] * m["Recall"] / denom) if denom > 0 else 0.0
        if score > best_score or (score == best_score and m["FPR"] < best_metrics["FPR"]):
            best_score = score
            best_metrics = m
    return best_metrics


def load_and_clean_data(data_path: str, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Upload transactions.csv or set DATA_PATH."
        )
    print(f"[1/6] Loading dataset from {path} ...")
    df = pd.read_csv(path)
    df.columns = [str(col).strip() for col in df.columns]

    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required PaySim columns: {missing}")

    df = df[REQUIRED_COLS].copy()
    initial_rows = len(df)
    df = df.drop_duplicates().replace([np.inf, -np.inf], np.nan)
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    df = df[df[TARGET_COL].isin([0, 1])].copy()

    print(
        f"      Cleaned rows: {len(df):,} (removed {initial_rows - len(df):,}) | "
        f"Fraud rate: {df[TARGET_COL].mean():.4%}"
    )

    if max_rows > 0 and len(df) > max_rows:
        df, _ = train_test_split(
            df, train_size=max_rows, stratify=df[TARGET_COL], random_state=RANDOM_STATE
        )
        df = df.reset_index(drop=True)
        print(f"      Stratified cap: {len(df):,} rows | Fraud={int(df[TARGET_COL].sum()):,}")

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        med = df[col].median()
        df[col] = df[col].fillna(0.0 if pd.isna(med) else float(med))

    mode_s = df[CAT_COL].dropna().astype(str).str.strip().str.upper()
    cat_fill = mode_s.mode().iloc[0] if not mode_s.empty else "TRANSFER"
    df[CAT_COL] = df[CAT_COL].fillna(cat_fill).astype(str).str.strip().str.upper()
    return df


def preprocess_and_split(df: pd.DataFrame):
    """3-way stratified split (Train / Validation / Independent Test)."""
    print(f"[2/6] 3-way split (60% train / 20% val / 20% independent test) | mode={IMBALANCE_MODE} ...")

    raw_train_val, raw_test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET_COL], random_state=RANDOM_STATE
    )
    val_rel = VAL_SIZE / (1.0 - TEST_SIZE)
    raw_train, raw_val = train_test_split(
        raw_train_val, test_size=val_rel, stratify=raw_train_val[TARGET_COL], random_state=RANDOM_STATE
    )

    def _encode(part: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        p = add_domain_features(part) if USE_ENGINEERED_FEATURES else part.copy()
        y = p[TARGET_COL].astype(int).reset_index(drop=True)
        X = pd.get_dummies(p.drop(columns=[TARGET_COL]), columns=[CAT_COL], drop_first=True, dtype=float)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index(drop=True)
        return X, y

    X_train, y_train = _encode(raw_train)
    feature_names = [str(c) for c in X_train.columns]
    X_val, y_val = _encode(raw_val)
    X_val = X_val.reindex(columns=feature_names, fill_value=0.0)
    X_test, y_test = _encode(raw_test)
    X_test = X_test.reindex(columns=feature_names, fill_value=0.0)

    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_names)
    X_val_s = pd.DataFrame(scaler.transform(X_val), columns=feature_names)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=feature_names)

    X_fit, y_fit = X_train_s, y_train
    if IMBALANCE_MODE == "smote":
        from imblearn.over_sampling import SMOTE

        minority = int((y_train == 1).sum())
        smote = SMOTE(k_neighbors=min(5, max(1, minority - 1)), random_state=RANDOM_STATE)
        X_arr, y_fit = smote.fit_resample(X_train_s, y_train)
        X_fit = pd.DataFrame(X_arr, columns=feature_names)
        print(f"      SMOTE resampled train: {len(X_fit):,} rows")

    print(
        f"      Train={len(X_train_s):,} (fraud={int(y_train.sum()):,}) | "
        f"Val={len(X_val_s):,} (fraud={int(y_val.sum()):,}) | "
        f"Independent Test={len(X_test_s):,} (fraud={int(y_test.sum()):,})"
    )
    return (
        X_train_s,
        X_fit,
        y_train,
        y_fit,
        X_val_s,
        y_val,
        X_test_s,
        y_test,
        raw_test.reset_index(drop=True),
        scaler,
        feature_names,
    )


def build_models(pos_weight: float) -> dict[str, object]:
    """Instantiate LightGBM, XGBoost, Random Forest, and Logistic Regression."""
    use_cw = IMBALANCE_MODE == "class_weight"
    # Mild square-root dampening prevents extreme probability inflation / false positives.
    damp_weight = max(1.0, float(np.sqrt(pos_weight))) if use_cw else 1.0
    print(f"      Class imbalance weight (dampened sqrt): {damp_weight:.2f} (raw ratio={pos_weight:.1f}:1)")

    return {
        "LGBMClassifier": LGBMClassifier(
            n_estimators=350,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=damp_weight,
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=-1,
        ),
        "XGBClassifier": XGBClassifier(
            n_estimators=350,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.1,
            reg_lambda=1.0,
            scale_pos_weight=damp_weight,
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=250,
            max_depth=18,
            min_samples_leaf=2,
            class_weight="balanced_subsample" if use_cw else None,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced" if use_cw else None,
            random_state=RANDOM_STATE,
        ),
    }


def train_and_evaluate(
    X_fit: pd.DataFrame,
    y_fit: pd.Series,
    X_val_s: pd.DataFrame,
    y_val: pd.Series,
    X_test_s: pd.DataFrame,
    y_test: pd.Series,
):
    print("[3/6] Training & comparing models (threshold tuned on VAL, evaluated on INDEPENDENT TEST) ...")
    neg = int((y_fit == 0).sum())
    pos = max(1, int((y_fit == 1).sum()))
    models = build_models(neg / pos)

    results = []
    fitted = {}
    val_probs_map = {}
    test_probs_map = {}
    opt_thresholds = {}

    y_val_arr = y_val.to_numpy(dtype=int)
    y_test_arr = y_test.to_numpy(dtype=int)

    for name, model in models.items():
        t0 = time.time()
        print(f"      -> Training {name} ...")
        model.fit(X_fit, y_fit)
        elapsed = time.time() - t0

        v_probs = model.predict_proba(X_val_s)[:, 1]
        t_probs = model.predict_proba(X_test_s)[:, 1]

        def_m = compute_full_metrics(y_test_arr, t_probs, 0.50)
        opt_val = optimize_threshold(y_val_arr, v_probs, beta=1.0)
        opt_thr = opt_val["threshold"]
        opt_m = compute_full_metrics(y_test_arr, t_probs, opt_thr)

        pr_auc = float(average_precision_score(y_test_arr, t_probs))
        roc_auc = float(roc_auc_score(y_test_arr, t_probs))

        row = {
            "Model": name,
            "Accuracy": round(def_m["Accuracy"], 6),
            "Precision": round(def_m["Precision"], 6),
            "Recall": round(def_m["Recall"], 6),
            "F1": round(def_m["F1"], 6),
            "FPR": round(def_m["FPR"], 6),
            "FNR": round(def_m["FNR"], 6),
            "ROC_AUC": round(roc_auc, 6),
            "PR_AUC": round(pr_auc, 6),
            "Opt_Threshold": round(opt_thr, 2),
            "Opt_Precision": round(opt_m["Precision"], 6),
            "Opt_Recall": round(opt_m["Recall"], 6),
            "Opt_F1": round(opt_m["F1"], 6),
            "Opt_FPR": round(opt_m["FPR"], 6),
            "Opt_FNR": round(opt_m["FNR"], 6),
            "Train_Time_Sec": round(elapsed, 2),
        }
        results.append(row)
        fitted[name] = model
        val_probs_map[name] = v_probs
        test_probs_map[name] = t_probs
        opt_thresholds[name] = opt_thr

        print(
            f"         PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} | "
            f"@0.50: P={def_m['Precision']:.3f} R={def_m['Recall']:.3f} F1={def_m['F1']:.3f} FP={def_m['fp']} | "
            f"@{opt_thr:.2f}: P={opt_m['Precision']:.3f} R={opt_m['Recall']:.3f} F1={opt_m['F1']:.3f} FP={opt_m['fp']}"
        )

    metrics_df = pd.DataFrame(results).sort_values(by="PR_AUC", ascending=False).reset_index(drop=True)
    best_name = str(metrics_df.loc[0, "Model"])
    best_thr = opt_thresholds[best_name]
    print(f"\n[4/6] Best model by PR-AUC: {best_name} | Optimal F1 threshold={best_thr:.2f}")
    print(
        classification_report(
            y_test_arr,
            (test_probs_map[best_name] >= best_thr).astype(int),
            target_names=["Legitimate", "Fraud"],
            digits=4,
            zero_division=0,
        )
    )
    return metrics_df, best_name, fitted[best_name], best_thr, test_probs_map


def _plot_cm(y_true: np.ndarray, probs: np.ndarray, threshold: float, title: str, path: Path) -> None:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    annot = np.array([[f"{cm[i, j]:,}\n({cm_pct[i, j]:.1%})" for j in range(2)] for i in range(2)])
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
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("Actual Class")
    ax.set_xlabel("Predicted Class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_plots(
    output_dir: Path,
    y_test: pd.Series,
    best_name: str,
    best_thr: float,
    test_probs_map: dict[str, np.ndarray],
) -> None:
    print("[5/6] Saving evaluation plots (CM, Optimized CM, PR curve, ROC curve, Threshold curve) ...")
    sns.set_theme(style="whitegrid")
    y_arr = y_test.to_numpy(dtype=int)
    best_probs = test_probs_map[best_name]

    _plot_cm(y_arr, best_probs, 0.50, f"Confusion Matrix — {best_name} (Threshold = 0.50)", output_dir / "confusion_matrix.png")
    _plot_cm(y_arr, best_probs, best_thr, f"Confusion Matrix — {best_name} (Optimal Threshold = {best_thr:.2f})", output_dir / "confusion_matrix_opt.png")

    # PR Curve
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for name, probs in test_probs_map.items():
        precision, recall, _ = precision_recall_curve(y_arr, probs)
        ap = average_precision_score(y_arr, probs)
        ax.plot(recall, precision, label=f"{name} (PR-AUC = {ap:.4f})" + (" [BEST]" if name == best_name else ""), linewidth=2.6 if name == best_name else 1.5)
    baseline = float(y_arr.mean())
    ax.axhline(baseline, color="#64748b", linestyle="--", linewidth=1.1, label=f"No-Skill ({baseline:.4f})")
    ax.set_title("Precision–Recall Curve Comparison", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall (Fraud Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(output_dir / "pr_curve.png", dpi=150); plt.close(fig)

    # ROC Curve
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for name, probs in test_probs_map.items():
        fpr, tpr, _ = roc_curve(y_arr, probs)
        auc = roc_auc_score(y_arr, probs)
        ax.plot(fpr, tpr, label=f"{name} (ROC-AUC = {auc:.4f})" + (" [BEST]" if name == best_name else ""), linewidth=2.5 if name == best_name else 1.4)
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", linewidth=1.0, label="Random (0.5000)")
    ax.set_title("ROC Curve Comparison", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout(); fig.savefig(output_dir / "roc_curve.png", dpi=150); plt.close(fig)

    # Threshold Optimization Curve (Precision / Recall / F1 vs Threshold)
    thrs = np.arange(0.05, 0.99, 0.02)
    sweep = [compute_full_metrics(y_arr, best_probs, float(t)) for t in thrs]
    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    ax.plot(thrs, [m["Precision"] for m in sweep], label="Precision", linewidth=2.2)
    ax.plot(thrs, [m["Recall"] for m in sweep], label="Recall", linewidth=2.2)
    ax.plot(thrs, [m["F1"] for m in sweep], label="F1-Score", linewidth=2.6)
    ax.axvline(best_thr, color="#ef4444", linestyle="--", linewidth=1.6, label=f"Optimal F1 Thr = {best_thr:.2f}")
    ax.axvline(0.50, color="#94a3b8", linestyle=":", linewidth=1.2, label="Default Thr = 0.50")
    ax.set_title(f"Threshold Optimization Curve — {best_name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_ylim([0.0, 1.05])
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout(); fig.savefig(output_dir / "threshold_curve.png", dpi=150); plt.close(fig)


def save_background_sample(output_dir: Path, X_train_s: pd.DataFrame, y_train: pd.Series) -> None:
    if len(X_train_s) <= BACKGROUND_SAMPLE_SIZE:
        bg_df = X_train_s.copy()
    else:
        bg_df, _ = train_test_split(X_train_s, train_size=BACKGROUND_SAMPLE_SIZE, stratify=y_train, random_state=RANDOM_STATE)
    bg_df.reset_index(drop=True).to_csv(output_dir / "background_sample.csv", index=False)


def zip_artifacts(output_dir: Path, zip_path: Path) -> None:
    artifact_files = [
        "best_model.pkl",
        "scaler.pkl",
        "feature_names.pkl",
        "metrics.csv",
        "background_sample.csv",
        "confusion_matrix.png",
        "confusion_matrix_opt.png",
        "pr_curve.png",
        "roc_curve.png",
        "threshold_curve.png",
        "independent_test.csv",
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
        X_train_s,
        X_fit,
        y_train,
        y_fit,
        X_val_s,
        y_val,
        X_test_s,
        y_test,
        raw_test,
        scaler,
        feature_names,
    ) = preprocess_and_split(df)

    metrics_df, best_name, best_model, best_thr, test_probs_map = train_and_evaluate(
        X_fit, y_fit, X_val_s, y_val, X_test_s, y_test
    )
    save_plots(OUTPUT_DIR, y_test, best_name, best_thr, test_probs_map)
    save_background_sample(OUTPUT_DIR, X_train_s, y_train)

    print("[6/6] Saving model artifacts & independent_test.csv ...")
    joblib.dump(best_model, OUTPUT_DIR / "best_model.pkl")
    joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
    joblib.dump(feature_names, OUTPUT_DIR / "feature_names.pkl")
    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    raw_test.to_csv(OUTPUT_DIR / "independent_test.csv", index=False)
    zip_artifacts(OUTPUT_DIR, ZIP_PATH)
    print(f"\nDone! Best model: {best_name} | Optimal threshold: {best_thr:.2f}")


if __name__ == "__main__":
    main()
