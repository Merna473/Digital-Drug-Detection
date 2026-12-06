"""
Stage 5 - Task 3: XGBoost Classifier
File: stage_05_classification/02_train_xgboost.py

Implements the Stage 5 specification:
- Grouped 5-Fold CV using the existing `fold` column.
- Checks that `group_id` never crosses train/test within a fold.
- Uses only numeric feature columns with prefixes st_, fr_, tf_, md_.
- Saves OOF predictions and per-fold metrics in the agreed schema.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")
MODEL_NAME = "xgboost"


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "data" / "processed" / "features" / "features_merged.parquet").exists():
            return parent
        if (parent / "data" / "processed").is_dir() and (parent / "outputs").exists():
            return parent
    # Expected layout: PROJECT_ROOT/stage_05_classification/this_file.py
    return here.parent.parent


def _binary_labels(series: pd.Series) -> np.ndarray:
    normalized = series.astype(str).str.strip().str.upper()
    mapping = {"DD": 1, "NDD": 0, "1": 1, "0": 0}
    unknown = sorted(set(normalized.unique()) - set(mapping))
    if unknown:
        raise ValueError(f"Unknown label values: {unknown}. Expected DD/NDD or 1/0.")
    return normalized.map(mapping).astype(np.int8).to_numpy()


def _check_group_split(frame: pd.DataFrame) -> None:
    required = {"fold", "group_id", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"features_merged.parquet is missing required columns: {sorted(missing)}")

    folds = sorted(pd.to_numeric(frame["fold"], errors="raise").astype(int).unique().tolist())
    if folds != list(range(N_SPLITS)):
        raise ValueError(f"Expected fold values 0..4; found {folds}")

    if frame["group_id"].isna().any():
        raise ValueError("group_id contains missing values; refusing to train.")

    # A group must be assigned to one and only one fold in the complete dataset.
    group_fold_counts = frame.groupby("group_id", dropna=False)["fold"].nunique()
    bad_groups = int((group_fold_counts != 1).sum())
    if bad_groups:
        raise ValueError(f"{bad_groups} group_id values occur in more than one fold.")

    for fold in range(N_SPLITS):
        train_groups = set(frame.loc[frame["fold"] != fold, "group_id"].astype(str))
        test_groups = set(frame.loc[frame["fold"] == fold, "group_id"].astype(str))
        overlap = train_groups & test_groups
        if overlap:
            raise ValueError(f"Data leakage in fold {fold}: {len(overlap)} group_id values overlap.")


def _metrics(y_true: np.ndarray, y_prob: np.ndarray, fold_value):
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(np.int8)
    result = {
        "model_name": MODEL_NAME,
        "fold": fold_value,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = roc_auc_score(y_true, y_prob)
        result["pr_auc"] = average_precision_score(y_true, y_prob)
    return result


def run_xgboost_training(project_root=None):
    root = Path(project_root).resolve() if project_root else _find_project_root()
    input_path = root / "data" / "processed" / "features" / "features_merged.parquet"
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    frame = pd.read_parquet(input_path)
    if len(frame) != 64397:
        warnings.warn(f"PDF specifies 64,397 rows; file currently has {len(frame):,}. Continuing after schema checks.")

    required_identity = ["segment_path", "source_file_path", "group_id", "fold", "label"]
    missing = [c for c in required_identity if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required Stage 5 columns: {missing}")

    feature_cols = [
        c for c in frame.columns
        if c.startswith(FEATURE_PREFIXES) and pd.api.types.is_numeric_dtype(frame[c])
    ]
    if len(feature_cols) != 141:
        raise ValueError(
            f"Expected 141 numeric feature columns with prefixes {FEATURE_PREFIXES}; "
            f"found {len(feature_cols)}. Check the merged feature file before training."
        )

    _check_group_split(frame)
    X = frame[feature_cols].replace([np.inf, -np.inf], np.nan)
    if X.isna().any().any():
        bad = int(X.isna().sum().sum())
        raise ValueError(f"Feature matrix contains {bad} NaN/Inf values. Fix upstream data; no silent imputation.")
    y = _binary_labels(frame["label"])

    output_dir = root / "outputs" / "stage_05" / MODEL_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    oof = pd.DataFrame({
        "segment_path": frame["segment_path"].astype(str),
        "source_file_path": frame["source_file_path"].astype(str),
        "group_id": frame["group_id"].astype(str),
        "fold": pd.to_numeric(frame["fold"], errors="raise").astype(int),
        "y_true": y,
        "y_prob": np.nan,
        "y_pred": -1,
        "model_name": MODEL_NAME,
    })

    fold_rows = []
    for fold in range(N_SPLITS):
        train_idx = frame.index[frame["fold"].astype(int) != fold]
        test_idx = frame.index[frame["fold"].astype(int) == fold]
        model = XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
            tree_method="hist",
        )
        model.fit(X.loc[train_idx], y[train_idx.to_numpy()])
        probabilities = model.predict_proba(X.loc[test_idx])[:, 1]
        oof.loc[test_idx, "y_prob"] = probabilities
        oof.loc[test_idx, "y_pred"] = (probabilities >= DECISION_THRESHOLD).astype(np.int8)
        fold_rows.append(_metrics(y[test_idx.to_numpy()], probabilities, fold))

        print(
            f"Fold {fold}: "
            f"Accuracy={fold_rows[-1]['accuracy']:.4f}, "
            f"Precision={fold_rows[-1]['precision']:.4f}, "
            f"Recall={fold_rows[-1]['recall']:.4f}, "
            f"F1={fold_rows[-1]['f1']:.4f}, "
            f"ROC-AUC={fold_rows[-1]['roc_auc']:.4f}, "
            f"PR-AUC={fold_rows[-1]['pr_auc']:.4f}"
        )

    if oof["y_prob"].isna().any() or (oof["y_pred"] < 0).any():
        raise RuntimeError("OOF generation incomplete: some rows did not receive a test-fold prediction.")

    metrics = pd.DataFrame(fold_rows)
    numeric_metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    mean_row = {"model_name": MODEL_NAME, "fold": "mean"}
    std_row = {"model_name": MODEL_NAME, "fold": "std"}
    for col in numeric_metrics:
        mean_row[col] = metrics[col].mean()
        std_row[col] = metrics[col].std(ddof=1)
    metrics = pd.concat([metrics, pd.DataFrame([mean_row, std_row])], ignore_index=True)

    oof.to_parquet(output_dir / "oof_predictions.parquet", index=False)
    metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    print(f"\nSaved: {output_dir / 'oof_predictions.parquet'}")
    print(f"Saved: {output_dir / 'fold_metrics.csv'}")
    print("\nMetrics summary:")
    print(metrics.to_string(index=False))
    return oof, metrics


if __name__ == "__main__":
    run_xgboost_training()
