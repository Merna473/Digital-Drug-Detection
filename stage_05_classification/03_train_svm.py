from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
EXPECTED_NUM_FEATURES = 141
MODEL_NAME = "svm"


def get_project_root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "data").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing 'data/' directory.")


def map_labels(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int).to_numpy()
    label_map = {POSITIVE_LABEL: 1, "NDD": 0, POSITIVE_LABEL.lower(): 1, "ndd": 0}
    mapped = series.astype(str).str.strip().map(label_map)
    if mapped.isna().any():
        bad_vals = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unexpected label values found: {bad_vals}")
    return mapped.astype(int).to_numpy()


def run_svm_training(project_root: Path | None = None) -> pd.DataFrame:
    root = project_root if project_root is not None else get_project_root()
    features_path = root / "data" / "processed" / "features" / "features_merged.parquet"
    output_dir = root / "outputs" / "stage_05" / MODEL_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(features_path).reset_index(drop=True)

    meta_cols = ["segment_path", "source_file_path", "fold", "group_id", "label"]
    missing_meta = [c for c in meta_cols if c not in df.columns]
    if missing_meta:
        raise KeyError(f"Missing expected metadata columns: {missing_meta}")

    y_true = map_labels(df["label"])
    groups = df["group_id"]

    feature_cols = [c for c in df.columns if c not in meta_cols]
    if len(feature_cols) != EXPECTED_NUM_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_NUM_FEATURES} feature columns, got {len(feature_cols)}."
        )

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        X = X.fillna(0.0)

    oof_prob = np.zeros(len(df), dtype=np.float64)
    oof_fold = np.full(len(df), -1, dtype=int)

    unique_folds = sorted(df["fold"].unique())
    if len(unique_folds) == N_SPLITS:
        splits = [
            (
                int(f),
                np.flatnonzero(df["fold"].to_numpy() != f),
                np.flatnonzero(df["fold"].to_numpy() == f),
            )
            for f in unique_folds
        ]
    else:
        gkf = GroupKFold(n_splits=N_SPLITS)
        splits = [
            (fold_idx, train_idx, test_idx)
            for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y_true, groups=groups))
        ]

    fold_records = []
    for fold_id, train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx], y_true[train_idx]
        X_test, y_test = X.iloc[test_idx], y_true[test_idx]

        clf = make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                random_state=RANDOM_SEED,
            ),
        )
        clf.fit(X_train, y_train)

        y_prob_test = clf.predict_proba(X_test)[:, 1]
        y_pred_test = (y_prob_test >= DECISION_THRESHOLD).astype(int)

        oof_prob[test_idx] = y_prob_test
        oof_fold[test_idx] = fold_id

        fold_records.append(
            {
                "model_name": MODEL_NAME,
                "fold": fold_id,
                "accuracy": accuracy_score(y_test, y_pred_test),
                "precision": precision_score(y_test, y_pred_test, zero_division=0),
                "recall": recall_score(y_test, y_pred_test, zero_division=0),
                "f1": f1_score(y_test, y_pred_test, zero_division=0),
                "roc_auc": roc_auc_score(y_test, y_prob_test),
                "pr_auc": average_precision_score(y_test, y_prob_test),
            }
        )

    oof_pred = (oof_prob >= DECISION_THRESHOLD).astype(int)
    oof_df = pd.DataFrame(
        {
            "segment_path": df["segment_path"].astype(str),
            "source_file_path": df["source_file_path"].astype(str),
            "fold": oof_fold,
            "group_id": groups,
            "y_true": y_true,
            "y_prob": oof_prob,
            "y_pred": oof_pred,
            "model_name": MODEL_NAME,
        }
    )
    oof_path = output_dir / "oof_predictions.parquet"
    oof_df.to_parquet(oof_path, index=False)

    metrics_df = pd.DataFrame(fold_records)
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    summary_df = pd.DataFrame(
        [
            {"model_name": MODEL_NAME, "fold": "mean", **metrics_df[metric_cols].mean(axis=0).to_dict()},
            {"model_name": MODEL_NAME, "fold": "std", **metrics_df[metric_cols].std(axis=0, ddof=1).to_dict()},
        ]
    )
    full_metrics_df = pd.concat([metrics_df, summary_df], ignore_index=True)
    metrics_path = output_dir / "fold_metrics.csv"
    full_metrics_df.to_csv(metrics_path, index=False)

    print(f"Saved OOF predictions to: {oof_path}")
    print(f"Saved fold metrics to:    {metrics_path}")
    print(f"Validated features count: {len(feature_cols)}")
    print("\nFold Metrics Summary:")
    print(full_metrics_df.to_string(index=False))

    return full_metrics_df


def main() -> None:
    run_svm_training()


if __name__ == "__main__":
    main()