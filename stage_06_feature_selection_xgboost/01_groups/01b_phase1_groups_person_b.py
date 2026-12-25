
"""
Stage 6 - Phase 1: Feature Groups - Person B
File: 01b_phase1_groups_person_b.py

Runs ONLY XGB-11 through XGB-15.
Uses the same fixed outer folds and XGBoost baseline configuration as Stage 5.
Does not modify Person A files and does not perform merging.

Expected location:
PROJECT_ROOT/stage_06_feature_selection_xgboost/01_groups/
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
)

# Shared constants: keep identical to the Stage 6 specification and Stage 5.
N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")

EXPECTED_GROUP_COUNTS = {
    "st_": 7,
    "fr_": 27,
    "tf_": 92,
    "md_": 15,
}

EXPECTED_FEATURE_COUNT = 141
MODEL_NAME = "xgboost"

# Same baseline parameters used in Stage 5.
XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
    "tree_method": "hist",
}

# Person B's assigned experiments from the Stage 6 specification.
EXPERIMENTS = [
    {
        "experiment_id": "XGB-11",
        "experiment_type": "Triple",
        "prefixes": ("st_", "fr_", "tf_"),
        "feature_group_names": "Stereo + Frequency + Time-Frequency",
    },
    {
        "experiment_id": "XGB-12",
        "experiment_type": "Triple",
        "prefixes": ("st_", "fr_", "md_"),
        "feature_group_names": "Stereo + Frequency + Modulation",
    },
    {
        "experiment_id": "XGB-13",
        "experiment_type": "Triple",
        "prefixes": ("st_", "tf_", "md_"),
        "feature_group_names": "Stereo + Time-Frequency + Modulation",
    },
    {
        "experiment_id": "XGB-14",
        "experiment_type": "Triple",
        "prefixes": ("fr_", "tf_", "md_"),
        "feature_group_names": "Frequency + Time-Frequency + Modulation",
    },
    {
        "experiment_id": "XGB-15",
        "experiment_type": "Full",
        "prefixes": ("st_", "fr_", "tf_", "md_"),
        "feature_group_names": "All 4 Groups",
    },
]


def _resolve_project_root(
    project_root: str | Path | None = None,
) -> Path:
    """Find PROJECT_ROOT without machine-specific paths."""

    if project_root is not None:
        root = Path(project_root).expanduser().resolve()

        if not root.is_dir():
            raise NotADirectoryError(
                f"PROJECT_ROOT does not exist: {root}"
            )

        return root

    here = Path(__file__).resolve()

    for candidate in (here.parent, *here.parents):
        if (
            candidate
            / "data"
            / "processed"
            / "features"
            / "features_merged.parquet"
        ).is_file():
            return candidate

    raise FileNotFoundError(
        "Could not detect PROJECT_ROOT. Expected "
        "data/processed/features/features_merged.parquet. "
        "Pass project_root explicitly."
    )


def _map_labels(series: pd.Series) -> np.ndarray:
    """Convert DD to 1 and NDD to 0."""

    normalized = series.astype(str).str.strip().str.upper()

    mapping = {
        "DD": 1,
        "NDD": 0,
        "1": 1,
        "0": 0,
    }

    unknown = sorted(
        set(normalized.unique()) - set(mapping)
    )

    if unknown:
        raise ValueError(
            f"Unknown label values: {unknown}. "
            "Expected DD/NDD or 1/0."
        )

    return normalized.map(mapping).astype(np.int8).to_numpy()


def _validate_and_get_features(
    frame: pd.DataFrame,
) -> dict[str, list[str]]:

    required_columns = [
        "segment_path",
        "source_file_path",
        "group_id",
        "fold",
        "label",
    ]

    missing = [
        column
        for column in required_columns
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if frame.empty:
        raise ValueError(
            "features_merged.parquet is empty."
        )

    for column in required_columns:
        if frame[column].isna().any():
            raise ValueError(
                f"Column {column!r} contains missing values."
            )

    if frame["segment_path"].astype(str).duplicated().any():
        raise ValueError(
            "segment_path contains duplicate rows."
        )

    numeric_folds = pd.to_numeric(
        frame["fold"],
        errors="raise"
    )

    if numeric_folds.isna().any():
        raise ValueError(
            "fold contains missing values."
        )

    if not np.allclose(
        numeric_folds.to_numpy(dtype=float),
        np.round(numeric_folds.to_numpy(dtype=float)),
    ):
        raise ValueError(
            "fold must contain integer values only."
        )

    folds = sorted(
        numeric_folds.astype(int).unique().tolist()
    )

    if folds != list(range(N_SPLITS)):
        raise ValueError(
            f"Expected folds 0..4; found {folds}."
        )

    # Each group_id must belong to only one fold.
    group_fold_counts = (
        frame.groupby("group_id", dropna=False)["fold"].nunique()
    )

    bad_groups = int(
        (group_fold_counts != 1).sum()
    )

    if bad_groups:
        raise ValueError(
            f"{bad_groups} group_id values occur in "
            "more than one fold."
        )

    # Detect numeric feature columns by their prefixes.
    features_by_prefix = {}

    for prefix, expected_count in EXPECTED_GROUP_COUNTS.items():

        columns = [
            str(column)
            for column in frame.columns
            if str(column).startswith(prefix)
            and pd.api.types.is_numeric_dtype(frame[column])
        ]

        if len(columns) != expected_count:
            raise ValueError(
                f"Expected {expected_count} numeric "
                f"{prefix!r} features; found {len(columns)}."
            )

        features_by_prefix[prefix] = sorted(columns)

    all_features = [
        column
        for prefix in FEATURE_PREFIXES
        for column in features_by_prefix[prefix]
    ]

    if len(all_features) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features; "
            f"found {len(all_features)}."
        )

    if frame["group_id"].astype(str).str.strip().eq("").any():
        raise ValueError(
            "group_id contains blank identifiers."
        )

    feature_frame = frame[all_features].replace(
        [np.inf, -np.inf],
        np.nan
    )

    if feature_frame.isna().any().any():
        bad_values = int(
            feature_frame.isna().sum().sum()
        )

        raise ValueError(
            f"Feature matrix contains {bad_values} "
            "NaN/Inf values."
        )

    _map_labels(frame["label"])

    fold_values = (
        pd.to_numeric(frame["fold"], errors="raise")
        .astype(int)
    )

    # Validate each held-out fold.
    for fold in range(N_SPLITS):

        train_groups = set(
            frame.loc[
                fold_values != fold,
                "group_id"
            ].astype(str)
        )

        test_groups = set(
            frame.loc[
                fold_values == fold,
                "group_id"
            ].astype(str)
        )

        overlap = train_groups.intersection(test_groups)

        if overlap:
            raise ValueError(
                f"Group leakage in fold {fold}: "
                f"{len(overlap)} overlapping groups."
            )

        y_test = _map_labels(
            frame.loc[
                fold_values == fold,
                "label"
            ]
        )

        if set(np.unique(y_test)) != {0, 1}:
            raise ValueError(
                f"Fold {fold} test partition does not "
                "contain both DD and NDD."
            )

    return features_by_prefix


def _calculate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:

    y_pred = (
        y_prob >= DECISION_THRESHOLD
    ).astype(np.int8)

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "dd_precision": float(
            precision_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),

        "dd_recall": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=1,
                zero_division=0,
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),

        "pr_auc": float(
            average_precision_score(y_true, y_prob)
        ),
    }


def run_phase1_groups_person_b(
    project_root: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    """
    Run Person B's XGB-11..XGB-15 experiments.

    Train on four existing folds and evaluate on
    the remaining fold.

    Feature selection and tuning are not performed
    in this phase.
    """

    root = _resolve_project_root(project_root)

    input_path = (
        root
        / "data"
        / "processed"
        / "features"
        / "features_merged.parquet"
    )

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Required feature file not found: {input_path}"
        )

    frame = pd.read_parquet(input_path)

    features_by_prefix = (
        _validate_and_get_features(frame)
    )

    y = _map_labels(frame["label"])

    fold_values = (
        pd.to_numeric(frame["fold"], errors="raise")
        .astype(int)
        .to_numpy()
    )

    # Person B's isolated intermediate output folder.
    output_dir = (
        root
        / "outputs"
        / "stage_06_feature_selection_xgboost"
        / "phase_1_groups"
        / "person_b"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_rows = []

    print("=" * 76)
    print("STAGE 6 - PHASE 1 (GROUPS) - PERSON B")
    print(
        "Experiments: XGB-11, XGB-12, "
        "XGB-13, XGB-14, XGB-15"
    )
    print(f"Project root: {root}")
    print(f"Dataset rows: {len(frame):,}")
    print("=" * 76)

    for experiment in EXPERIMENTS:

        experiment_id = experiment["experiment_id"]
        prefixes = experiment["prefixes"]

        feature_columns = [
            column
            for prefix in prefixes
            for column in features_by_prefix[prefix]
        ]

        X = frame[feature_columns]

        print(
            f"\n{experiment_id}: "
            f"{experiment['feature_group_names']} "
            f"({len(feature_columns)} features)"
        )

        for fold in range(N_SPLITS):

            train_indices = np.flatnonzero(
                fold_values != fold
            )

            test_indices = np.flatnonzero(
                fold_values == fold
            )

            model = XGBClassifier(
                **XGBOOST_PARAMS
            )

            model.fit(
                X.iloc[train_indices],
                y[train_indices]
            )

            y_probability = model.predict_proba(
                X.iloc[test_indices]
            )[:, 1]

            metrics = _calculate_metrics(
                y[test_indices],
                y_probability
            )

            result_rows.append({
                "experiment_id": experiment_id,
                "experiment_type": experiment["experiment_type"],
                "feature_group_names": experiment["feature_group_names"],
                "feature_prefixes": "+".join(prefixes),
                "n_features": len(feature_columns),
                "model_name": MODEL_NAME,
                "fold": fold,
                **metrics,
            })

            print(
                f"  Fold {fold} | "
                f"Accuracy={metrics['accuracy']:.4f} | "
                f"Balanced Accuracy={metrics['balanced_accuracy']:.4f} | "
                f"Macro-F1={metrics['macro_f1']:.4f} | "
                f"DD Precision={metrics['dd_precision']:.4f} | "
                f"DD Recall={metrics['dd_recall']:.4f} | "
                f"ROC-AUC={metrics['roc_auc']:.4f} | "
                f"PR-AUC={metrics['pr_auc']:.4f}"
            )

    fold_results = pd.DataFrame(result_rows)

    expected_rows = (
        len(EXPERIMENTS) * N_SPLITS
    )

    if len(fold_results) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} rows; "
            f"generated {len(fold_results)}."
        )

    if fold_results.duplicated(
        ["experiment_id", "fold"]
    ).any():

        raise RuntimeError(
            "Duplicate experiment_id/fold rows detected."
        )

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "dd_precision",
        "dd_recall",
        "roc_auc",
        "pr_auc",
    ]

    # Calculate Mean and Std across the five folds.
    aggregate_rows = []

    for experiment in EXPERIMENTS:

        subset = fold_results[
            fold_results["experiment_id"]
            == experiment["experiment_id"]
        ]

        row = {
            "experiment_id": experiment["experiment_id"],
            "experiment_type": experiment["experiment_type"],
            "feature_group_names": experiment["feature_group_names"],
            "feature_prefixes": "+".join(
                experiment["prefixes"]
            ),
            "n_features": int(
                subset["n_features"].iloc[0]
            ),
            "model_name": MODEL_NAME,
            "n_folds": N_SPLITS,
        }

        for metric in metric_columns:

            row[f"{metric}_mean"] = float(
                subset[metric].mean()
            )

            row[f"{metric}_std"] = float(
                subset[metric].std(ddof=1)
            )

        aggregate_rows.append(row)

    aggregate = pd.DataFrame(
        aggregate_rows
    )

    fold_results_path = (
        output_dir
        / "group_fold_results_person_b.csv"
    )

    aggregate_path = (
        output_dir
        / "group_results_person_b.csv"
    )

    fold_results.to_csv(
        fold_results_path,
        index=False
    )

    aggregate.to_csv(
        aggregate_path,
        index=False
    )

    print("\n" + "=" * 76)

    print(
        f"Saved fold-level details: "
        f"{fold_results_path}"
    )

    print(
        f"Saved Person B aggregate: "
        f"{aggregate_path}"
    )

    print(
        "Person A files and merge files were not modified."
    )

    print("=" * 76)

    return fold_results, aggregate


if __name__ == "__main__":
    run_phase1_groups_person_b()
