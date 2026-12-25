
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from xgboost import XGBClassifier


# ============================================================
# 1. PROJECT CONSTANTS
# ============================================================

N_SPLITS = 5
EXPECTED_FOLDS = (0, 1, 2, 3, 4)

RANDOM_SEED = 42

POSITIVE_LABEL = 1       # DD
NEGATIVE_LABEL = 0       # NDD

DECISION_THRESHOLD = 0.5

MODEL_NAME = "XGBoost"
OWNER = "person_a"

FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")

EXPECTED_FEATURE_COUNTS = {
    "st_": 7,
    "fr_": 27,
    "tf_": 92,
    "md_": 15,
}

KEY_COLUMNS = (
    "segment_path",
    "fold",
    "group_id",
    "source_file_path",
)

TARGET_CANDIDATES = (
    "label",
    "y_true",
    "target",
    "class",
)


# ============================================================
# 2. PERSON A EXPERIMENT CONFIGURATION
# ============================================================

PERSON_A_EXPERIMENTS = (
    # Individual experiments
    ("XGB-01", "Individual", ("st_",)),
    ("XGB-02", "Individual", ("fr_",)),
    ("XGB-03", "Individual", ("tf_",)),
    ("XGB-04", "Individual", ("md_",)),

    # Pairwise experiments
    ("XGB-05", "Pairwise", ("st_", "fr_")),
    ("XGB-06", "Pairwise", ("st_", "tf_")),
    ("XGB-07", "Pairwise", ("st_", "md_")),
    ("XGB-08", "Pairwise", ("fr_", "tf_")),
    ("XGB-09", "Pairwise", ("fr_", "md_")),
    ("XGB-10", "Pairwise", ("tf_", "md_")),
)


METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "dd_precision",
    "dd_recall",
    "roc_auc",
    "pr_auc",
)


# ============================================================
# 3. PROJECT PATHS
# ============================================================

def resolve_project_root() -> Path:
    """
    Resolve project root from this script location.

    Expected structure:

        project_root/
            data/
            stage_06_feature_selection_xgboost/
                01_groups/
                    01a_phase1_groups_person_a.py
    """

    return Path(__file__).resolve().parents[2]


def get_features_path(project_root: Path) -> Path:
    return (
        project_root
        / "data"
        / "processed"
        / "features"
        / "features_merged.parquet"
    )


def get_output_directory(project_root: Path) -> Path:
    return (
        project_root
        / "outputs"
        / "stage_06_feature_selection_xgboost"
        / "phase_1_groups"
    )


# ============================================================
# 4. DATA LOADING
# ============================================================

def load_features_dataframe(
    project_root: Path,
) -> pd.DataFrame:

    features_path = get_features_path(project_root)

    if not features_path.exists():
        raise FileNotFoundError(
            f"Features dataset not found:\n{features_path}"
        )

    print(f"Dataset: {features_path}")

    df = pd.read_parquet(features_path)

    if df.empty:
        raise ValueError("The features dataset is empty.")

    return df.reset_index(drop=True)


# ============================================================
# 5. SCHEMA VALIDATION
# ============================================================

def validate_required_columns(
    df: pd.DataFrame,
) -> None:
    """
    Validate metadata/key columns only.

    Target detection is intentionally handled separately.
    """

    missing_columns = [
        column
        for column in KEY_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required key columns: {missing_columns}"
        )


def detect_target_column(
    df: pd.DataFrame,
) -> str:
    """
    Detect the available target column.

    Supported names:
        label, y_true, target, class
    """

    for candidate in TARGET_CANDIDATES:
        if candidate in df.columns:
            return candidate

    raise KeyError(
        "Target column not found. "
        f"Expected one of: {TARGET_CANDIDATES}"
    )


def normalize_target(
    series: pd.Series,
) -> np.ndarray:
    """
    Convert target labels into binary values.

    DD  = 1
    NDD = 0
    """

    if series.isna().any():
        raise ValueError(
            "Target column contains missing values."
        )

    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):
        normalized = (
            series.astype(str)
            .str.strip()
            .str.upper()
            .map({
                "DD": POSITIVE_LABEL,
                "1": POSITIVE_LABEL,
                "NDD": NEGATIVE_LABEL,
                "0": NEGATIVE_LABEL,
            })
        )

        if normalized.isna().any():
            unexpected = (
                series[normalized.isna()]
                .unique()
                .tolist()
            )

            raise ValueError(
                f"Unexpected target labels: {unexpected}"
            )

        y = normalized.to_numpy(dtype=np.int64)

    else:
        numeric = pd.to_numeric(
            series,
            errors="raise",
        )

        if not numeric.isin(
            [NEGATIVE_LABEL, POSITIVE_LABEL]
        ).all():
            raise ValueError(
                "Numeric target must contain only 0 and 1."
            )

        y = numeric.to_numpy(dtype=np.int64)

    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError(
            "Both classes DD=1 and NDD=0 must be present."
        )

    return y


def validate_dataset_keys(
    df: pd.DataFrame,
) -> None:
    """
    Validate sample identifiers and metadata.
    """

    for column in KEY_COLUMNS:
        if df[column].isna().any():
            raise ValueError(
                f"Missing values detected in {column}."
            )

    if df["segment_path"].duplicated().any():
        raise ValueError(
            "Duplicate segment_path values detected."
        )

    print("Dataset key validation: PASSED")


# ============================================================
# 6. FEATURE GROUP VALIDATION
# ============================================================

def detect_feature_columns(
    df: pd.DataFrame,
) -> list[str]:

    return [
        column
        for column in df.columns
        if isinstance(column, str)
        and column.startswith(FEATURE_PREFIXES)
    ]


def validate_feature_groups(
    df: pd.DataFrame,
) -> None:
    """
    Verify all 141 expected features.
    """

    all_features = detect_feature_columns(df)

    expected_total = sum(
        EXPECTED_FEATURE_COUNTS.values()
    )

    if len(all_features) != expected_total:
        raise ValueError(
            f"Expected {expected_total} features, "
            f"found {len(all_features)}."
        )

    print("\nFEATURE GROUP VALIDATION")

    for prefix, expected_count in (
        EXPECTED_FEATURE_COUNTS.items()
    ):

        actual_count = sum(
            column.startswith(prefix)
            for column in all_features
        )

        print(
            f"{prefix}: {actual_count}/{expected_count}"
        )

        if actual_count != expected_count:
            raise ValueError(
                f"Feature count mismatch for {prefix}: "
                f"expected {expected_count}, "
                f"found {actual_count}."
            )

    print("Total features: 141")
    print("Feature group validation: PASSED")


def select_features_by_prefixes(
    df: pd.DataFrame,
    prefixes: tuple[str, ...],
) -> list[str]:
    """
    Select features for one experiment.
    """

    selected = [
        column
        for column in df.columns
        if isinstance(column, str)
        and column.startswith(prefixes)
    ]

    expected_count = sum(
        EXPECTED_FEATURE_COUNTS[prefix]
        for prefix in prefixes
    )

    if len(selected) != expected_count:
        raise ValueError(
            f"Feature count mismatch for {prefixes}. "
            f"Expected {expected_count}, found {len(selected)}."
        )

    if not selected:
        raise ValueError(
            f"No features found for prefixes: {prefixes}"
        )

    return selected


def validate_feature_values(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    """
    Verify selected features are numeric and finite.
    """

    for column in feature_columns:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"Non-numeric feature detected: {column}"
            )

    values = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "NaN or infinite values detected in feature matrix."
        )


# ============================================================
# 7. OUTER FOLD VALIDATION
# ============================================================

def validate_folds(
    df: pd.DataFrame,
) -> list[int]:
    """
    Validate the five predefined outer folds.

    No new folds are generated.
    """

    numeric_folds = pd.to_numeric(
        df["fold"],
        errors="raise",
    )

    if numeric_folds.isna().any():
        raise ValueError(
            "Fold column contains missing values."
        )

    if not np.all(
        numeric_folds == np.floor(numeric_folds)
    ):
        raise ValueError(
            "Fold values must be integers."
        )

    folds = sorted(
        numeric_folds.astype(int).unique().tolist()
    )

    if tuple(folds) != EXPECTED_FOLDS:
        raise ValueError(
            f"Expected folds {EXPECTED_FOLDS}, "
            f"found {folds}."
        )

    group_fold_counts = (
        pd.DataFrame({
            "group_id": df["group_id"].astype(str),
            "fold": numeric_folds.astype(int),
        })
        .groupby("group_id")["fold"]
        .nunique()
    )

    leakage_count = int(
        (group_fold_counts > 1).sum()
    )

    if leakage_count:
        raise ValueError(
            f"Group leakage detected: {leakage_count} groups."
        )

    print(f"Outer folds: {folds}")
    print("Group leakage: 0")

    return folds


# ============================================================
# 8. XGBOOST BASELINE MODEL
# ============================================================

def build_xgb_model(
    scale_pos_weight: float,
) -> XGBClassifier:
    """
    Fixed baseline configuration.

    The same configuration is used for all Person A
    experiments to ensure a fair feature-group comparison.
    """

    return XGBClassifier(
        objective="binary:logistic",
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        eval_metric="logloss",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        verbosity=0,
    )


# ============================================================
# 9. EVALUATION METRICS
# ============================================================

def compute_fold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    """
    Compute all seven metrics specified in the plan.
    """

    y_pred = (
        y_prob >= DECISION_THRESHOLD
    ).astype(np.int64)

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
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),

        "dd_recall": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=POSITIVE_LABEL,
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


# ============================================================
# 10. RUN ONE EXPERIMENT
# ============================================================

def run_single_experiment(
    df: pd.DataFrame,
    y_all: np.ndarray,
    folds_all: np.ndarray,
    experiment: tuple[str, str, tuple[str, ...]],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    pd.DataFrame,
]:
    """
    Execute one experiment across the five fixed outer folds.
    """

    exp_id, exp_type, prefixes = experiment

    feature_columns = select_features_by_prefixes(
        df,
        prefixes,
    )

    validate_feature_values(
        df,
        feature_columns,
    )

    X_all = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    n_features = len(feature_columns)

    print("\n" + "=" * 65)
    print(f"Experiment: {exp_id}")
    print(f"Type: {exp_type}")
    print(f"Feature groups: {' + '.join(prefixes)}")
    print(f"Number of features: {n_features}")
    print("=" * 65)

    fold_metric_values = {
        metric: []
        for metric in METRIC_NAMES
    }

    fold_rows: list[dict[str, Any]] = []

    oof_probs = np.full(
        len(df),
        np.nan,
        dtype=np.float64,
    )

    # --------------------------------------------------------
    # Fixed Outer Folds
    # --------------------------------------------------------

    for fold_value in EXPECTED_FOLDS:

        print(f"\n{exp_id} | Fold {fold_value}")

        validation_mask = (
            folds_all == fold_value
        )

        training_mask = ~validation_mask

        X_train = X_all[training_mask]
        y_train = y_all[training_mask]

        X_val = X_all[validation_mask]
        y_val = y_all[validation_mask]

        if len(y_train) == 0 or len(y_val) == 0:
            raise ValueError(
                f"Empty train/validation partition in fold {fold_value}."
            )

        # Class weights are calculated from training data only.
        positive_count = int(
            np.sum(y_train == POSITIVE_LABEL)
        )

        negative_count = int(
            np.sum(y_train == NEGATIVE_LABEL)
        )

        if positive_count == 0 or negative_count == 0:
            raise ValueError(
                f"Both classes must exist in training fold {fold_value}."
            )

        scale_pos_weight = (
            negative_count / positive_count
        )

        model = build_xgb_model(
            scale_pos_weight=scale_pos_weight
        )

        model.fit(
            X_train,
            y_train,
            verbose=False,
        )

        # Predict probabilities for the held-out fold.
        val_probs = model.predict_proba(X_val)[:, 1]

        oof_probs[validation_mask] = val_probs

        # Calculate metrics.
        metrics = compute_fold_metrics(
            y_true=y_val,
            y_prob=val_probs,
        )

        for metric in METRIC_NAMES:
            fold_metric_values[metric].append(
                metrics[metric]
            )

        fold_record = {
            "exp_id": exp_id,
            "owner": OWNER,
            "model_name": MODEL_NAME,
            "exp_type": exp_type,
            "prefixes": "+".join(prefixes),
            "n_features": n_features,
            "fold": int(fold_value),
            "random_seed": RANDOM_SEED,
            "decision_threshold": DECISION_THRESHOLD,
            "scale_pos_weight": float(scale_pos_weight),
            "n_train_samples": int(len(y_train)),
            "n_validation_samples": int(len(y_val)),
            **metrics,
        }

        fold_rows.append(fold_record)

        print(
            f"Macro-F1: {metrics['macro_f1']:.4f} | "
            f"ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f}"
        )

    # --------------------------------------------------------
    # OOF Completeness Check
    # --------------------------------------------------------

    if np.isnan(oof_probs).any():
        raise RuntimeError(
            f"Incomplete OOF predictions for {exp_id}."
        )

    if len(oof_probs) != len(df):
        raise RuntimeError(
            f"OOF sample count mismatch for {exp_id}."
        )

    # --------------------------------------------------------
    # Aggregate Mean and Standard Deviation
    # --------------------------------------------------------

    summary_record = {
        "exp_id": exp_id,
        "owner": OWNER,
        "model_name": MODEL_NAME,
        "exp_type": exp_type,
        "prefixes": "+".join(prefixes),
        "n_features": n_features,
        "n_folds": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "decision_threshold": DECISION_THRESHOLD,
    }

    for metric in METRIC_NAMES:

        values = np.asarray(
            fold_metric_values[metric],
            dtype=np.float64,
        )

        summary_record[f"{metric}_mean"] = float(
            np.mean(values)
        )

        summary_record[f"{metric}_std"] = float(
            np.std(values, ddof=1)
        )

    # --------------------------------------------------------
    # Standardized OOF Output
    # --------------------------------------------------------

    oof_part = df[list(KEY_COLUMNS)].copy()

    oof_part["exp_id"] = exp_id
    oof_part["owner"] = OWNER
    oof_part["model_name"] = MODEL_NAME

    oof_part["y_true"] = y_all
    oof_part["y_prob"] = oof_probs

    oof_part["y_pred"] = (
        oof_probs >= DECISION_THRESHOLD
    ).astype(np.int64)

    return (
        summary_record,
        fold_rows,
        oof_part,
    )


# ============================================================
# 11. PERSON A MAIN ORCHESTRATOR
# ============================================================

def run_phase1_groups_person_a(
    features_df: pd.DataFrame | None = None,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """
    Main orchestrator for Person A.

    Executes:
        XGB-01 to XGB-10

    4 Individual experiments
    6 Pairwise experiments
    5 fixed outer folds
    """

    project_root = resolve_project_root()

    print("\n" + "=" * 70)
    print("STAGE 06 - PHASE 1 - PERSON A")
    print("Feature Group Analysis")
    print("=" * 70)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    if features_df is None:
        df = load_features_dataframe(project_root)
    else:
        df = features_df.copy().reset_index(drop=True)

    print(f"Dataset shape: {df.shape}")

    # --------------------------------------------------------
    # Validate schema
    # --------------------------------------------------------

    validate_required_columns(df)

    target_column = detect_target_column(df)

    print(f"Detected target column: {target_column}")

    y_all = normalize_target(
        df[target_column]
    )

    validate_dataset_keys(df)

    validate_feature_groups(df)

    unique_folds = validate_folds(df)

    folds_all = pd.to_numeric(
        df["fold"],
        errors="raise",
    ).to_numpy(dtype=np.int64)

    print(
        f"Class distribution: "
        f"NDD={(y_all == NEGATIVE_LABEL).sum()}, "
        f"DD={(y_all == POSITIVE_LABEL).sum()}"
    )

    # --------------------------------------------------------
    # Execute experiments
    # --------------------------------------------------------

    summary_rows: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    oof_frames: list[pd.DataFrame] = []

    for experiment in PERSON_A_EXPERIMENTS:

        summary_record, fold_rows, oof_part = (
            run_single_experiment(
                df=df,
                y_all=y_all,
                folds_all=folds_all,
                experiment=experiment,
            )
        )

        summary_rows.append(summary_record)
        all_fold_rows.extend(fold_rows)
        oof_frames.append(oof_part)

    # --------------------------------------------------------
    # Combine outputs
    # --------------------------------------------------------

    summary_df = pd.DataFrame(summary_rows)

    fold_metrics_df = pd.DataFrame(
        all_fold_rows
    )

    oof_df = pd.concat(
        oof_frames,
        ignore_index=True,
    )

    # --------------------------------------------------------
    # Validate output structure
    # --------------------------------------------------------

    expected_experiment_ids = [
        experiment[0]
        for experiment in PERSON_A_EXPERIMENTS
    ]

    if summary_df["exp_id"].tolist() != expected_experiment_ids:
        raise RuntimeError(
            "Experiment summary IDs do not match configuration."
        )

    if len(fold_metrics_df) != (
        len(PERSON_A_EXPERIMENTS) * N_SPLITS
    ):
        raise RuntimeError(
            "Unexpected number of fold metric records."
        )

    if len(oof_df) != (
        len(PERSON_A_EXPERIMENTS) * len(df)
    ):
        raise RuntimeError(
            "Unexpected number of OOF prediction rows."
        )

    required_oof_columns = [
        *KEY_COLUMNS,
        "exp_id",
        "owner",
        "model_name",
        "y_true",
        "y_prob",
        "y_pred",
    ]

    missing_oof_columns = [
        column
        for column in required_oof_columns
        if column not in oof_df.columns
    ]

    if missing_oof_columns:
        raise RuntimeError(
            f"Missing OOF columns: {missing_oof_columns}"
        )

    # --------------------------------------------------------
    # Save Person A outputs
    # --------------------------------------------------------

    if save_outputs:

        output_dir = get_output_directory(
            project_root
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        summary_path = (
            output_dir
            / "person_a_group_results.csv"
        )

        fold_metrics_path = (
            output_dir
            / "person_a_group_fold_metrics.csv"
        )

        oof_path = (
            output_dir
            / "person_a_group_oof.parquet"
        )

        manifest_path = (
            output_dir
            / "person_a_manifest.json"
        )

        summary_df.to_csv(
            summary_path,
            index=False,
        )

        fold_metrics_df.to_csv(
            fold_metrics_path,
            index=False,
        )

        oof_df.to_parquet(
            oof_path,
            index=False,
        )

        manifest = {
            "phase": "phase_1_groups",
            "owner": OWNER,
            "model_name": MODEL_NAME,
            "target_column": target_column,
            "experiments": [
                {
                    "exp_id": exp_id,
                    "type": exp_type,
                    "prefixes": list(prefixes),
                }
                for exp_id, exp_type, prefixes
                in PERSON_A_EXPERIMENTS
            ],
            "n_experiments": len(PERSON_A_EXPERIMENTS),
            "n_splits": N_SPLITS,
            "folds": list(unique_folds),
            "random_seed": RANDOM_SEED,
            "decision_threshold": DECISION_THRESHOLD,
            "feature_counts": EXPECTED_FEATURE_COUNTS,
            "n_features_total": sum(
                EXPECTED_FEATURE_COUNTS.values()
            ),
            "n_samples": len(df),
            "outputs": {
                "summary_csv": summary_path.name,
                "fold_metrics_csv": fold_metrics_path.name,
                "oof_parquet": oof_path.name,
            },
        }

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=4,
            ),
            encoding="utf-8",
        )

        print("\nPERSON A OUTPUTS SAVED")

        print(summary_path)
        print(fold_metrics_path)
        print(oof_path)
        print(manifest_path)

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("PERSON A PHASE 1 COMPLETED")
    print("=" * 70)

    print(
        summary_df[
            [
                "exp_id",
                "n_features",
                "macro_f1_mean",
                "macro_f1_std",
                "roc_auc_mean",
                "roc_auc_std",
                "pr_auc_mean",
                "pr_auc_std",
            ]
        ].to_string(index=False)
    )

    return summary_df


# ============================================================
# 12. SCRIPT ENTRY POINT
# ============================================================

def main() -> None:

    run_phase1_groups_person_a(
        features_df=None,
        save_outputs=True,
    )


if __name__ == "__main__":
    main()
