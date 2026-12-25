
"""Stage 6 - Phase 2: XGBoost SHAP importance and feature redundancy.

Person B responsibilities only:
- Fit the Stage 5 baseline XGBoost model on each fold's TRAINING rows.
- Calculate mean absolute and mean signed SHAP contributions on TRAINING rows.
- Calculate pairwise Pearson correlations between features on TRAINING rows.
- Save one Person-B intermediate Parquet file per fold.

No outer-test rows are used for fitting, SHAP explanation, or correlation analysis.
Person A's files and the shared merge script are not modified.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBClassifier


# Shared project constants
N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")
EXPECTED_FEATURE_COUNT = 141
MODEL_NAME = "xgboost"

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

FEATURES_RELATIVE_PATH = Path(
    "data/processed/features/features_merged.parquet"
)

OUTPUT_RELATIVE_DIR = Path(
    "outputs/stage_06_feature_selection_xgboost/phase_2_importance/person_b"
)

REQUIRED_COLUMNS = {
    "segment_path",
    "source_file_path",
    "group_id",
    "fold",
    "label",
}


def resolve_project_root(project_root=None):
    """Resolve project root without machine-specific hardcoded paths."""

    if project_root is not None:
        root = Path(project_root).expanduser().resolve()

        if not root.is_dir():
            raise NotADirectoryError(
                f"Project root does not exist: {root}"
            )

        return root

    here = Path(__file__).resolve()

    for parent in (here.parent, *here.parents):
        if (parent / FEATURES_RELATIVE_PATH).is_file():
            return parent

    cwd = Path.cwd().resolve()

    if (cwd / FEATURES_RELATIVE_PATH).is_file():
        return cwd

    raise FileNotFoundError(
        "Could not locate project root. Expected "
        f"'{FEATURES_RELATIVE_PATH}' under the project root. "
        "Run this script from the project root or pass --project-root."
    )


def encode_labels(labels: pd.Series) -> np.ndarray:

    normalized = labels.astype(str).str.strip().str.upper()

    mapping = {
        "DD": 1,
        "NDD": 0,
        "1": 1,
        "0": 0,
    }

    unknown = sorted(set(normalized.unique()) - set(mapping))

    if unknown:
        raise ValueError(
            f"Unknown label values: {unknown}. "
            "Expected DD/NDD or 1/0."
        )

    return normalized.map(mapping).astype(np.int8).to_numpy()


def validate_input(frame: pd.DataFrame) -> list[str]:

    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))

    if missing:
        raise ValueError(
            f"Input is missing required columns: {missing}"
        )

    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(
            "Required identity/label columns contain missing values."
        )

    folds = pd.to_numeric(
        frame["fold"],
        errors="raise"
    ).astype(int)

    observed_folds = sorted(folds.unique().tolist())

    if observed_folds != list(range(N_SPLITS)):
        raise ValueError(
            f"Expected fold values 0..{N_SPLITS - 1}; "
            f"found {observed_folds}."
        )

    group_fold_counts = (
        frame.assign(_fold=folds)
        .groupby("group_id")["_fold"]
        .nunique()
    )

    if (group_fold_counts != 1).any():
        raise ValueError(
            "At least one group_id appears in more than one fold."
        )

    if frame["segment_path"].astype(str).duplicated().any():
        raise ValueError(
            "segment_path contains duplicates."
        )

    feature_cols = [
        col
        for col in frame.columns
        if col.startswith(FEATURE_PREFIXES)
        and pd.api.types.is_numeric_dtype(frame[col])
    ]

    if len(feature_cols) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} numeric features "
            f"with prefixes {FEATURE_PREFIXES}; "
            f"found {len(feature_cols)}."
        )

    X = frame[feature_cols].replace(
        [np.inf, -np.inf],
        np.nan
    )

    if X.isna().any().any():
        bad_count = int(X.isna().sum().sum())

        raise ValueError(
            f"Feature matrix contains {bad_count} NaN/Inf values."
        )

    return feature_cols


def build_fold_importance(
    frame: pd.DataFrame,
    feature_cols: list[str],
    labels: np.ndarray,
    fold: int,
) -> pd.DataFrame:

    """Fit and explain using only the current fold's training partition."""

    fold_values = (
        pd.to_numeric(frame["fold"], errors="raise")
        .astype(int)
        .to_numpy()
    )

    train_mask = fold_values != fold
    test_mask = fold_values == fold

    train_groups = set(
        frame.loc[train_mask, "group_id"].astype(str)
    )

    test_groups = set(
        frame.loc[test_mask, "group_id"].astype(str)
    )

    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise ValueError(
            f"Fold {fold}: group leakage detected "
            f"({len(overlap)} groups)."
        )

    X_all = frame[feature_cols].astype(np.float32)

    X_train = X_all.loc[train_mask]
    y_train = labels[train_mask]

    if len(np.unique(y_train)) != 2:
        raise ValueError(
            f"Fold {fold}: training partition must contain DD and NDD."
        )

    model = XGBClassifier(**XGBOOST_PARAMS)

    model.fit(X_train, y_train)

    # TreeSHAP contributions using training rows only.
    import xgboost as xgb

    dtrain = xgb.DMatrix(
        X_train,
        feature_names=feature_cols
    )

    contributions = model.get_booster().predict(
        dtrain,
        pred_contribs=True
    )

    shap_matrix = np.asarray(contributions)[:, :-1]

    if shap_matrix.shape != (
        len(X_train),
        len(feature_cols)
    ):
        raise RuntimeError(
            f"Fold {fold}: unexpected SHAP shape "
            f"{shap_matrix.shape}; expected "
            f"{(len(X_train), len(feature_cols))}."
        )

    mean_abs_shap = np.mean(
        np.abs(shap_matrix),
        axis=0
    )

    mean_signed_shap = np.mean(
        shap_matrix,
        axis=0
    )

    common = {
        "model_name": MODEL_NAME,
        "fold": int(fold),
        "train_sample_count": int(len(X_train)),
        "test_sample_count": int(test_mask.sum()),
        "analysis_partition": "training_only",
    }

    rows = []

    # SHAP importance rows
    for index, feature in enumerate(feature_cols):

        rows.append({
            **common,
            "result_type": "shap_importance",
            "feature": feature,
            "related_feature": None,
            "mean_abs_shap": float(
                mean_abs_shap[index]
            ),
            "mean_signed_shap": float(
                mean_signed_shap[index]
            ),
            "pearson_correlation": np.nan,
            "abs_pearson_correlation": np.nan,
        })

    # Pairwise Pearson correlation
    correlation = X_train.corr(method="pearson")

    for i, feature_a in enumerate(feature_cols):

        for j in range(i + 1, len(feature_cols)):

            feature_b = feature_cols[j]

            corr_value = correlation.iat[i, j]

            corr_value = (
                float(corr_value)
                if pd.notna(corr_value)
                else np.nan
            )

            rows.append({
                **common,
                "result_type": "feature_correlation",
                "feature": feature_a,
                "related_feature": feature_b,
                "mean_abs_shap": np.nan,
                "mean_signed_shap": np.nan,
                "pearson_correlation": corr_value,
                "abs_pearson_correlation": (
                    abs(corr_value)
                    if np.isfinite(corr_value)
                    else np.nan
                ),
            })

    result = pd.DataFrame(rows)

    result["feature_count"] = len(feature_cols)

    return result


def run_phase2_importance_person_b(
    project_root=None,
) -> list[Path]:

    root = resolve_project_root(project_root)

    input_path = root / FEATURES_RELATIVE_PATH

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Stage 6 feature file not found: {input_path}"
        )

    frame = pd.read_parquet(input_path)

    feature_cols = validate_input(frame)

    labels = encode_labels(frame["label"])

    output_dir = root / OUTPUT_RELATIVE_DIR

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    saved_paths = []

    for fold in range(N_SPLITS):

        print(
            f"\n[Person B] Phase 2 - "
            f"Fold {fold}/{N_SPLITS - 1}"
        )

        fold_result = build_fold_importance(
            frame,
            feature_cols,
            labels,
            fold
        )

        output_path = (
            output_dir /
            f"importance_fold_{fold}_person_b.parquet"
        )

        fold_result.to_parquet(
            output_path,
            index=False
        )

        saved_paths.append(output_path)

        shap_rows = int(
            (fold_result["result_type"] == "shap_importance").sum()
        )

        correlation_rows = int(
            (fold_result["result_type"] == "feature_correlation").sum()
        )

        print(f"  SHAP feature rows: {shap_rows}")

        print(
            f"  Feature-pair correlation rows: "
            f"{correlation_rows}"
        )

        print(f"  Saved: {output_path}")

    print("\nPhase 2 Person B completed.")

    return saved_paths


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Stage 6 Phase 2 - Person B: "
            "SHAP and feature redundancy."
        )
    )

    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help=(
            "Optional project root containing "
            "data/processed/features/features_merged.parquet."
        ),
    )

    args = parser.parse_args()

    run_phase2_importance_person_b(
        args.project_root
    )


if __name__ == "__main__":
    main()
