"""Stage 6 Phase 3 - Person B: SHAP-based selection and RFE.

Run from the Digital-Drug-Detection project root:
py stage_06_feature_selection_xgboost/03_selection/03b_phase3_selection_person_b.py

Selection is performed inside each outer training fold only. Outer-test rows
are never used for fitting, SHAP ranking, or selecting the feature count.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import RFECV
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")
EXPECTED_FEATURE_COUNT = 141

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

FEATURES_RELATIVE_PATH = Path("data/processed/features/features_merged.parquet")
PHASE2_DIR = Path(
    "outputs/stage_06_feature_selection_xgboost/phase_2_importance/person_b"
)
OUTPUT_DIR = Path(
    "outputs/stage_06_feature_selection_xgboost/phase_3_selection/person_b"
)
REQUIRED_COLUMNS = {
    "segment_path", "source_file_path", "group_id", "fold", "label"
}


def resolve_project_root(project_root=None) -> Path:
    if project_root is not None:
        root = Path(project_root).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Project root does not exist: {root}")
        return root

    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / FEATURES_RELATIVE_PATH).is_file():
            return parent

    cwd = Path.cwd().resolve()
    if (cwd / FEATURES_RELATIVE_PATH).is_file():
        return cwd

    raise FileNotFoundError(
        f"Cannot locate project root containing {FEATURES_RELATIVE_PATH}. "
        "Run from the project root or pass --project-root."
    )


def encode_labels(labels: pd.Series) -> np.ndarray:
    normalized = labels.astype(str).str.strip().str.upper()
    mapping = {"DD": 1, "NDD": 0, "1": 1, "0": 0}
    unknown = sorted(set(normalized.unique()) - set(mapping))
    if unknown:
        raise ValueError(f"Unknown labels {unknown}; expected DD/NDD or 1/0.")
    return normalized.map(mapping).astype(np.int8).to_numpy()


def validate_input(frame: pd.DataFrame) -> list[str]:
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    if frame[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required identity/label columns contain missing values.")

    features = [
        c for c in frame.columns
        if isinstance(c, str) and c.startswith(FEATURE_PREFIXES)
    ]
    if len(features) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} features, found {len(features)}."
        )
    non_numeric = [
        c for c in features if not pd.api.types.is_numeric_dtype(frame[c])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric features: {non_numeric}")
    if not np.isfinite(frame[features].to_numpy(dtype=float)).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")

    folds = set(pd.to_numeric(frame["fold"], errors="raise").astype(int).unique())
    if folds != set(range(N_SPLITS)):
        raise ValueError(f"Expected fold values 0..4, found {sorted(folds)}.")
    if (frame.groupby("group_id")["fold"].nunique() != 1).any():
        raise ValueError("A group_id appears in more than one outer fold.")
    if frame["segment_path"].duplicated().any():
        raise ValueError("Duplicate segment_path values found.")
    return features


def load_shap_ranking(root: Path, fold: int, feature_cols: list[str]) -> pd.DataFrame:
    path = root / PHASE2_DIR / f"importance_fold_{fold}_person_b.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Phase 2 output: {path}. Run Person B Phase 2 first."
        )

    data = pd.read_parquet(path)
    required = {"result_type", "feature", "mean_abs_shap", "fold"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    shap = data.loc[
        data["result_type"] == "shap_importance",
        ["feature", "mean_abs_shap", "fold"],
    ].copy()

    if len(shap) != EXPECTED_FEATURE_COUNT or shap["feature"].nunique() != EXPECTED_FEATURE_COUNT:
        raise ValueError(f"Fold {fold}: expected 141 unique SHAP feature rows.")
    if set(shap["feature"]) != set(feature_cols):
        raise ValueError("Phase 2 SHAP features do not match the input feature columns.")
    if set(pd.to_numeric(shap["fold"], errors="raise").astype(int)) != {fold}:
        raise ValueError(f"Phase 2 SHAP file has an unexpected fold value.")
    if not np.isfinite(shap["mean_abs_shap"].to_numpy(dtype=float)).all():
        raise ValueError("SHAP importance contains NaN or infinite values.")

    return shap.sort_values(
        "mean_abs_shap", ascending=False, kind="mergesort"
    ).reset_index(drop=True)


def select_fold(
    frame: pd.DataFrame,
    feature_cols: list[str],
    labels: np.ndarray,
    root: Path,
    fold: int,
) -> dict:
    train_mask = frame["fold"].astype(int).to_numpy() != fold
    test_mask = ~train_mask
    train_frame = frame.loc[train_mask].reset_index(drop=True)

    X_train = train_frame[feature_cols]
    y_train = labels[train_mask]
    groups = train_frame["group_id"].to_numpy()

    train_groups = set(groups)
    test_groups = set(frame.loc[test_mask, "group_id"].tolist())
    if train_groups.intersection(test_groups):
        raise ValueError(f"Fold {fold}: outer train/test group leakage detected.")
    if len(np.unique(y_train)) != 2:
        raise ValueError(f"Fold {fold}: training partition must contain both classes.")
    if len(np.unique(groups)) < N_SPLITS:
        raise ValueError(
            f"Fold {fold}: not enough distinct training groups for 5-fold GroupKFold."
        )

    # SHAP ranking was computed by Phase 2 using this same outer training fold.
    shap_ranking = load_shap_ranking(root, fold, feature_cols)

    # RFECV selects the feature count using inner GroupKFold on outer training only.
    selector = RFECV(
        estimator=XGBClassifier(**XGBOOST_PARAMS),
        step=0.1,
        min_features_to_select=1,
        cv=GroupKFold(n_splits=N_SPLITS),
        scoring="balanced_accuracy",
        n_jobs=1,
    )
    selector.fit(X_train, y_train, groups=groups)

    rfe_features = [
        name for name, keep in zip(feature_cols, selector.support_) if keep
    ]
    selected_count = len(rfe_features)
    if selected_count == 0:
        raise RuntimeError(f"Fold {fold}: RFECV selected zero features.")

    # SHAP-based selection uses the same selected-feature count as RFECV.
    shap_selected = (
        shap_ranking.head(selected_count)["feature"].astype(str).tolist()
    )
    cv_scores = selector.cv_results_.get("mean_test_score", [])
    best_cv_score = float(np.max(cv_scores)) if len(cv_scores) else None

    return {
        "fold": int(fold),
        "owner": "person_b",
        "methods": ["shap_based_selection", "rfe"],
        "selection_partition": "outer_training_only",
        "inner_cv": {
            "method": "GroupKFold",
            "n_splits": N_SPLITS,
            "scoring": "balanced_accuracy",
            "rfe_step": 0.1,
            "min_features_to_select": 1,
        },
        "train_sample_count": int(train_mask.sum()),
        "outer_test_sample_count": int(test_mask.sum()),
        "train_group_count": int(len(train_groups)),
        "outer_test_group_count": int(len(test_groups)),
        "feature_count_before_selection": int(len(feature_cols)),
        "selected_feature_count": int(selected_count),
        "rfecv_best_inner_cv_balanced_accuracy": best_cv_score,
        "shap_based_selection": {
            "ranking_source": "phase_2_person_b_mean_abs_shap",
            "selected_features": shap_selected,
            "ranking": [
                {
                    "feature": str(row.feature),
                    "mean_abs_shap": float(row.mean_abs_shap),
                }
                for row in shap_ranking.itertuples(index=False)
            ],
        },
        "rfe_selection": {
            "estimator": "XGBClassifier",
            "selected_features": rfe_features,
        },
    }


def run_phase3_selection_person_b(project_root=None) -> list[Path]:
    root = resolve_project_root(project_root)
    input_path = root / FEATURES_RELATIVE_PATH
    if not input_path.is_file():
        raise FileNotFoundError(f"Stage 6 feature file not found: {input_path}")

    frame = pd.read_parquet(input_path)
    feature_cols = validate_input(frame)
    labels = encode_labels(frame["label"])

    output_dir = root / OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    for fold in range(N_SPLITS):
        print(f"\n[Person B] Phase 3 - Fold {fold}/{N_SPLITS - 1}")
        result = select_fold(frame, feature_cols, labels, root, fold)
        output_path = output_dir / f"selection_fold_{fold}_person_b.json"

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(result, file, indent=4, ensure_ascii=False)

        saved.append(output_path)
        print(f"  SHAP-selected features: {len(result['shap_based_selection']['selected_features'])}")
        print(f"  RFE-selected features: {len(result['rfe_selection']['selected_features'])}")
        print(f"  Saved: {output_path}")

    print("\nPhase 3 Person B completed.")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 6 Phase 3 - Person B: SHAP selection and RFE."
    )
    parser.add_argument(
        "--project-root",
        default=None,
        help="Optional project root containing the Stage 6 input data.",
    )
    args = parser.parse_args()
    run_phase3_selection_person_b(args.project_root)


if __name__ == "__main__":
    main()
