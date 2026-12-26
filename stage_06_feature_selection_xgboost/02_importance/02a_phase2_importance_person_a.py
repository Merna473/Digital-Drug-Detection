from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")
EXPECTED_FEATURE_COUNT = 141
MODEL_NAME = "xgboost"

REQUIRED_SCHEMA_KEYS = (
    "segment_path",
    "fold",
    "group_id",
    "source_file_path",
    "model_name",
    "y_pred",
    "y_prob",
    "y_true",
)

XGBOOST_BASE_PARAMS: dict[str, Any] = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "tree_method": "hist",
    "eval_metric": "logloss",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}

FEATURES_RELATIVE_PATH = Path("data/processed/features/features_merged.parquet")


def resolve_project_root(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        root = Path(project_root).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"PROJECT_ROOT does not exist: {root}")
        return root

    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / FEATURES_RELATIVE_PATH).is_file() or (
            candidate / "outputs" / "stage_06_feature_selection_xgboost"
        ).is_dir():
            return candidate

    cwd = Path.cwd().resolve()
    if (cwd / FEATURES_RELATIVE_PATH).is_file():
        return cwd

    raise FileNotFoundError(
        "Could not locate project root. Pass --project-root explicitly."
    )


def _resolve_features_path(root: Path) -> Path:
    candidates = [
        root / FEATURES_RELATIVE_PATH,
        root
        / "outputs"
        / "stage_06_feature_selection_xgboost"
        / "00_verify"
        / "features_merged.parquet",
        root / "outputs" / "stage_06_feature_selection_xgboost" / "features_merged.parquet",
        root / "data" / "features_merged.parquet",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Could not locate features_merged.parquet under expected project paths."
    )


def _encode_binary_target(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="raise").to_numpy(dtype=int)
        if not set(np.unique(vals)).issubset({0, 1}):
            raise ValueError(f"Unexpected numeric target values: {np.unique(vals)}")
        return vals

    normalized = series.astype(str).str.strip().str.upper()
    mapping = {"DD": 1, "NDD": 0, "1": 1, "0": 0}
    unknown = sorted(set(normalized.unique()) - set(mapping))
    if unknown:
        raise ValueError(f"Unknown target labels: {unknown}. Expected DD/NDD or 1/0.")
    return normalized.map(mapping).astype(int).to_numpy()


def _get_feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [
        c
        for c in df.columns
        if c.startswith(FEATURE_PREFIXES) and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not cols:
        raise ValueError(
            f"No numeric feature columns found matching prefixes {FEATURE_PREFIXES}."
        )
    if len(cols) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_COUNT} numeric features with prefixes {FEATURE_PREFIXES}; "
            f"found {len(cols)}."
        )
    return cols


def _validate_input_schema(df: pd.DataFrame, target_col: str, feature_cols: list[str]) -> None:
    required_id_cols = {"segment_path", "source_file_path", "group_id", "fold", target_col}
    missing = sorted(required_id_cols - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[list(required_id_cols)].isna().any().any():
        raise ValueError("Required identity/target columns contain missing values.")

    if df["segment_path"].astype(str).duplicated().any():
        raise ValueError("segment_path contains duplicates.")

    folds = pd.to_numeric(df["fold"], errors="raise").astype(int)
    observed_folds = sorted(folds.unique().tolist())
    if observed_folds != list(range(N_SPLITS)):
        raise ValueError(f"Expected fold values 0..{N_SPLITS - 1}; found {observed_folds}.")

    group_fold_counts = df.assign(_fold=folds).groupby("group_id")["_fold"].nunique()
    if (group_fold_counts != 1).any():
        raise ValueError("At least one group_id appears in more than one fold.")

    x_clean = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    bad_count = int(x_clean.isna().sum().sum())
    if bad_count > 0:
        raise ValueError(f"Feature matrix contains {bad_count} NaN/Inf values.")


def _build_folds(df: pd.DataFrame, target_col: str) -> np.ndarray:
    if "fold" in df.columns:
        folds = pd.to_numeric(df["fold"], errors="raise").to_numpy(dtype=int)
        if set(np.unique(folds)) == set(range(N_SPLITS)):
            return folds

    y = _encode_binary_target(df[target_col])
    groups = df["group_id"].astype(str).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_SEED)
    folds = np.full(len(df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(splitter.split(df, y, groups)):
        folds[val_idx] = fold_idx
    return folds


def _compute_gain_importance(model: XGBClassifier, feature_cols: list[str]) -> np.ndarray:
    booster = model.get_booster()
    raw_scores = booster.get_score(importance_type="gain")
    gains = np.zeros(len(feature_cols), dtype=float)
    for idx, col in enumerate(feature_cols):
        gains[idx] = float(raw_scores.get(col, raw_scores.get(f"f{idx}", 0.0)))
    return gains


def _rank_desc_int(series: pd.Series) -> pd.Series:
    return series.rank(ascending=False, method="min").astype(int)


def run_phase2_importance_person_a(
    project_root: str | Path | None = None,
    save_outputs: bool = True,
) -> dict[int, pd.DataFrame]:
    t_start = time.perf_counter()
    root = resolve_project_root(project_root)
    features_path = _resolve_features_path(root)
    print(f"[Phase 2 - person_a] Loading features from: {features_path}", flush=True)

    df = pd.read_parquet(features_path)
    target_col = "label" if "label" in df.columns else "y_true"
    if target_col not in df.columns:
        raise KeyError("Missing target column ('label' or 'y_true') in features_merged.parquet.")

    feature_cols = _get_feature_columns(df)
    _validate_input_schema(df, target_col=target_col, feature_cols=feature_cols)

    folds = _build_folds(df, target_col=target_col)
    y_all = _encode_binary_target(df[target_col])
    print(
        f"[Phase 2 - person_a] Rows={len(df)} | Features={len(feature_cols)} | Folds={N_SPLITS}",
        flush=True,
    )

    out_dir = (
        root
        / "outputs"
        / "stage_06_feature_selection_xgboost"
        / "phase_2_importance"
        / "person_a"
    )
    if save_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)

    fold_tables: dict[int, pd.DataFrame] = {}

    for fold_k in range(N_SPLITS):
        t_fold = time.perf_counter()
        val_mask = folds == fold_k
        train_mask = ~val_mask

        # Strict fold isolation: outer validation fold is only used for permutation scoring.
        train_groups = set(df.loc[train_mask, "group_id"].astype(str))
        val_groups = set(df.loc[val_mask, "group_id"].astype(str))
        overlap = train_groups & val_groups
        if overlap:
            raise ValueError(f"Group leakage detected in fold {fold_k}: {sorted(overlap)[:5]}")

        x_train = df.loc[train_mask, feature_cols].astype(np.float32)
        y_train = y_all[train_mask]
        x_val = df.loc[val_mask, feature_cols].astype(np.float32)
        y_val = y_all[val_mask]

        if len(np.unique(y_train)) != 2:
            raise ValueError(f"Fold {fold_k}: training partition must contain both classes.")

        print(f"[Fold {fold_k + 1}/{N_SPLITS}] Training XGBoost...", flush=True)
        model = XGBClassifier(**XGBOOST_BASE_PARAMS)
        model.fit(x_train, y_train)

        print(f"[Fold {fold_k + 1}/{N_SPLITS}] Computing Gain Importance...", flush=True)
        gain_scores = _compute_gain_importance(model, feature_cols)

        print(f"[Fold {fold_k + 1}/{N_SPLITS}] Computing Permutation Importance...", flush=True)
        perm = permutation_importance(
            estimator=model,
            X=x_val,
            y=y_val,
            scoring="f1_macro",
            n_repeats=5,
            random_state=RANDOM_SEED + fold_k,
            n_jobs=-1,
        )
        perm_mean = np.asarray(perm.importances_mean, dtype=float)
        perm_std = np.asarray(perm.importances_std, dtype=float)

        fold_df = pd.DataFrame(
            {
                "fold": int(fold_k),
                "model_name": MODEL_NAME,
                "feature": feature_cols,
                "gain_importance": gain_scores,
                "permutation_importance_mean": perm_mean,
                "permutation_importance_std": perm_std,
                "train_sample_count": int(train_mask.sum()),
                "val_sample_count": int(val_mask.sum()),
            }
        )
        fold_df["gain_rank"] = _rank_desc_int(fold_df["gain_importance"])
        fold_df["permutation_rank"] = _rank_desc_int(fold_df["permutation_importance_mean"])

        fold_tables[fold_k] = fold_df

        if save_outputs:
            fold_path = out_dir / f"importance_person_a_fold_{fold_k}.parquet"
            fold_df.to_parquet(fold_path, index=False)

        elapsed_fold = time.perf_counter() - t_fold
        elapsed_total = time.perf_counter() - t_start
        print(
            f"[Fold {fold_k + 1}/{N_SPLITS}] Done in {elapsed_fold:.1f}s "
            f"(elapsed: {elapsed_total:.1f}s)",
            flush=True,
        )

    if save_outputs:
        try:
            rel_features = str(features_path.relative_to(root))
        except ValueError:
            rel_features = str(features_path)

        manifest: dict[str, Any] = {
            "phase": "phase_2_importance",
            "owner": "person_a",
            "role_scope": ["xgboost_gain_importance", "permutation_importance"],
            "function": "run_phase2_importance_person_a",
            "n_splits": N_SPLITS,
            "random_seed": RANDOM_SEED,
            "positive_label": POSITIVE_LABEL,
            "decision_threshold": DECISION_THRESHOLD,
            "feature_prefixes": list(FEATURE_PREFIXES),
            "expected_feature_count": EXPECTED_FEATURE_COUNT,
            "schema_keys_reference": list(REQUIRED_SCHEMA_KEYS),
            "n_features": len(feature_cols),
            "permutation_scoring": "f1_macro",
            "permutation_n_repeats": 5,
            "xgboost_base_params": XGBOOST_BASE_PARAMS,
            "source_features_file": rel_features,
        }
        manifest_path = out_dir / "phase2_person_a_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=4), encoding="utf-8")
        print(f"[Phase 2 - person_a] Manifest saved to: {manifest_path}", flush=True)

    return fold_tables


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 6 Phase 2 - Person A: Gain and Permutation importance."
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Optional project root containing data/processed/features/features_merged.parquet.",
    )
    args = parser.parse_args()

    tables = run_phase2_importance_person_a(project_root=args.project_root, save_outputs=True)
    for fold_k, df in sorted(tables.items()):
        top_feat = df.sort_values("gain_importance", ascending=False).iloc[0]["feature"]
        print(f"Fold {fold_k}: {len(df)} features | top gain={top_feat}")


if __name__ == "__main__":
    main()
