from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

try:
    import shap  # type: ignore
except ImportError:  # pragma: no cover
    shap = None

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")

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
    "tree_method": "hist",
    "eval_metric": "logloss",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}


def resolve_project_root(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        root = Path(project_root).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"PROJECT_ROOT does not exist: {root}")
        return root

    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "outputs" / "stage_06_feature_selection_xgboost").is_dir():
            return candidate
    return Path(__file__).resolve().parents[2]


def _resolve_features_path(root: Path) -> Path:
    candidates = [
        root / "data" / "processed" / "features" / "features_merged.parquet",
        root / "outputs" / "stage_06_feature_selection_xgboost" / "00_verify" / "features_merged.parquet",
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
        return series.to_numpy(dtype=int)
    normalized = series.astype(str).str.strip().str.upper()
    return (normalized == POSITIVE_LABEL.upper()).astype(int).to_numpy()


def _get_feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]
    if not cols:
        raise ValueError(
            f"No feature columns found matching prefixes {FEATURE_PREFIXES}."
        )
    return cols


def _build_folds(df: pd.DataFrame) -> np.ndarray:
    if "fold" in df.columns:
        folds = pd.to_numeric(df["fold"], errors="raise").to_numpy(dtype=int)
        unique_folds = set(np.unique(folds))
        if unique_folds == set(range(N_SPLITS)):
            return folds

    if "group_id" not in df.columns:
        raise KeyError("Missing 'fold' and 'group_id' columns to construct CV splits.")

    y = _encode_binary_target(df["y_true"]) if "y_true" in df.columns else _encode_binary_target(df["label"])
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


def _compute_shap_mean_abs(
    model: XGBClassifier,
    x_val: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[np.ndarray, str]:
    if shap is None:
        return np.full(len(feature_cols), np.nan, dtype=float), "unavailable_shap_not_installed"

    sample = x_val
    if len(sample) > 2000:
        sample = sample.sample(n=2000, random_state=RANDOM_SEED)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    return np.mean(np.abs(arr), axis=0), "shap_tree_explainer"


def _compute_redundancy_metrics(
    x_train: pd.DataFrame,
    feature_cols: list[str],
    corr_threshold: float = 0.90,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    corr = x_train[feature_cols].corr(method="spearman").abs().fillna(0.0)
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    max_corr = []
    redundant_counts = []
    high_corr_pairs: list[dict[str, Any]] = []

    for i, col in enumerate(feature_cols):
        row_vals = corr.iloc[i].drop(labels=[col], errors="ignore")
        max_val = float(row_vals.max()) if len(row_vals) else 0.0
        max_corr.append(max_val)

        peers = row_vals[row_vals >= corr_threshold]
        redundant_counts.append(int(len(peers)))

        for peer_col, val in upper[col].dropna().items():
            if float(val) >= corr_threshold:
                high_corr_pairs.append(
                    {
                        "feature_a": col,
                        "feature_b": peer_col,
                        "abs_spearman_corr": round(float(val), 6),
                    }
                )

    redundancy_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "max_abs_spearman_corr": max_corr,
            "redundant_peer_count": redundant_counts,
        }
    )
    summary = {
        "corr_threshold": corr_threshold,
        "high_corr_pair_count": len(high_corr_pairs),
        "top_high_corr_pairs": sorted(
            high_corr_pairs, key=lambda item: item["abs_spearman_corr"], reverse=True
        )[:50],
    }
    return redundancy_df, summary


def run_phase2_importance_person_a(
    project_root: str | Path | None = None,
    save_outputs: bool = True,
) -> dict[int, pd.DataFrame]:
    t_start = time.perf_counter()
    root = resolve_project_root(project_root)
    features_path = _resolve_features_path(root)
    print(f"[Phase 2 - person_a] Loading features from: {features_path}", flush=True)

    df = pd.read_parquet(features_path)
    target_col = "y_true" if "y_true" in df.columns else "label"
    if target_col not in df.columns:
        raise KeyError("Missing target column ('y_true' or 'label') in features_merged.parquet.")

    feature_cols = _get_feature_columns(df)
    folds = _build_folds(df)
    y_all = _encode_binary_target(df[target_col])
    print(f"[Phase 2 - person_a] Rows={len(df)} | Features={len(feature_cols)} | Folds={N_SPLITS}", flush=True)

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
    redundancy_summary_by_fold: dict[str, Any] = {}
    shap_method_used = "unknown"

    for fold_k in range(N_SPLITS):
        t_fold = time.perf_counter()
        val_mask = folds == fold_k
        train_mask = ~val_mask

        # Strict fold isolation: outer validation fold is never used for fitting or selection.
        if "group_id" in df.columns:
            train_groups = set(df.loc[train_mask, "group_id"].astype(str))
            val_groups = set(df.loc[val_mask, "group_id"].astype(str))
            overlap = train_groups & val_groups
            if overlap:
                raise ValueError(
                    f"Group leakage detected in fold {fold_k}: {sorted(overlap)[:5]}"
                )

        x_train = df.loc[train_mask, feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        y_train = y_all[train_mask]
        x_val = df.loc[val_mask, feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        y_val = y_all[val_mask]

        print(f"[Fold {fold_k + 1}/{N_SPLITS}] Training XGBoost...", flush=True)
        model = XGBClassifier(**XGBOOST_BASE_PARAMS)
        model.fit(x_train, y_train)

        print(f"[Fold {fold_k + 1}/{N_SPLITS}] Computing Gain & SHAP...", flush=True)
        gain_scores = _compute_gain_importance(model, feature_cols)
        shap_scores, shap_method_used = _compute_shap_mean_abs(model, x_val, feature_cols)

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

        print(f"[Fold {fold_k + 1}/{N_SPLITS}] Computing Redundancy & saving...", flush=True)
        redundancy_df, red_summary = _compute_redundancy_metrics(x_train, feature_cols)
        redundancy_summary_by_fold[f"fold_{fold_k}"] = red_summary

        fold_df = pd.DataFrame(
            {
                "fold": fold_k,
                "owner": "person_a",
                "model_name": "xgboost",
                "feature": feature_cols,
                "feature_prefix": [col.split("_", 1)[0] + "_" for col in feature_cols],
                "gain_importance": gain_scores,
                "shap_mean_abs": shap_scores,
                "perm_importance_mean": perm_mean,
                "perm_importance_std": perm_std,
            }
        )
        fold_df["gain_rank"] = fold_df["gain_importance"].rank(ascending=False, method="min").astype(int)
        fold_df["shap_rank"] = fold_df["shap_mean_abs"].rank(ascending=False, method="min").astype(int, errors="ignore")
        fold_df["perm_rank"] = fold_df["perm_importance_mean"].rank(ascending=False, method="min").astype(int)

        fold_df = fold_df.merge(redundancy_df, on="feature", how="left")
        fold_tables[fold_k] = fold_df

        if save_outputs:
            fold_path = out_dir / f"importance_person_a_fold_{fold_k}.parquet"
            fold_df.to_parquet(fold_path, index=False)

        elapsed_fold = time.perf_counter() - t_fold
        elapsed_total = time.perf_counter() - t_start
        print(
            f"[Fold {fold_k + 1}/{N_SPLITS}] Done in {elapsed_fold:.1f}s "
            f"(elapsed: {elapsed_total:.1f}s, shap={shap_method_used})",
            flush=True,
        )

    if save_outputs:
        manifest: dict[str, Any] = {
            "phase": "phase_2_importance",
            "owner": "person_a",
            "function": "run_phase2_importance_person_a",
            "n_splits": N_SPLITS,
            "random_seed": RANDOM_SEED,
            "positive_label": POSITIVE_LABEL,
            "decision_threshold": DECISION_THRESHOLD,
            "feature_prefixes": list(FEATURE_PREFIXES),
            "schema_keys_reference": list(REQUIRED_SCHEMA_KEYS),
            "n_features": len(feature_cols),
            "shap_method": shap_method_used,
            "xgboost_base_params": XGBOOST_BASE_PARAMS,
            "source_features_file": str(features_path.relative_to(root)),
            "redundancy_by_fold": redundancy_summary_by_fold,
        }
        (out_dir / "phase2_person_a_manifest.json").write_text(
            json.dumps(manifest, indent=4), encoding="utf-8"
        )
        print(f"[Phase 2 - person_a] Manifest saved to: {out_dir / 'phase2_person_a_manifest.json'}", flush=True)

    return fold_tables


def main() -> None:
    tables = run_phase2_importance_person_a(save_outputs=True)
    for fold_k, df in sorted(tables.items()):
        top_feat = df.sort_values("gain_importance", ascending=False).iloc[0]["feature"]
        print(f"Fold {fold_k}: {len(df)} features | top gain={top_feat}")


if __name__ == "__main__":
    main()