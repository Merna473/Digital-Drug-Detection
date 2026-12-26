from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")
EXPECTED_FEATURE_COUNT = 141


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
    return Path.cwd().resolve()


def _load_person_a_fold(phase2_dir: Path, fold_k: int) -> pd.DataFrame:
    candidates = [
        phase2_dir / "person_a" / f"importance_person_a_fold_{fold_k}.parquet",
        phase2_dir / "person_a" / f"importance_fold_{fold_k}_person_a.parquet",
    ]
    for path in candidates:
        if path.is_file():
            return pd.read_parquet(path)
    raise FileNotFoundError(f"Missing Person A importance file for fold {fold_k}.")


def _load_person_b_fold(phase2_dir: Path, fold_k: int) -> pd.DataFrame:
    candidates = [
        phase2_dir / "person_b" / f"importance_fold_{fold_k}_person_b.parquet",
        phase2_dir / "person_b" / f"importance_person_b_fold_{fold_k}.parquet",
    ]
    for path in candidates:
        if path.is_file():
            return pd.read_parquet(path)
    raise FileNotFoundError(f"Missing Person B importance file for fold {fold_k}.")


def merge_phase2_importance_folds(
    project_root: str | Path | None = None,
    save_pearson_pairs: bool = True,
) -> dict[int, pd.DataFrame]:
    root = resolve_project_root(project_root)
    phase2_dir = root / "outputs" / "stage_06_feature_selection_xgboost" / "phase_2_importance"
    pairs_dir = phase2_dir / "pearson_pairs"
    if save_pearson_pairs:
        pairs_dir.mkdir(parents=True, exist_ok=True)

    a_manifest_path = phase2_dir / "person_a" / "phase2_person_a_manifest.json"
    a_manifest: dict[str, Any] = {}
    if a_manifest_path.is_file():
        a_manifest = json.loads(a_manifest_path.read_text(encoding="utf-8"))

    merged_folds: dict[int, pd.DataFrame] = {}
    fold_audit: dict[str, Any] = {}

    for fold_k in range(N_SPLITS):
        df_a = _load_person_a_fold(phase2_dir, fold_k).copy()
        df_b = _load_person_b_fold(phase2_dir, fold_k).copy()

        if "result_type" not in df_b.columns:
            raise KeyError(f"Fold {fold_k}: Person B file missing 'result_type' column.")

        b_shap = df_b[df_b["result_type"] == "shap_importance"].copy()
        b_corr = df_b[df_b["result_type"] == "feature_correlation"].copy()

        if len(b_shap) != len(df_a):
            raise ValueError(
                f"Fold {fold_k}: row mismatch between Person A ({len(df_a)}) "
                f"and Person B SHAP rows ({len(b_shap)})."
            )

        b_shap = b_shap.rename(
            columns={
                "mean_abs_shap": "person_b_mean_abs_shap",
                "mean_signed_shap": "person_b_mean_signed_shap",
                "train_sample_count": "person_b_train_samples",
                "test_sample_count": "person_b_test_samples",
            }
        )
        b_keep_cols = [
            c
            for c in [
                "feature",
                "person_b_mean_abs_shap",
                "person_b_mean_signed_shap",
                "person_b_train_samples",
                "person_b_test_samples",
            ]
            if c in b_shap.columns
        ]
        b_shap = b_shap[b_keep_cols].drop_duplicates(subset=["feature"])

        merged = df_a.merge(b_shap, on="feature", how="left", validate="one_to_one")
        merged["fold"] = fold_k
        if "feature_prefix" not in merged.columns:
            merged["feature_prefix"] = merged["feature"].astype(str).str.split("_", n=1).str[0] + "_"

        if "person_b_mean_abs_shap" in merged.columns:
            merged["person_b_shap_rank"] = (
                merged["person_b_mean_abs_shap"].rank(ascending=False, method="min").astype(int)
            )
            if "shap_mean_abs" in merged.columns:
                merged["shap_abs_diff_a_minus_b"] = (
                    merged["shap_mean_abs"] - merged["person_b_mean_abs_shap"]
                )

        # Normalize key importance columns expected downstream while preserving A's columns
        if "shap_mean_abs" not in merged.columns and "person_b_mean_abs_shap" in merged.columns:
            merged["shap_mean_abs"] = merged["person_b_mean_abs_shap"]

        # Basic integrity checks
        if merged["feature"].isna().any() or merged["feature"].duplicated().any():
            raise ValueError(f"Fold {fold_k}: invalid or duplicate feature keys after merge.")

        nan_counts = merged.isna().sum()
        non_zero_nans = {k: int(v) for k, v in nan_counts.items() if int(v) > 0}

        # Save canonical fold output directly under phase_2_importance/
        canonical_path = phase2_dir / f"importance_fold_{fold_k}.parquet"
        merged.to_parquet(canonical_path, index=False)

        if save_pearson_pairs and len(b_corr) > 0:
            pairs_path = pairs_dir / f"pearson_pairs_fold_{fold_k}.parquet"
            b_corr.to_parquet(pairs_path, index=False)

        # Rank agreement audit (Spearman between A's train SHAP and B's train SHAP)
        rank_corr = np.nan
        if "shap_mean_abs" in merged.columns and "person_b_mean_abs_shap" in merged.columns:
            if merged["shap_mean_abs"].notna().all() and merged["person_b_mean_abs_shap"].notna().all():
                rank_corr = float(
                    merged["shap_mean_abs"].corr(merged["person_b_mean_abs_shap"], method="spearman")
                )

        fold_audit[f"fold_{fold_k}"] = {
            "rows": int(len(merged)),
            "expected_features": EXPECTED_FEATURE_COUNT,
            "pearson_pairs_rows": int(len(b_corr)),
            "shap_spearman_rank_corr_a_vs_b": rank_corr,
            "non_zero_nan_columns": non_zero_nans,
        }
        merged_folds[fold_k] = merged

    manifest = {
        "phase": "phase_2_importance",
        "step": "merge",
        "function": "merge_phase2_importance_folds",
        "n_splits": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "positive_label": POSITIVE_LABEL,
        "decision_threshold": DECISION_THRESHOLD,
        "feature_prefixes": list(FEATURE_PREFIXES),
        "expected_feature_count": EXPECTED_FEATURE_COUNT,
        "person_a_shap_partition": a_manifest.get("shap_eval_partition", "training_only"),
        "person_a_shap_method": a_manifest.get("shap_method", "unknown"),
        "person_a_redundancy_method": "spearman_on_train",
        "person_b_shap_partition": "training_only",
        "person_b_shap_method": "xgboost_pred_contribs_on_train",
        "person_b_redundancy_method": "pearson_pairwise_on_train_saved_separately",
        "folds": fold_audit,
    }
    (phase2_dir / "phase2_merged_manifest.json").write_text(
        json.dumps(manifest, indent=4), encoding="utf-8"
    )
    return merged_folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Stage 6 Phase 2 importance outputs.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--no-pearson-pairs", action="store_true")
    args = parser.parse_args()

    tables = merge_phase2_importance_folds(
        project_root=args.project_root,
        save_pearson_pairs=not args.no_pearson_pairs,
    )
    for fold_k, df in sorted(tables.items()):
        print(f"Merged Fold {fold_k}: shape={df.shape}")


if __name__ == "__main__":
    main()