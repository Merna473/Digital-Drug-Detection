from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

N_SPLITS = 5
EXPECTED_FOLDS = (0, 1, 2, 3, 4)

EXPECTED_PERSON_A_IDS = [
    "XGB-01", "XGB-02", "XGB-03", "XGB-04", "XGB-05",
    "XGB-06", "XGB-07", "XGB-08", "XGB-09", "XGB-10",
]
EXPECTED_PERSON_B_IDS = [
    "XGB-11", "XGB-12", "XGB-13", "XGB-14", "XGB-15",
]
EXPECTED_ALL_IDS = EXPECTED_PERSON_A_IDS + EXPECTED_PERSON_B_IDS

METRIC_STEMS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "dd_precision",
    "dd_recall",
    "roc_auc",
    "pr_auc",
)

SUMMARY_BASE_COLUMNS = [
    "experiment_id",
    "experiment_type",
    "feature_group_names",
    "feature_prefixes",
    "n_features",
    "model_name",
    "owner",
    "n_folds",
]

DROP_OPTIONAL_COLS = (
    "random_seed",
    "decision_threshold",
)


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


def _normalize_id_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "experiment_id" not in out.columns and "exp_id" in out.columns:
        out = out.rename(columns={"exp_id": "experiment_id"})
    if "experiment_id" not in out.columns:
        raise KeyError("Missing 'experiment_id' (or 'exp_id') column.")
    out["experiment_id"] = out["experiment_id"].astype(str).str.strip()
    return out


def _validate_summary_df(
    df: pd.DataFrame,
    expected_ids: list[str],
    owner_label: str,
) -> pd.DataFrame:
    df = _normalize_id_column(df)
    if df.empty:
        raise ValueError(f"{owner_label} summary results are empty.")

    if df["experiment_id"].duplicated().any():
        dups = df.loc[df["experiment_id"].duplicated(), "experiment_id"].tolist()
        raise ValueError(f"Duplicate experiment_id in {owner_label}: {dups}")

    found_ids = df["experiment_id"].tolist()
    if set(found_ids) != set(expected_ids) or len(found_ids) != len(expected_ids):
        raise ValueError(
            f"{owner_label} experiment mismatch. Expected {expected_ids}, found {found_ids}."
        )

    missing_metrics = [
        f"{stem}_{stat}"
        for stem in METRIC_STEMS
        for stat in ("mean", "std")
        if f"{stem}_{stat}" not in df.columns
    ]
    if missing_metrics:
        raise KeyError(f"Missing summary metric columns in {owner_label}: {missing_metrics}")

    df = df.copy()
    df["owner"] = df["owner"].fillna(owner_label) if "owner" in df.columns else owner_label
    df["model_name"] = (
        df["model_name"].astype(str).str.lower()
        if "model_name" in df.columns
        else "xgboost"
    )
    return df


def _validate_fold_df(
    df: pd.DataFrame,
    expected_ids: list[str],
    owner_label: str,
) -> pd.DataFrame:
    df = _normalize_id_column(df)
    if df.empty:
        raise ValueError(f"{owner_label} fold results are empty.")

    required = {"experiment_id", "fold", *METRIC_STEMS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Missing fold columns in {owner_label}: {missing}")

    df = df.copy()
    df["fold"] = pd.to_numeric(df["fold"], errors="raise").astype(int)
    if df.duplicated(["experiment_id", "fold"]).any():
        raise ValueError(f"Duplicate (experiment_id, fold) in {owner_label}.")

    expected_pairs = {
        (exp_id, fold) for exp_id in expected_ids for fold in EXPECTED_FOLDS
    }
    actual_pairs = set(zip(df["experiment_id"], df["fold"]))
    if actual_pairs != expected_pairs:
        raise ValueError(
            f"{owner_label} fold coverage mismatch. Missing={sorted(expected_pairs - actual_pairs)}, "
            f"Extra={sorted(actual_pairs - expected_pairs)}."
        )

    df["owner"] = df["owner"].fillna(owner_label) if "owner" in df.columns else owner_label
    df["model_name"] = (
        df["model_name"].astype(str).str.lower()
        if "model_name" in df.columns
        else "xgboost"
    )
    return df


def merge_phase1_group_results(
    project_root: str | Path | None = None,
    save_outputs: bool = True,
) -> pd.DataFrame:
    root = resolve_project_root(project_root)
    phase_dir = (
        root
        / "outputs"
        / "stage_06_feature_selection_xgboost"
        / "phase_1_groups"
    )

    path_a_sum = phase_dir / "person_a" / "group_results_person_a.csv"
    path_b_sum = phase_dir / "person_b" / "group_results_person_b.csv"
    path_a_fold = phase_dir / "person_a" / "group_fold_results_person_a.csv"
    path_b_fold = phase_dir / "person_b" / "group_fold_results_person_b.csv"

    for p in (path_a_sum, path_b_sum, path_a_fold, path_b_fold):
        if not p.is_file():
            raise FileNotFoundError(f"Required input not found: {p}")

    sum_a = _validate_summary_df(pd.read_csv(path_a_sum), EXPECTED_PERSON_A_IDS, "person_a")
    sum_b = _validate_summary_df(pd.read_csv(path_b_sum), EXPECTED_PERSON_B_IDS, "person_b")

    merged_summary = pd.concat([sum_a, sum_b], ignore_index=True)
    order_map = {exp_id: i for i, exp_id in enumerate(EXPECTED_ALL_IDS)}
    merged_summary["_order"] = merged_summary["experiment_id"].map(order_map)
    merged_summary = (
        merged_summary.sort_values("_order")
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )

    merged_summary = merged_summary.drop(
        columns=list(DROP_OPTIONAL_COLS),
        errors="ignore",
    )

    summary_cols = [c for c in SUMMARY_BASE_COLUMNS if c in merged_summary.columns]
    metric_cols = [
        f"{stem}_{stat}"
        for stem in METRIC_STEMS
        for stat in ("mean", "std")
        if f"{stem}_{stat}" in merged_summary.columns
    ]
    extra_cols = [
        c for c in merged_summary.columns
        if c not in summary_cols and c not in metric_cols
    ]
    merged_summary = merged_summary[summary_cols + metric_cols + extra_cols]

    fold_a = _validate_fold_df(pd.read_csv(path_a_fold), EXPECTED_PERSON_A_IDS, "person_a")
    fold_b = _validate_fold_df(pd.read_csv(path_b_fold), EXPECTED_PERSON_B_IDS, "person_b")
    merged_folds = pd.concat([fold_a, fold_b], ignore_index=True)
    merged_folds["_order"] = merged_folds["experiment_id"].map(order_map)
    merged_folds = (
        merged_folds.sort_values(["_order", "fold"])
        .drop(columns=["_order"])
        .reset_index(drop=True)
    )
    merged_folds = merged_folds.drop(
        columns=list(DROP_OPTIONAL_COLS),
        errors="ignore",
    )

    if len(merged_summary) != len(EXPECTED_ALL_IDS):
        raise RuntimeError(
            f"Expected {len(EXPECTED_ALL_IDS)} merged rows, got {len(merged_summary)}."
        )

    if save_outputs:
        merged_summary_path = phase_dir / "group_results.csv"
        merged_folds_path = phase_dir / "group_fold_results_merged.csv"
        manifest_path = phase_dir / "phase1_merge_manifest.json"

        merged_summary.to_csv(merged_summary_path, index=False)
        merged_folds.to_csv(merged_folds_path, index=False)

        manifest: dict[str, Any] = {
            "phase": "phase_1_groups",
            "output_summary_csv": merged_summary_path.name,
            "output_fold_results_csv": merged_folds_path.name,
            "dropped_optional_columns": list(DROP_OPTIONAL_COLS),
            "n_experiments": len(merged_summary),
            "expected_experiments": EXPECTED_ALL_IDS,
            "n_folds": N_SPLITS,
            "sources": {
                "person_a_summary": str(path_a_sum.relative_to(root)),
                "person_b_summary": str(path_b_sum.relative_to(root)),
                "person_a_folds": str(path_a_fold.relative_to(root)),
                "person_b_folds": str(path_b_fold.relative_to(root)),
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=4), encoding="utf-8")

        print(f"Saved merged summary: {merged_summary_path}")
        print(f"Saved merged folds:   {merged_folds_path}")
        print(f"Saved merge manifest: {manifest_path}")

    return merged_summary


def main() -> None:
    df = merge_phase1_group_results(save_outputs=True)
    cols = [
        c for c in ("experiment_id", "owner", "n_features", "macro_f1_mean", "roc_auc_mean", "pr_auc_mean")
        if c in df.columns
    ]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()