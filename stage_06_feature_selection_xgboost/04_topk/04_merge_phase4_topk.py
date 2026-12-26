from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

N_SPLITS = 5
STAGE6_DIR = Path("outputs/stage_06_feature_selection_xgboost")
PHASE4_OUT_DIR = STAGE6_DIR / "phase_4_selected_exp"

METRICS = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "dd_precision",
    "dd_recall",
    "roc_auc",
    "pr_auc",
)


def resolve_project_root(project_root: str | Path | None = None) -> Path:
    if project_root is not None:
        root = Path(project_root).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"PROJECT_ROOT does not exist: {root}")
        return root

    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / STAGE6_DIR).is_dir():
            return candidate

    cwd = Path.cwd().resolve()
    if (cwd / STAGE6_DIR).is_dir():
        return cwd

    raise FileNotFoundError("Could not locate project root. Pass --project-root.")


def _load_owner_csv(phase4_dir: Path, owner: str) -> pd.DataFrame:
    csv_path = phase4_dir / owner / f"topk_{owner}_folds.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing {owner} CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    if "owner" not in df.columns:
        df["owner"] = owner
    return df


def _merge_fold_jsons(phase4_dir: Path, merged_dir: Path) -> None:
    for fold in range(N_SPLITS):
        merged_experiments: dict[str, Any] = {}
        meta: dict[str, Any] = {
            "fold": fold,
            "k_values": [],
        }
        k_set: set[int] = set()

        for owner in ("person_a", "person_b"):
            json_path = phase4_dir / owner / f"topk_{owner}_fold_{fold}.json"
            if not json_path.is_file():
                continue
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            for k in payload.get("k_values", []):
                k_set.add(int(k))
            for exp_key, exp_val in payload.get("experiments", {}).items():
                entry = dict(exp_val)
                entry.pop("owner", None)
                if exp_key in merged_experiments:
                    merged_experiments[f"{owner}_{exp_key}"] = entry
                else:
                    merged_experiments[exp_key] = entry

        meta["k_values"] = sorted(k_set)
        out_payload = {
            **meta,
            "experiments": merged_experiments,
        }
        (merged_dir / f"topk_merged_fold_{fold}.json").write_text(
            json.dumps(out_payload, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )


def _build_summary(merged_df: pd.DataFrame) -> pd.DataFrame:
    ok_df = merged_df[merged_df.get("status", "ok") == "ok"].copy()
    if ok_df.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (feature_set, experiment_id, requested_k), grp in ok_df.groupby(
        ["feature_set", "experiment_id", "requested_k"], dropna=False
    ):
        row: dict[str, Any] = {
            "feature_set": feature_set,
            "experiment_id": experiment_id,
            "requested_k": int(requested_k),
            "folds_count": int(grp["fold"].nunique()),
            "actual_k_mean": float(grp["actual_k"].mean()) if "actual_k" in grp else np.nan,
            "truncated_folds": int(grp["truncated_due_to_size"].sum())
            if "truncated_due_to_size" in grp
            else 0,
        }
        for metric in METRICS:
            if metric in grp.columns:
                vals = pd.to_numeric(grp[metric], errors="coerce")
                row[f"{metric}_mean"] = float(vals.mean())
                row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    return summary_df.sort_values(["feature_set", "requested_k"]).reset_index(drop=True)


def _print_pretty_report(report: dict[str, Any], summary_df: pd.DataFrame) -> None:
    best = report.get("best_experiment") or {}
    width = 80
    print("=" * width)
    print(
        f"PHASE 4 MERGE SUMMARY  |  status: {str(report.get('status', '')).upper()}  |  "
        f"policy: {report.get('conflict_policy')}  |  time: {report.get('elapsed_seconds')}s"
    )
    print(
        f"Rows: person_a={report.get('person_a_rows')}  |  person_b={report.get('person_b_rows')}  |  "
        f"overlap={report.get('overlap_rows')}  |  merged={report.get('merged_rows')}  |  "
        f"summary={report.get('summary_rows')}"
    )
    print(f"Dir : {report.get('output_dir')}")
    print("-" * width)

    if best:
        print(
            f"BEST : {best.get('feature_set')} / {best.get('experiment_id')} (K={best.get('requested_k')})  ->  "
            f"Acc={float(best.get('accuracy_mean', 0.0)):.4f} ± {float(best.get('accuracy_std', 0.0)):.4f} | "
            f"F1={float(best.get('macro_f1_mean', 0.0)):.4f} | "
            f"AUC={float(best.get('roc_auc_mean', 0.0)):.4f} | "
            f"PR={float(best.get('pr_auc_mean', 0.0)):.4f}"
        )

    if not summary_df.empty:
        top_per_set = (
            summary_df.sort_values(["accuracy_mean", "macro_f1_mean"], ascending=False)
            .groupby("feature_set", as_index=False)
            .first()
            .sort_values("feature_set")
        )
        print("-" * width)
        print(
            f"{'Feature Set':<14} {'Exp':<9} {'K':>3} "
            f"{'Acc':>8} {'±SD':>7} {'MacroF1':>8} {'ROC-AUC':>8} {'PR-AUC':>8}"
        )
        print("-" * width)
        for _, r in top_per_set.iterrows():
            print(
                f"{str(r['feature_set']):<14} "
                f"{str(r['experiment_id']):<9} "
                f"{int(r['requested_k']):>3} "
                f"{float(r['accuracy_mean']):>8.4f} "
                f"{float(r['accuracy_std']):>7.4f} "
                f"{float(r['macro_f1_mean']):>8.4f} "
                f"{float(r['roc_auc_mean']):>8.4f} "
                f"{float(r['pr_auc_mean']):>8.4f}"
            )
    print("=" * width)


def run_merge_phase4(
    project_root: str | Path | None = None,
    conflict_policy: str = "prefer_a",
) -> dict[str, Any]:
    started = time.perf_counter()
    root = resolve_project_root(project_root)
    phase4_dir = root / PHASE4_OUT_DIR
    merged_dir = phase4_dir / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)

    df_a = _load_owner_csv(phase4_dir, "person_a")
    df_b = _load_owner_csv(phase4_dir, "person_b")

    combined = pd.concat([df_a, df_b], ignore_index=True)
    key_cols = ["fold", "feature_set", "experiment_id"]

    overlap_mask = combined.duplicated(subset=key_cols, keep=False)
    overlap_df = combined[overlap_mask].sort_values(key_cols + ["owner"]).copy()
    overlap_df.drop(columns=["owner"], errors="ignore").to_csv(
        merged_dir / "topk_overlap_comparison.csv", index=False
    )

    if conflict_policy == "prefer_a":
        owner_rank = {"person_a": 0, "person_b": 1}
    elif conflict_policy == "prefer_b":
        owner_rank = {"person_b": 0, "person_a": 1}
    elif conflict_policy == "keep_both":
        owner_rank = None
    else:
        raise ValueError(f"Unsupported conflict_policy: {conflict_policy}")

    if owner_rank is not None:
        combined["_owner_rank"] = combined["owner"].map(owner_rank).fillna(99)
        merged_df = (
            combined.sort_values(key_cols + ["_owner_rank"])
            .drop_duplicates(subset=key_cols, keep="first")
            .drop(columns=["_owner_rank", "owner"], errors="ignore")
            .sort_values(["fold", "feature_set", "requested_k"])
            .reset_index(drop=True)
        )
    else:
        merged_df = (
            combined.sort_values(["fold", "feature_set", "requested_k", "owner"])
            .drop(columns=["owner"], errors="ignore")
            .reset_index(drop=True)
        )

    merged_csv_path = merged_dir / "topk_merged_folds.csv"
    merged_df.to_csv(merged_csv_path, index=False)

    summary_df = _build_summary(merged_df)
    summary_csv_path = merged_dir / "topk_merged_summary.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    _merge_fold_jsons(phase4_dir, merged_dir)

    best_row = (
        summary_df.sort_values(["accuracy_mean", "macro_f1_mean"], ascending=False).iloc[0].to_dict()
        if not summary_df.empty
        else {}
    )

    report = {
        "status": "ok",
        "conflict_policy": conflict_policy,
        "person_a_rows": len(df_a),
        "person_b_rows": len(df_b),
        "overlap_rows": len(overlap_df),
        "merged_rows": len(merged_df),
        "summary_rows": len(summary_df),
        "best_experiment": best_row,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "output_dir": str(merged_dir),
    }
    (merged_dir / "merge_report.json").write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Phase 4 Top-K results (Person A + Person B).")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument(
        "--conflict-policy",
        type=str,
        default="prefer_a",
        choices=("prefer_a", "prefer_b", "keep_both"),
        help="How to resolve overlapping keys like P4TOP80 between person_a and person_b.",
    )
    parser.add_argument("--json", action="store_true", help="Print raw JSON report.")
    args = parser.parse_args()

    report = run_merge_phase4(
        project_root=args.project_root,
        conflict_policy=args.conflict_policy,
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    summary_path = Path(report["output_dir"]) / "topk_merged_summary.csv"
    summary_df = pd.read_csv(summary_path) if summary_path.is_file() else pd.DataFrame()
    _print_pretty_report(report, summary_df)


if __name__ == "__main__":
    main()