from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

STAGE6_DIR = Path("outputs/stage_06_feature_selection_xgboost")
PHASE5_OUT_DIR = STAGE6_DIR / "phase_5_tuning"

PERSON_A_FOLDS = (0, 1, 2)
PERSON_B_FOLDS = (3, 4)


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


def merge_phase5_best_params(project_root: str | Path | None = None) -> dict[str, Any]:
    root = resolve_project_root(project_root)
    phase5_dir = root / PHASE5_OUT_DIR
    person_a_dir = phase5_dir / "person_a"
    person_b_dir = phase5_dir / "person_b"

    fold_sources: list[tuple[int, Path]] = []
    for f in PERSON_A_FOLDS:
        fold_sources.append((f, person_a_dir / f"best_params_person_a_fold_{f}.json"))
    for f in PERSON_B_FOLDS:
        fold_sources.append((f, person_b_dir / f"best_params_person_b_fold_{f}.json"))

    missing = [str(p) for _, p in fold_sources if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing Phase 5 fold JSON file(s):\n- " + "\n- ".join(missing)
        )

    rows: list[dict[str, Any]] = []
    feature_sets: set[str] = set()
    requested_ks: set[int] = set()

    for fold, src_path in fold_sources:
        payload = json.loads(src_path.read_text(encoding="utf-8"))
        feature_sets.add(str(payload.get("feature_set")))
        requested_ks.add(int(payload.get("requested_k", -1)))

        # Write canonical output required by PDF: best_params_fold_k.json
        out_path = phase5_dir / f"best_params_fold_{fold}.json"
        out_path.write_text(
            json.dumps(payload, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

        m05 = payload.get("metrics_at_05", {})
        tt = payload.get("threshold_tuning", {})
        mt = tt.get("metrics_at_tuned_threshold", {})
        rows.append(
            {
                "fold": fold,
                "feature_set": payload.get("feature_set"),
                "requested_k": payload.get("requested_k"),
                "actual_k": payload.get("actual_k"),
                "n_iter": payload.get("n_iter"),
                "inner_cv_f1": round(float(payload.get("inner_cv_best_macro_f1", float("nan"))), 4),
                "acc_05": round(float(m05.get("accuracy", float("nan"))), 4),
                "balanced_acc_05": round(float(m05.get("balanced_accuracy", float("nan"))), 4),
                "macro_f1_05": round(float(m05.get("macro_f1", float("nan"))), 4),
                "dd_precision_05": round(float(m05.get("dd_precision", float("nan"))), 4),
                "dd_recall_05": round(float(m05.get("dd_recall", float("nan"))), 4),
                "roc_auc": round(float(m05.get("roc_auc", float("nan"))), 4),
                "pr_auc": round(float(m05.get("pr_auc", float("nan"))), 4),
                "fp_05": m05.get("fp"),
                "fn_05": m05.get("fn"),
                "tuned_thr": tt.get("tuned_threshold_from_oof"),
                "acc_tuned": round(float(mt.get("accuracy", float("nan"))), 4),
                "macro_f1_tuned": round(float(mt.get("macro_f1", float("nan"))), 4),
            }
        )

    summary_df = pd.DataFrame(rows).sort_values("fold").reset_index(drop=True)
    summary_df.to_csv(phase5_dir / "tuning_merged_summary.csv", index=False)

    consistency_ok = len(feature_sets) == 1 and len(requested_ks) == 1
    report = {
        "status": "ok" if consistency_ok else "warning_inconsistent_config",
        "folds_merged": [int(f) for f, _ in fold_sources],
        "feature_sets_seen": sorted(feature_sets),
        "requested_ks_seen": sorted(requested_ks),
        "mean_acc_05": round(float(summary_df["acc_05"].mean()), 4),
        "std_acc_05": round(float(summary_df["acc_05"].std()), 4),
        "mean_macro_f1_05": round(float(summary_df["macro_f1_05"].mean()), 4),
        "mean_roc_auc": round(float(summary_df["roc_auc"].mean()), 4),
        "mean_pr_auc": round(float(summary_df["pr_auc"].mean()), 4),
    }
    (phase5_dir / "merge_report.json").write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Phase 5 tuning results from Person A and Person B.")
    parser.add_argument("--project-root", type=str, default=None)
    args = parser.parse_args()
    result = merge_phase5_best_params(project_root=args.project_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()