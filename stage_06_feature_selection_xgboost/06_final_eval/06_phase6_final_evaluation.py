from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")
MODEL_NAME = "xgboost_phase6_final"

DEFAULT_FEATURE_SET = "consensus"
DEFAULT_K = 80

STAGE6_DIR = Path("outputs/stage_06_feature_selection_xgboost")
PHASE3_DIR = STAGE6_DIR / "phase_3_selection"
PHASE5_DIR = STAGE6_DIR / "phase_5_tuning"
PHASE6_OUT_DIR = STAGE6_DIR / "phase_6_final_eval"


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


def _find_features_dataset(root: Path, explicit_path: str | None) -> Path:
    if explicit_path:
        p = Path(explicit_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Features dataset not found: {p}")
        return p

    candidates = [
        root / "data/processed/features/features_merged.parquet",
        root / "data/processed/features_merged.parquet",
        root / "outputs/stage_06_feature_selection_xgboost/features_merged.parquet",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError("Could not find features_merged.parquet. Pass --features-path.")


def _encode_target(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=int)
    return (series.astype(str).str.strip() == POSITIVE_LABEL).astype(int).to_numpy()


def _check_phase5_merge_report(phase5_dir: Path) -> dict[str, Any] | None:
    report_path = phase5_dir / "merge_report.json"
    if not report_path.is_file():
        return None
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    status = payload.get("status")
    sets_seen = payload.get("feature_sets_seen")
    ks_seen = payload.get("requested_ks_seen")
    if status != "ok" or sets_seen != [DEFAULT_FEATURE_SET] or ks_seen != [DEFAULT_K]:
        print(
            f"[WARN] Phase 5 merge_report.json mismatch: status={status}, "
            f"feature_sets_seen={sets_seen}, requested_ks_seen={ks_seen} "
            f"(expected {DEFAULT_FEATURE_SET} / K={DEFAULT_K})."
        )
    return payload


def _load_best_params_fold(phase5_dir: Path, fold: int) -> dict[str, Any]:
    candidates = [
        phase5_dir / f"best_params_fold_{fold}.json",
        phase5_dir / f"fold_{fold}" / f"best_params_fold_{fold}.json",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing Phase 5 params for fold {fold} in {phase5_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_selected_features_fold(
    phase3_dir: Path,
    fold: int,
    available_cols: set[str],
    feature_set: str = DEFAULT_FEATURE_SET,
    k: int = DEFAULT_K,
) -> list[str]:
    candidates = [
        phase3_dir / f"merged_selection_fold_{fold}.json",
        phase3_dir / f"selected_features_fold_{fold}.json",
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing Phase 3 selection JSON for fold {fold}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    key_map = {
        "consensus": "consensus_features",
        "intersection": "intersection_features",
        "union": "union_features",
    }
    target_key = key_map.get(feature_set, key_map[DEFAULT_FEATURE_SET])
    raw = payload.get(target_key)

    if raw is None:
        print(
            f"[WARN] Fold {fold}: key '{target_key}' missing in {path.name}; "
            f"falling back to '{key_map[DEFAULT_FEATURE_SET]}'."
        )
        raw = payload.get(key_map[DEFAULT_FEATURE_SET])

    if raw is None:
        raw = payload.get("selected_features") or payload.get("features") or []

    filtered = list(
        dict.fromkeys(
            f
            for f in raw
            if isinstance(f, str) and f.startswith(FEATURE_PREFIXES) and f in available_cols
        )
    )
    if not filtered:
        raise ValueError(f"No valid features found for fold {fold} ({feature_set}, K={k}).")

    effective_k = k if k > 0 else DEFAULT_K
    return filtered[:effective_k]


def _compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = DECISION_THRESHOLD
) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "dd_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "dd_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics["roc_auc"] = float("nan")
    try:
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    except ValueError:
        metrics["pr_auc"] = float("nan")
    return metrics


def run_phase6_evaluation(
    project_root: str | Path | None = None,
    features_path: str | None = None,
    threshold: float = DECISION_THRESHOLD,
    feature_set: str = DEFAULT_FEATURE_SET,
    k: int = DEFAULT_K,
    strict_config: bool = False,
) -> dict[str, Any]:
    started = time.perf_counter()
    root = resolve_project_root(project_root)
    phase3_dir = root / PHASE3_DIR
    phase5_dir = root / PHASE5_DIR
    out_dir = root / PHASE6_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    merge_report = _check_phase5_merge_report(phase5_dir)

    df = pd.read_parquet(_find_features_dataset(root, features_path))
    required_cols = {"segment_path", "fold", "group_id", "source_file_path", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required schema columns: {sorted(missing)}")

    eval_df = df.copy()
    if "split" in eval_df.columns:
        eval_df = eval_df[eval_df["split"] != "outer_test"].copy()

    oof_parts: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []
    available_cols = set(eval_df.columns)

    for fold in range(N_SPLITS):
        phase5_payload = _load_best_params_fold(phase5_dir, fold)
        best_params = dict(phase5_payload.get("best_params") or {})

        fold_feature_set = str(phase5_payload.get("feature_set") or feature_set)
        fold_k = int(phase5_payload.get("requested_k") or k)

        if (fold_feature_set, fold_k) != (feature_set, k):
            msg = (
                f"Fold {fold} config ({fold_feature_set}, K={fold_k}) differs from "
                f"expected ({feature_set}, K={k})."
            )
            if strict_config:
                raise ValueError(msg)
            print(f"[WARN] {msg}")

        features = _load_selected_features_fold(
            phase3_dir,
            fold,
            available_cols,
            feature_set=fold_feature_set,
            k=fold_k,
        )

        train_mask = eval_df["fold"] != fold
        val_mask = eval_df["fold"] == fold

        X_train = eval_df.loc[train_mask, features]
        y_train = _encode_target(eval_df.loc[train_mask, "label"])
        X_val = eval_df.loc[val_mask, features]
        y_val = _encode_target(eval_df.loc[val_mask, "label"])

        model = XGBClassifier(
            **best_params,
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            n_jobs=4,
        )
        model.fit(X_train, y_train)

        y_prob = model.predict_proba(X_val)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        val_oof = eval_df.loc[val_mask, ["segment_path", "fold", "group_id", "source_file_path"]].copy()
        val_oof["model_name"] = MODEL_NAME
        val_oof["y_prob"] = y_prob
        val_oof["y_pred"] = y_pred
        val_oof["y_true"] = y_val
        oof_parts.append(val_oof)

        m = _compute_metrics(y_val, y_prob, threshold=threshold)
        fold_rows.append(
            {
                "row_type": "fold",
                "fold": fold,
                "model_name": MODEL_NAME,
                "feature_set": fold_feature_set,
                "requested_k": fold_k,
                "actual_k": len(features),
                "threshold": threshold,
                **{metric_key: round(val, 4) if isinstance(val, float) else val for metric_key, val in m.items()},
            }
        )

    oof_df = pd.concat(oof_parts, ignore_index=True)
    oof_df = oof_df[
        [
            "segment_path",
            "fold",
            "group_id",
            "source_file_path",
            "model_name",
            "y_prob",
            "y_pred",
            "y_true",
        ]
    ]
    oof_path = out_dir / "oof_predictions.parquet"
    oof_df.to_parquet(oof_path, index=False)

    errors_df = oof_df[oof_df["y_true"] != oof_df["y_pred"]].copy()
    errors_df["error_type"] = np.where(errors_df["y_true"] == 1, "FN", "FP")
    errors_df.sort_values(
        "y_prob", key=lambda s: (s - threshold).abs(), ascending=False
    ).to_csv(out_dir / "final_errors.csv", index=False)

    overall_m = _compute_metrics(
        oof_df["y_true"].to_numpy(dtype=int),
        oof_df["y_prob"].to_numpy(dtype=float),
        threshold=threshold,
    )
    summary_df = pd.DataFrame(fold_rows)

    metric_cols = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "dd_precision",
        "dd_recall",
        "roc_auc",
        "pr_auc",
    ]
    mean_row: dict[str, Any] = {"row_type": "mean", "fold": "mean", "model_name": MODEL_NAME}
    std_row: dict[str, Any] = {"row_type": "std", "fold": "std", "model_name": MODEL_NAME}
    for col in metric_cols:
        mean_row[col] = round(float(summary_df[col].mean()), 4)
        std_row[col] = round(float(summary_df[col].std()), 4)

    overall_row: dict[str, Any] = {
        "row_type": "overall_oof",
        "fold": "all",
        "model_name": MODEL_NAME,
        "threshold": threshold,
        **{metric_key: round(val, 4) if isinstance(val, float) else val for metric_key, val in overall_m.items()},
    }

    final_summary_df = pd.concat(
        [summary_df, pd.DataFrame([mean_row, std_row, overall_row])],
        ignore_index=True,
    )
    summary_path = out_dir / "final_comparison_summary.csv"
    final_summary_df.to_csv(summary_path, index=False)

    report = {
        "status": "ok",
        "model_name": MODEL_NAME,
        "expected_feature_set": feature_set,
        "expected_k": k,
        "phase5_merge_status": (merge_report or {}).get("status"),
        "oof_rows": int(len(oof_df)),
        "error_rows": int(len(errors_df)),
        "threshold": threshold,
        "overall_oof_metrics": overall_m,
        "oof_predictions_path": str(oof_path),
        "final_comparison_summary_path": str(summary_path),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    (out_dir / "final_eval_report.json").write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6 Final Grouped 5-Fold Evaluation.")
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--features-path", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=DECISION_THRESHOLD)
    parser.add_argument(
        "--feature-set",
        type=str,
        default=DEFAULT_FEATURE_SET,
        choices=("consensus", "intersection", "union"),
    )
    parser.add_argument("--k", type=int, default=DEFAULT_K)
    parser.add_argument("--strict-config", action="store_true")
    args = parser.parse_args()

    result = run_phase6_evaluation(
        project_root=args.project_root,
        features_path=args.features_path,
        threshold=args.threshold,
        feature_set=args.feature_set,
        k=args.k,
        strict_config=args.strict_config,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
