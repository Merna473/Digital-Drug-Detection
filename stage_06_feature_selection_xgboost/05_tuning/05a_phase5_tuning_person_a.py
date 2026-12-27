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
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_predict
from xgboost import XGBClassifier

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")

PERSON_A_FOLDS = (0, 1, 2)
DEFAULT_FEATURE_SET = "consensus"
DEFAULT_K = 80
DEFAULT_INNER_SPLITS = 3
DEFAULT_N_ITER = 40

STAGE6_DIR = Path("outputs/stage_06_feature_selection_xgboost")
PHASE3_DIR = STAGE6_DIR / "phase_3_selection"
PHASE4_MERGED_DIR = STAGE6_DIR / "phase_4_selected_exp/merged"
PHASE5_OUT_DIR = STAGE6_DIR / "phase_5_tuning"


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


def _load_best_from_phase4(
    root: Path, feature_set: str | None, k: int | None
) -> tuple[str, int, str]:
    if feature_set and k:
        return feature_set, int(k), "cli"

    report_path = root / PHASE4_MERGED_DIR / "merge_report.json"
    if report_path.is_file():
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        best = payload.get("best_experiment") or {}
        fs = feature_set or best.get("feature_set") or DEFAULT_FEATURE_SET
        kv = int(k or best.get("requested_k") or DEFAULT_K)
        source = (
            "phase4_merge_report.json"
            if (best.get("feature_set") and best.get("requested_k"))
            else "default_fallback"
        )
        return str(fs), kv, source

    return feature_set or DEFAULT_FEATURE_SET, int(k or DEFAULT_K), "default_fallback"


def _load_phase3_features(
    phase3_dir: Path, fold: int, feature_set: str, k: int, available_cols: set[str]
) -> list[str]:
    path = phase3_dir / f"merged_selection_fold_{fold}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase 3 merged JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    key_map = {
        "consensus": "consensus_features",
        "intersection": "intersection_features",
        "union": "union_features",
    }
    raw = list(payload.get(key_map[feature_set], []))
    filtered = list(
        dict.fromkeys(
            f
            for f in raw
            if isinstance(f, str) and f.startswith(FEATURE_PREFIXES) and f in available_cols
        )
    )
    return filtered[:k]


def _encode_target(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=int)
    return (series.astype(str).str.strip() == POSITIVE_LABEL).astype(int).to_numpy()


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


def _find_best_threshold(
    y_true: np.ndarray, oof_prob: np.ndarray, metric: str = "macro_f1"
) -> float:
    """Find best decision threshold using ONLY Inner CV OOF predictions (no val/test leakage)."""
    best_t = DECISION_THRESHOLD
    best_score = -1.0
    for t in np.linspace(0.20, 0.80, 121):
        y_pred = (oof_prob >= t).astype(int)
        if metric == "balanced_accuracy":
            score = balanced_accuracy_score(y_true, y_pred)
        else:
            score = f1_score(y_true, y_pred, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_t = float(t)
    return round(best_t, 4)


def _param_distributions() -> dict[str, list[Any]]:
    return {
        "n_estimators": [300, 500, 700, 900, 1100],
        "max_depth": [4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
        "min_child_weight": [1, 2, 3, 5, 7],
        "subsample": [0.65, 0.75, 0.85, 0.95],
        "colsample_bytree": [0.55, 0.7, 0.85, 1.0],
        "gamma": [0.0, 0.1, 0.2, 0.5],
        "reg_alpha": [0.0, 0.05, 0.1, 0.5, 1.0, 2.0],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
        "scale_pos_weight": [0.6, 0.8, 1.0, 1.2],
    }


def run_phase5_tuning_person_a(
    project_root: str | Path | None = None,
    features_path: str | None = None,
    feature_set: str | None = None,
    k: int | None = None,
    folds: tuple[int, ...] = PERSON_A_FOLDS,
    inner_splits: int = DEFAULT_INNER_SPLITS,
    n_iter: int = DEFAULT_N_ITER,
    threshold_metric: str = "macro_f1",
) -> dict[str, Any]:
    started = time.perf_counter()
    root = resolve_project_root(project_root)
    phase3_dir = root / PHASE3_DIR
    out_dir = root / PHASE5_OUT_DIR / "person_a"
    out_dir.mkdir(parents=True, exist_ok=True)

    selected_set, selected_k, config_source = _load_best_from_phase4(root, feature_set, k)
    print(
        f"[Phase 5A] requested feature_set={selected_set}, K={selected_k} "
        f"(source={config_source}), folds={folds}, n_iter={n_iter}"
    )

    df = pd.read_parquet(_find_features_dataset(root, features_path))
    required_cols = {"fold", "group_id", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    summary_rows: list[dict[str, Any]] = []

    for fold in folds:
        features = _load_phase3_features(
            phase3_dir, fold, selected_set, selected_k, set(df.columns)
        )
        if not features:
            raise ValueError(
                f"No valid features found for fold {fold} ({selected_set}, K={selected_k})."
            )
        print(
            f"  Fold {fold}: actual_features_used={len(features)}/{selected_k} "
            f"(set={selected_set})"
        )

        train_mask = df["fold"] != fold
        val_mask = df["fold"] == fold
        if "split" in df.columns:
            train_mask = train_mask & (df["split"] != "outer_test")
            val_mask = val_mask & (df["split"] != "outer_test")

        X_train = df.loc[train_mask, features]
        y_train = _encode_target(df.loc[train_mask, "label"])
        groups_train = df.loc[train_mask, "group_id"].to_numpy()

        X_val = df.loc[val_mask, features]
        y_val = _encode_target(df.loc[val_mask, "label"])

        base_estimator = XGBClassifier(
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            n_jobs=4,
        )
        inner_cv = GroupKFold(n_splits=inner_splits)

        search = RandomizedSearchCV(
            estimator=base_estimator,
            param_distributions=_param_distributions(),
            n_iter=n_iter,
            scoring="f1_macro",
            cv=inner_cv,
            random_state=RANDOM_SEED,
            n_jobs=1,
            refit=True,
        )
        search.fit(X_train, y_train, groups=groups_train)
        best_params = dict(search.best_params_)
        best_model = search.best_estimator_

        # 1) Official evaluation at fixed DECISION_THRESHOLD = 0.5
        val_prob = best_model.predict_proba(X_val)[:, 1]
        metrics_fixed = _compute_metrics(y_val, val_prob, threshold=DECISION_THRESHOLD)

        # 2) Extra step: Threshold tuning on Inner CV OOF only (zero val/test leakage)
        oof_estimator = XGBClassifier(
            **best_params,
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            n_jobs=4,
        )
        oof_prob = cross_val_predict(
            oof_estimator,
            X_train,
            y_train,
            groups=groups_train,
            cv=inner_cv,
            method="predict_proba",
            n_jobs=1,
        )[:, 1]
        tuned_threshold = _find_best_threshold(y_train, oof_prob, metric=threshold_metric)
        metrics_tuned = _compute_metrics(y_val, val_prob, threshold=tuned_threshold)

        # 3) Save quick error diagnostics for this fold
        meta_cols = [
            c
            for c in ("segment_path", "source_file_path", "group_id", "fold")
            if c in df.columns
        ]
        val_meta = df.loc[val_mask, meta_cols].copy()
        val_meta["y_true"] = y_val
        val_meta["y_prob"] = val_prob
        val_meta["y_pred_05"] = (val_prob >= DECISION_THRESHOLD).astype(int)
        val_meta["y_pred_tuned"] = (val_prob >= tuned_threshold).astype(int)
        errors_df = val_meta[val_meta["y_true"] != val_meta["y_pred_05"]].copy()
        errors_df["error_type"] = np.where(errors_df["y_true"] == 1, "FN", "FP")
        errors_df.sort_values(
            "y_prob", key=lambda s: (s - DECISION_THRESHOLD).abs(), ascending=False
        ).to_csv(out_dir / f"errors_person_a_fold_{fold}.csv", index=False)

        payload = {
            "owner": "person_a",
            "fold": fold,
            "config_source": config_source,
            "feature_set": selected_set,
            "requested_k": selected_k,
            "actual_k": len(features),
            "random_seed": RANDOM_SEED,
            "positive_label": POSITIVE_LABEL,
            "decision_threshold_official": DECISION_THRESHOLD,
            "inner_cv_splits": inner_splits,
            "n_iter": n_iter,
            "inner_cv_best_macro_f1": float(search.best_score_),
            "best_params": best_params,
            "metrics_at_05": metrics_fixed,
            "threshold_tuning": {
                "metric": threshold_metric,
                "tuned_threshold_from_oof": tuned_threshold,
                "metrics_at_tuned_threshold": metrics_tuned,
            },
            "error_count_at_05": int(len(errors_df)),
        }
        (out_dir / f"best_params_person_a_fold_{fold}.json").write_text(
            json.dumps(payload, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

        summary_rows.append(
            {
                "fold": fold,
                "config_source": config_source,
                "feature_set": selected_set,
                "requested_k": selected_k,
                "actual_k": len(features),
                "inner_cv_f1": round(float(search.best_score_), 4),
                "acc_05": round(metrics_fixed["accuracy"], 4),
                "f1_05": round(metrics_fixed["macro_f1"], 4),
                "fp_05": metrics_fixed["fp"],
                "fn_05": metrics_fixed["fn"],
                "tuned_thr": tuned_threshold,
                "acc_tuned": round(metrics_tuned["accuracy"], 4),
                "f1_tuned": round(metrics_tuned["macro_f1"], 4),
                "roc_auc": round(metrics_fixed["roc_auc"], 4),
                "pr_auc": round(metrics_fixed["pr_auc"], 4),
            }
        )
        print(
            f"  Fold {fold}: Acc@0.5={metrics_fixed['accuracy']:.4f} "
            f"(FP={metrics_fixed['fp']}, FN={metrics_fixed['fn']}) "
            f"| Tuned thr={tuned_threshold:.3f} -> "
            f"Acc={metrics_tuned['accuracy']:.4f}, F1={metrics_tuned['macro_f1']:.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "tuning_person_a_summary.csv", index=False)

    return {
        "status": "ok",
        "owner": "person_a",
        "config_source": config_source,
        "folds": list(folds),
        "feature_set": selected_set,
        "requested_k": selected_k,
        "n_iter": n_iter,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "output_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 5 Hyperparameter Tuning + Error Diagnostics + Threshold Tuning "
            "(Person A)."
        )
    )
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--features-path", type=str, default=None)
    parser.add_argument(
        "--feature-set",
        type=str,
        default=None,
        choices=("consensus", "intersection", "union"),
    )
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--folds", type=str, default="0,1,2")
    parser.add_argument("--inner-splits", type=int, default=DEFAULT_INNER_SPLITS)
    parser.add_argument("--n-iter", type=int, default=DEFAULT_N_ITER)
    parser.add_argument(
        "--threshold-metric",
        type=str,
        default="macro_f1",
        choices=("macro_f1", "balanced_accuracy"),
    )
    args = parser.parse_args()

    folds_tuple = tuple(int(x.strip()) for x in args.folds.split(",") if x.strip())
    result = run_phase5_tuning_person_a(
        project_root=args.project_root,
        features_path=args.features_path,
        feature_set=args.feature_set,
        k=args.k,
        folds=folds_tuple,
        inner_splits=args.inner_splits,
        n_iter=args.n_iter,
        threshold_metric=args.threshold_metric,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()