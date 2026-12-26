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
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier


# Keep these settings aligned with the supplied Person A Phase 4 script.
N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")

# Person B evaluates the upper K range: 80 through 140.
DEFAULT_K_VALUES = (80, 90, 100, 110, 120, 130, 140)
VALID_FEATURE_SETS = ("consensus", "intersection", "union")

STAGE6_DIR = Path("outputs/stage_06_feature_selection_xgboost")
PHASE3_DIR = STAGE6_DIR / "phase_3_selection"
PHASE4_OUT_DIR = STAGE6_DIR / "phase_4_selected_exp"


def _build_k_experiments(k_values: tuple[int, ...]) -> dict[str, int]:
    ordered_unique = tuple(dict.fromkeys(k_values))
    if not ordered_unique or any(k <= 0 for k in ordered_unique):
        raise ValueError(f"K values must be positive integers, got: {k_values}")
    return {f"P4TOP{k}": k for k in ordered_unique}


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
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Features dataset not found: {path}")
        return path

    candidates = [
        root / "data/processed/features/features_merged.parquet",
        root / "data/processed/features_merged.parquet",
        root / "outputs/stage_06_feature_selection_xgboost/features_merged.parquet",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        "Could not find features_merged.parquet. Pass --features-path."
    )


def _load_phase3_fold_json(phase3_dir: Path, fold: int) -> dict[str, Any]:
    path = phase3_dir / f"merged_selection_fold_{fold}.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing Phase 3 merged JSON: {path}. "
            "Phase 4 requires the merged Phase 3 JSON, not only Person B's "
            "individual selection_fold_*_person_b.json files."
        )

    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("fold", -1)) != fold:
        raise ValueError(f"Fold mismatch in {path.name}")
    return payload


def _encode_target(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=int)
    return (series.astype(str).str.strip() == POSITIVE_LABEL).astype(int).to_numpy()


def _build_xgb() -> XGBClassifier:
    # Intentionally matches the supplied Person A Phase 4 configuration.
    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        n_jobs=4,
    )


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)
    metrics: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "dd_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "dd_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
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


def run_phase4_topk_person_b(
    project_root: str | Path | None = None,
    features_path: str | None = None,
    sets_to_evaluate: tuple[str, ...] = VALID_FEATURE_SETS,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> dict[str, Any]:
    started = time.perf_counter()
    root = resolve_project_root(project_root)
    phase3_dir = root / PHASE3_DIR
    out_dir = root / PHASE4_OUT_DIR / "person_b"
    out_dir.mkdir(parents=True, exist_ok=True)

    topk_experiments = _build_k_experiments(k_values)
    df = pd.read_parquet(_find_features_dataset(root, features_path))

    required_cols = {"fold", "group_id", "label"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

    all_records: list[dict[str, Any]] = []

    for fold in range(N_SPLITS):
        payload = _load_phase3_fold_json(phase3_dir, fold)
        phase3_min_votes = payload.get("min_votes", 2)

        # Preserve Person A's outer-fold split handling and evaluation procedure.
        train_mask = df["fold"] != fold
        val_mask = df["fold"] == fold

        if "split" in df.columns:
            train_mask = train_mask & (df["split"] != "outer_test")
            val_mask = val_mask & (df["split"] != "outer_test")

        y_train = _encode_target(df.loc[train_mask, "label"])
        y_val = _encode_target(df.loc[val_mask, "label"])

        available_sets = {
            "consensus": list(payload.get("consensus_features", [])),
            "intersection": list(payload.get("intersection_features", [])),
            "union": list(payload.get("union_features", [])),
        }

        fold_results: dict[str, Any] = {}

        for set_name in sets_to_evaluate:
            if set_name not in available_sets:
                raise ValueError(f"Unknown feature set: {set_name}")

            raw_features = available_sets[set_name]
            base_features = list(
                dict.fromkeys(
                    feature
                    for feature in raw_features
                    if isinstance(feature, str)
                    and feature.startswith(FEATURE_PREFIXES)
                    and feature in df.columns
                )
            )

            for exp_id, k in topk_experiments.items():
                selected_k = base_features[:k]
                result_key = f"{set_name}_{exp_id}"

                if not selected_k:
                    record = {
                        "owner": "person_b",
                        "fold": fold,
                        "phase3_min_votes": phase3_min_votes,
                        "feature_set": set_name,
                        "experiment_id": exp_id,
                        "requested_k": k,
                        "actual_k": 0,
                        "available_features_count": len(base_features),
                        "truncated_due_to_size": True,
                        "status": "skipped_empty",
                        "decision_threshold": DECISION_THRESHOLD,
                        "accuracy": np.nan,
                        "balanced_accuracy": np.nan,
                        "macro_f1": np.nan,
                        "dd_precision": np.nan,
                        "dd_recall": np.nan,
                        "roc_auc": np.nan,
                        "pr_auc": np.nan,
                    }
                    all_records.append(record)
                    fold_results[result_key] = {
                        "status": "skipped_empty",
                        "phase3_min_votes": phase3_min_votes,
                        "requested_k": k,
                        "actual_k": 0,
                        "available_features_count": len(base_features),
                        "features": [],
                        "metrics": None,
                    }
                    continue

                model = _build_xgb()
                model.fit(df.loc[train_mask, selected_k], y_train)
                y_prob = model.predict_proba(df.loc[val_mask, selected_k])[:, 1]
                metrics = _compute_metrics(y_val, y_prob)

                record = {
                    "owner": "person_b",
                    "fold": fold,
                    "phase3_min_votes": phase3_min_votes,
                    "feature_set": set_name,
                    "experiment_id": exp_id,
                    "requested_k": k,
                    "actual_k": len(selected_k),
                    "available_features_count": len(base_features),
                    "truncated_due_to_size": len(selected_k) < k,
                    "status": "ok",
                    "decision_threshold": DECISION_THRESHOLD,
                    **metrics,
                }
                all_records.append(record)
                fold_results[result_key] = {
                    "status": "ok",
                    "phase3_min_votes": phase3_min_votes,
                    "requested_k": k,
                    "actual_k": len(selected_k),
                    "available_features_count": len(base_features),
                    "features": selected_k,
                    "metrics": metrics,
                }

        output_json = {
            "owner": "person_b",
            "fold": fold,
            "phase3_min_votes": phase3_min_votes,
            "random_seed": RANDOM_SEED,
            "positive_label": POSITIVE_LABEL,
            "decision_threshold": DECISION_THRESHOLD,
            "k_values": list(topk_experiments.values()),
            "experiments": fold_results,
        }
        (out_dir / f"topk_person_b_fold_{fold}.json").write_text(
            json.dumps(output_json, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

    results_df = pd.DataFrame(all_records)
    results_df.to_csv(out_dir / "topk_person_b_folds.csv", index=False)

    return {
        "owner": "person_b",
        "rows": len(results_df),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "output_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 4 Top-K experiments (Person B: K=80..140)."
    )
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--features-path", type=str, default=None)
    parser.add_argument(
        "--sets",
        type=str,
        default="consensus,intersection,union",
        help="Comma-separated sets from merged Phase 3 JSON: consensus,intersection,union",
    )
    parser.add_argument(
        "--ks",
        type=str,
        default="80,90,100,110,120,130,140",
        help="Comma-separated K values for Person B.",
    )
    args = parser.parse_args()

    sets_tuple = tuple(s.strip() for s in args.sets.split(",") if s.strip())
    invalid = [name for name in sets_tuple if name not in VALID_FEATURE_SETS]
    if invalid:
        raise ValueError(
            f"Unsupported feature sets: {invalid}. Allowed: {VALID_FEATURE_SETS}"
        )

    k_tuple = tuple(int(value.strip()) for value in args.ks.split(",") if value.strip())

    run_phase4_topk_person_b(
        project_root=args.project_root,
        features_path=args.features_path,
        sets_to_evaluate=sets_tuple,
        k_values=k_tuple,
    )


if __name__ == "__main__":
    main()
