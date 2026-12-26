from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ============================================================
# Stage 6 - Phase 3 - Person A
# Permutation-based & Importance-based Feature Selection
# Inside each Training Fold (Zero Outer Test Leakage)
# ============================================================

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5

FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")
EXPECTED_FEATURE_COUNT = 141

DEFAULT_REDUNDANCY_THRESHOLD = 0.90
DEFAULT_MIN_GAIN = 0.0
DEFAULT_MIN_PERMUTATION = 0.0

STAGE6_DIR = Path("outputs/stage_06_feature_selection_xgboost")
PHASE2_DIR = STAGE6_DIR / "phase_2_importance"
PHASE3_DIR = STAGE6_DIR / "phase_3_selection"
OUTPUT_DIR = PHASE3_DIR / "person_a"


# ============================================================
# 1. PROJECT PATHS (NO HARDCODED PATHS)
# ============================================================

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

    raise FileNotFoundError(
        "Could not locate project root automatically. Pass --project-root explicitly."
    )


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


# ============================================================
# 2. PHASE 2 INPUT LOADING
# ============================================================

def load_phase2_manifest(phase2_dir: Path) -> dict[str, Any] | None:
    path = phase2_dir / "phase2_merged_manifest.json"
    if not path.is_file():
        return None

    with path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    expected = {
        "n_splits": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "positive_label": POSITIVE_LABEL,
    }
    for key, expected_value in expected.items():
        if key in manifest and manifest[key] != expected_value:
            raise ValueError(
                f"Phase 2 manifest mismatch for {key}: "
                f"expected {expected_value!r}, got {manifest[key]!r}."
            )

    manifest_count = manifest.get("expected_feature_count")
    if manifest_count is not None and int(manifest_count) != EXPECTED_FEATURE_COUNT:
        raise ValueError("Phase 2 manifest feature-count mismatch.")

    return manifest


def load_phase2_fold(phase2_dir: Path, fold: int) -> tuple[pd.DataFrame, Path]:
    candidates = [
        phase2_dir / f"importance_fold_{fold}.parquet",
        phase2_dir / "person_a" / f"importance_person_a_fold_{fold}.parquet",
    ]
    for path in candidates:
        if path.is_file():
            return pd.read_parquet(path), path

    raise FileNotFoundError(
        f"Could not find Phase 2 importance for fold {fold}. "
        + " | ".join(str(path) for path in candidates)
    )


# ============================================================
# 3. IMPORTANCE VALIDATION
# ============================================================

def resolve_gain_column(frame: pd.DataFrame) -> str | None:
    for col in ("gain_importance", "xgb_gain_importance", "gain"):
        if col in frame.columns:
            return col
    return None


def resolve_permutation_column(frame: pd.DataFrame) -> str | None:
    for col in (
        "permutation_importance_mean",
        "perm_importance_mean",
        "permutation_importance",
    ):
        if col in frame.columns:
            return col
    return None


def validate_fold_importance(frame: pd.DataFrame, fold: int) -> tuple[set[str], str, str]:
    if "feature" not in frame.columns:
        raise KeyError(f"Fold {fold}: missing required 'feature' column.")

    gain_col = resolve_gain_column(frame)
    if gain_col is None:
        raise KeyError(f"Fold {fold}: missing Gain importance column.")

    perm_col = resolve_permutation_column(frame)
    if perm_col is None:
        raise KeyError(
            f"Fold {fold}: Permutation Importance column is missing. "
            "Person A requires both Importance (Gain) and Permutation."
        )

    if frame["feature"].isna().any():
        raise ValueError(f"Fold {fold}: null feature names found.")

    feature_names = frame["feature"].astype(str)
    if feature_names.duplicated().any():
        dups = feature_names[feature_names.duplicated()].tolist()
        raise ValueError(f"Fold {fold}: duplicate features: {dups[:10]}")

    if len(frame) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Fold {fold}: expected {EXPECTED_FEATURE_COUNT} features, found {len(frame)}."
        )

    invalid_prefixes = sorted(
        name for name in feature_names if not name.startswith(FEATURE_PREFIXES)
    )
    if invalid_prefixes:
        raise ValueError(f"Fold {fold}: unexpected feature prefixes: {invalid_prefixes[:10]}")

    gain = pd.to_numeric(frame[gain_col], errors="coerce").to_numpy(float)
    if not np.isfinite(gain).all() or (gain < 0).any():
        raise ValueError(f"Fold {fold}: invalid or negative Gain values in '{gain_col}'.")

    perm = pd.to_numeric(frame[perm_col], errors="coerce").to_numpy(float)
    if not np.isfinite(perm).all():
        raise ValueError(f"Fold {fold}: non-finite Permutation values in '{perm_col}'.")

    if "fold" in frame.columns:
        fold_values = pd.to_numeric(frame["fold"], errors="raise").astype(int)
        if set(fold_values.unique()) != {fold}:
            raise ValueError(f"Fold {fold}: fold column mismatch.")

    return set(feature_names), gain_col, perm_col


# ============================================================
# 4. OPTIONAL PAIRWISE REDUNDANCY
# ============================================================

def load_pairwise_correlations(
    phase2_dir: Path,
    fold: int,
) -> tuple[dict[tuple[str, str], float], str]:
    pairs_path = phase2_dir / "pearson_pairs" / f"pearson_pairs_fold_{fold}.parquet"
    if not pairs_path.is_file():
        return {}, "unavailable"

    pairs = pd.read_parquet(pairs_path)
    if not {"feature", "related_feature"}.issubset(pairs.columns):
        return {}, "unavailable_invalid_schema"

    corr_col = None
    abs_mode = False
    for col, is_abs in (
        ("abs_pearson_correlation", True),
        ("pearson_correlation", False),
        ("abs_spearman_correlation", True),
        ("spearman_correlation", False),
    ):
        if col in pairs.columns:
            corr_col = col
            abs_mode = is_abs
            break

    if corr_col is None:
        return {}, "unavailable_invalid_schema"

    vals = pd.to_numeric(pairs[corr_col], errors="coerce").to_numpy(float)
    if not np.isfinite(vals).all():
        raise ValueError(f"Fold {fold}: invalid correlation values.")
    if not abs_mode:
        vals = np.abs(vals)

    if "fold" in pairs.columns:
        fold_values = pd.to_numeric(pairs["fold"], errors="raise").astype(int)
        if set(fold_values.unique()) != {fold}:
            raise ValueError(f"Fold {fold}: incorrect correlation fold.")

    pair_map: dict[tuple[str, str], float] = {}
    for left, right, value in zip(
        pairs["feature"].astype(str),
        pairs["related_feature"].astype(str),
        vals,
    ):
        if left == right:
            continue
        key = tuple(sorted((left, right)))
        pair_map[key] = max(pair_map.get(key, 0.0), float(value))

    return pair_map, corr_col


def _apply_redundancy_filter(
    ordered_features: list[str],
    pair_map: dict[tuple[str, str], float],
    redundancy_threshold: float,
    ensure_prefix_coverage: bool,
) -> tuple[list[str], list[dict[str, Any]]]:
    if not pair_map:
        return list(ordered_features), []

    selected: list[str] = []
    skipped: list[dict[str, Any]] = []

    def is_redundant(candidate: str, current: list[str]) -> tuple[bool, str | None, float]:
        if not current:
            return False, None, 0.0
        best_feat = None
        best_corr = 0.0
        for chosen in current:
            corr = pair_map.get(tuple(sorted((candidate, chosen))), 0.0)
            if corr > best_corr:
                best_corr = corr
                best_feat = chosen
        return best_corr >= redundancy_threshold, best_feat, float(best_corr)

    if ensure_prefix_coverage:
        for prefix in FEATURE_PREFIXES:
            candidates = [f for f in ordered_features if f.startswith(prefix)]
            for candidate in candidates:
                redundant, related, corr = is_redundant(candidate, selected)
                if not redundant:
                    selected.append(candidate)
                    break
                skipped.append({
                    "feature": candidate,
                    "related_to": related,
                    "abs_correlation": corr,
                    "stage": "prefix_coverage",
                })

    for candidate in ordered_features:
        if candidate in selected:
            continue
        redundant, related, corr = is_redundant(candidate, selected)
        if redundant:
            skipped.append({
                "feature": candidate,
                "related_to": related,
                "abs_correlation": corr,
                "stage": "ranked_fill",
            })
            continue
        selected.append(candidate)

    return selected, skipped


# ============================================================
# 5. SEPARATE SELECTION METHODS (PERSON A)
# ============================================================

def select_importance_based(
    frame: pd.DataFrame,
    gain_col: str,
    min_gain: float,
    pair_map: dict[tuple[str, str], float],
    redundancy_threshold: float,
    ensure_prefix_coverage: bool,
) -> tuple[list[str], list[dict[str, Any]]]:
    work = frame[["feature", gain_col]].copy()
    work["feature"] = work["feature"].astype(str)
    work["gain"] = pd.to_numeric(work[gain_col], errors="raise").astype(float)

    eligible = (
        work.loc[work["gain"] >= min_gain]
        .sort_values(["gain", "feature"], ascending=[False, True], kind="mergesort")
    )
    ordered = eligible["feature"].tolist()
    return _apply_redundancy_filter(
        ordered_features=ordered,
        pair_map=pair_map,
        redundancy_threshold=redundancy_threshold,
        ensure_prefix_coverage=ensure_prefix_coverage,
    )


def select_permutation_based(
    frame: pd.DataFrame,
    perm_col: str,
    min_permutation: float,
    pair_map: dict[tuple[str, str], float],
    redundancy_threshold: float,
    ensure_prefix_coverage: bool,
) -> tuple[list[str], list[dict[str, Any]]]:
    work = frame[["feature", perm_col]].copy()
    work["feature"] = work["feature"].astype(str)
    work["perm"] = pd.to_numeric(work[perm_col], errors="raise").astype(float)

    eligible = (
        work.loc[work["perm"] >= min_permutation]
        .sort_values(["perm", "feature"], ascending=[False, True], kind="mergesort")
    )
    ordered = eligible["feature"].tolist()
    return _apply_redundancy_filter(
        ordered_features=ordered,
        pair_map=pair_map,
        redundancy_threshold=redundancy_threshold,
        ensure_prefix_coverage=ensure_prefix_coverage,
    )


# ============================================================
# 6. MAIN PHASE 3 RUNNER
# ============================================================

def run_phase3_selection_person_a(
    project_root: str | Path | None = None,
    redundancy_threshold: float = DEFAULT_REDUNDANCY_THRESHOLD,
    min_gain: float = DEFAULT_MIN_GAIN,
    min_permutation: float = DEFAULT_MIN_PERMUTATION,
    ensure_prefix_coverage: bool = True,
    require_redundancy: bool = False,
) -> dict[int, list[str]]:
    if not (0.0 <= redundancy_threshold <= 1.0):
        raise ValueError("redundancy_threshold must be in [0.0, 1.0].")

    started = time.perf_counter()
    root = resolve_project_root(project_root)
    phase2_dir = root / PHASE2_DIR
    output_dir = root / OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_phase2_manifest(phase2_dir)
    if manifest is None:
        print(
            "[Phase 3 - Person A] INFO: phase2_merged_manifest.json not found; "
            "proceeding with per-fold validation.",
            flush=True,
        )

    selected_by_fold: dict[int, list[str]] = {}
    fold_payloads: dict[int, dict[str, Any]] = {}
    reference_features: set[str] | None = None

    for fold in range(N_SPLITS):
        frame, source_path = load_phase2_fold(phase2_dir, fold)
        fold_features, gain_col, perm_col = validate_fold_importance(frame, fold)

        if reference_features is None:
            reference_features = fold_features
        elif fold_features != reference_features:
            raise ValueError(f"Fold {fold}: feature set differs from Fold 0.")

        pair_map, redundancy_source = load_pairwise_correlations(phase2_dir, fold)
        if not pair_map and require_redundancy:
            raise FileNotFoundError(
                f"Fold {fold}: pairwise correlation data is required but unavailable."
            )
        if not pair_map:
            print(
                f"[Phase 3 - Person A] WARNING: Fold {fold}: pairwise correlations "
                "unavailable; redundancy filter skipped.",
                flush=True,
            )

        importance_selected, importance_skipped = select_importance_based(
            frame=frame,
            gain_col=gain_col,
            min_gain=min_gain,
            pair_map=pair_map,
            redundancy_threshold=redundancy_threshold,
            ensure_prefix_coverage=ensure_prefix_coverage,
        )

        permutation_selected, permutation_skipped = select_permutation_based(
            frame=frame,
            perm_col=perm_col,
            min_permutation=min_permutation,
            pair_map=pair_map,
            redundancy_threshold=redundancy_threshold,
            ensure_prefix_coverage=ensure_prefix_coverage,
        )

        # Union preserving deterministic order (importance first, then permutation)
        combined_selected = list(dict.fromkeys(importance_selected + permutation_selected))
        selected_by_fold[fold] = combined_selected

        fold_payloads[fold] = {
            "phase": "phase_3_selection",
            "owner": "person_a",
            "fold": int(fold),
            "random_seed": RANDOM_SEED,
            "positive_label": POSITIVE_LABEL,
            "decision_threshold": DECISION_THRESHOLD,
            "selection_partition": "training_fold_only_phase2_importance",
            "source_file": str(source_path.relative_to(root)),
            "input_feature_count": EXPECTED_FEATURE_COUNT,
            "methods": {
                "importance_based": {
                    "column": gain_col,
                    "min_threshold": float(min_gain),
                    "selected_count": len(importance_selected),
                    "selected_features": importance_selected,
                    "skipped_by_redundancy_count": len(importance_skipped),
                    "skipped_by_redundancy": importance_skipped,
                },
                "permutation_based": {
                    "column": perm_col,
                    "min_threshold": float(min_permutation),
                    "selected_count": len(permutation_selected),
                    "selected_features": permutation_selected,
                    "skipped_by_redundancy_count": len(permutation_skipped),
                    "skipped_by_redundancy": permutation_skipped,
                },
            },
            "selected_feature_count": len(combined_selected),
            "selected_features": combined_selected,
            "audit": {
                "redundancy_source": redundancy_source,
                "redundancy_threshold": float(redundancy_threshold),
                "redundancy_filter_applied": bool(pair_map),
                "prefix_coverage_enabled": bool(ensure_prefix_coverage),
                "prefix_counts_selected": {
                    prefix: sum(f.startswith(prefix) for f in combined_selected)
                    for prefix in FEATURE_PREFIXES
                },
            },
        }

        print(
            f"[Phase 3 - Person A] Fold {fold}: "
            f"importance={len(importance_selected)}, "
            f"permutation={len(permutation_selected)}, "
            f"combined={len(combined_selected)}, "
            f"redundancy={redundancy_source}",
            flush=True,
        )

    # Stability across folds (computed on combined & per-method sets)
    def mean_jaccard(sets: list[set[str]]) -> tuple[float, list[float]]:
        scores: list[float] = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                union = len(sets[i] | sets[j])
                inter = len(sets[i] & sets[j])
                scores.append(inter / union if union else 0.0)
        return (float(np.mean(scores)) if scores else 0.0), scores

    comb_mean, comb_scores = mean_jaccard([set(selected_by_fold[f]) for f in range(N_SPLITS)])
    imp_mean, _ = mean_jaccard(
        [set(fold_payloads[f]["methods"]["importance_based"]["selected_features"]) for f in range(N_SPLITS)]
    )
    perm_mean, _ = mean_jaccard(
        [set(fold_payloads[f]["methods"]["permutation_based"]["selected_features"]) for f in range(N_SPLITS)]
    )

    stability_summary = {
        "combined_mean_pairwise_jaccard": comb_mean,
        "combined_pairwise_jaccard_scores": comb_scores,
        "importance_mean_pairwise_jaccard": imp_mean,
        "permutation_mean_pairwise_jaccard": perm_mean,
    }

    for fold in range(N_SPLITS):
        payload = fold_payloads[fold]
        payload["stability"] = stability_summary
        out_path = output_dir / f"selected_features_fold_{fold}.json"
        with out_path.open("w", encoding="utf-8") as file:
            json.dump(
                _sanitize_for_json(payload),
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

    elapsed = time.perf_counter() - started
    print("\n" + "=" * 60)
    print("PHASE 3 - PERSON A COMPLETED")
    print("=" * 60)
    for fold in range(N_SPLITS):
        print(f"  Fold {fold}: {len(selected_by_fold[fold])} features")
    print(f"Mean Pairwise Jaccard (combined): {comb_mean:.4f}")
    print(f"Elapsed: {elapsed:.2f}s | Output: {output_dir}")
    print("=" * 60)

    return selected_by_fold


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 6 Phase 3 - Person A: Importance & Permutation Feature Selection."
    )
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--redundancy-threshold", type=float, default=DEFAULT_REDUNDANCY_THRESHOLD)
    parser.add_argument("--min-gain", type=float, default=DEFAULT_MIN_GAIN)
    parser.add_argument("--min-permutation", type=float, default=DEFAULT_MIN_PERMUTATION)
    parser.add_argument("--no-prefix-coverage", action="store_true")
    parser.add_argument("--require-redundancy", action="store_true")
    args = parser.parse_args()

    run_phase3_selection_person_a(
        project_root=args.project_root,
        redundancy_threshold=args.redundancy_threshold,
        min_gain=args.min_gain,
        min_permutation=args.min_permutation,
        ensure_prefix_coverage=not args.no_prefix_coverage,
        require_redundancy=args.require_redundancy,
    )


if __name__ == "__main__":
    main()