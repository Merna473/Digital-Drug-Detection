from __future__ import annotations

import argparse
import json
import time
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

STAGE6_DIR = Path("outputs/stage_06_feature_selection_xgboost")
PHASE3_DIR = STAGE6_DIR / "phase_3_selection"
PERSON_A_DIR = PHASE3_DIR / "person_a"
PERSON_B_DIR = PHASE3_DIR / "person_b"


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


def _validate_features(features: list[str], label: str, fold: int) -> list[str]:
    cleaned = [str(f) for f in features]
    if len(cleaned) != len(set(cleaned)):
        raise ValueError(f"Fold {fold} ({label}): duplicate features detected.")
    bad = sorted({f for f in cleaned if not f.startswith(FEATURE_PREFIXES)})
    if bad:
        raise ValueError(f"Fold {fold} ({label}): invalid prefixes {bad[:10]}.")
    return cleaned


def _load_person_a_fold(person_a_dir: Path, fold: int) -> dict[str, Any]:
    path = person_a_dir / f"selected_features_fold_{fold}.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Person A Phase 3 file: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("fold", -1)) != fold:
        raise ValueError(f"Person A fold mismatch in {path.name}.")

    methods = payload.get("methods", {})
    imp_feats = _validate_features(
        methods.get("importance_based", {}).get("selected_features", []),
        "person_a_importance",
        fold,
    )
    perm_feats = _validate_features(
        methods.get("permutation_based", {}).get("selected_features", []),
        "person_a_permutation",
        fold,
    )
    combined = payload.get("selected_features")
    if combined is None:
        combined = list(dict.fromkeys(imp_feats + perm_feats))
    combined = _validate_features(combined, "person_a_combined", fold)

    return {
        "path": str(path),
        "combined": combined,
        "importance": imp_feats,
        "permutation": perm_feats,
    }


def _load_person_b_fold(person_b_dir: Path, fold: int) -> dict[str, Any]:
    path = person_b_dir / f"selection_fold_{fold}_person_b.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing Person B Phase 3 file: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("fold", -1)) != fold:
        raise ValueError(f"Person B fold mismatch in {path.name}.")

    partition = payload.get("selection_partition")
    if partition != "outer_training_only":
        raise ValueError(
            f"Fold {fold}: Person B selection_partition must be 'outer_training_only', got {partition!r}."
        )

    shap_feats = _validate_features(
        payload.get("shap_based_selection", {}).get("selected_features", []),
        "person_b_shap",
        fold,
    )
    rfe_feats = _validate_features(
        payload.get("rfe_selection", {}).get("selected_features", []),
        "person_b_rfe",
        fold,
    )
    combined = list(dict.fromkeys(shap_feats + rfe_feats))

    return {
        "path": str(path),
        "combined": combined,
        "shap": shap_feats,
        "rfe": rfe_feats,
        "rfecv_best_inner_cv_balanced_accuracy": payload.get(
            "rfecv_best_inner_cv_balanced_accuracy"
        ),
        "train_sample_count": payload.get("train_sample_count"),
        "outer_test_sample_count": payload.get("outer_test_sample_count"),
    }


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return (len(a & b) / len(union)) if union else 0.0


def _mean_pairwise_jaccard(sets: list[set[str]]) -> float:
    scores = [
        _jaccard(sets[i], sets[j])
        for i in range(len(sets))
        for j in range(i + 1, len(sets))
    ]
    return float(np.mean(scores)) if scores else 0.0


def run_merge_phase3_selection(
    project_root: str | Path | None = None,
    min_votes: int = 2,
    fallback_to_union_if_empty: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    root = resolve_project_root(project_root)
    phase3_dir = root / PHASE3_DIR
    person_a_dir = root / PERSON_A_DIR
    person_b_dir = root / PERSON_B_DIR
    phase3_dir.mkdir(parents=True, exist_ok=True)

    fold_summaries: dict[str, Any] = {}
    consensus_sets: list[set[str]] = []
    union_sets: list[set[str]] = []

    for fold in range(N_SPLITS):
        a = _load_person_a_fold(person_a_dir, fold)
        b = _load_person_b_fold(person_b_dir, fold)

        sources = {
            "a_importance": set(a["importance"]),
            "a_permutation": set(a["permutation"]),
            "b_shap": set(b["shap"]),
            "b_rfe": set(b["rfe"]),
        }
        all_features = sorted(set().union(*sources.values()))

        ordered_union = list(
            dict.fromkeys(a["combined"] + b["combined"])
        )
        set_a = set(a["combined"])
        set_b = set(b["combined"])
        intersection = [f for f in ordered_union if f in (set_a & set_b)]

        vote_rows = []
        for feat in all_features:
            votes = sum(1 for s in sources.values() if feat in s)
            in_a = feat in set_a
            in_b = feat in set_b
            vote_rows.append(
                {
                    "fold": fold,
                    "feature": feat,
                    "feature_prefix": feat.split("_", 1)[0] + "_",
                    "votes": votes,
                    "in_person_a": in_a,
                    "in_person_b": in_b,
                    "in_a_importance": feat in sources["a_importance"],
                    "in_a_permutation": feat in sources["a_permutation"],
                    "in_b_shap": feat in sources["b_shap"],
                    "in_b_rfe": feat in sources["b_rfe"],
                }
            )

        votes_df = pd.DataFrame(vote_rows).sort_values(
            ["votes", "in_person_a", "in_person_b", "feature"],
            ascending=[False, False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)

        consensus = [
            row["feature"]
            for row in vote_rows
            if int(row["votes"]) >= min_votes
        ]
        used_fallback = False
        if not consensus and fallback_to_union_if_empty:
            consensus = ordered_union
            used_fallback = True

        # Preserve deterministic order from ordered_union
        consensus_set = set(consensus)
        consensus = [f for f in ordered_union if f in consensus_set]

        votes_df["selected_consensus"] = votes_df["feature"].isin(consensus_set)
        votes_df.to_parquet(phase3_dir / f"merged_selection_fold_{fold}.parquet", index=False)

        jaccard_ab = _jaccard(set_a, set_b)
        fold_payload = {
            "phase": "phase_3_selection_merged",
            "fold": fold,
            "random_seed": RANDOM_SEED,
            "positive_label": POSITIVE_LABEL,
            "decision_threshold": DECISION_THRESHOLD,
            "min_votes": min_votes,
            "used_union_fallback": used_fallback,
            "person_a_count": len(set_a),
            "person_b_count": len(set_b),
            "intersection_count": len(intersection),
            "union_count": len(ordered_union),
            "consensus_count": len(consensus),
            "jaccard_person_a_vs_person_b": jaccard_ab,
            "prefix_counts_consensus": {
                p: sum(f.startswith(p) for f in consensus) for p in FEATURE_PREFIXES
            },
            "intersection_features": intersection,
            "consensus_features": consensus,
            "union_features": ordered_union,
            "person_b_meta": {
                "rfecv_best_inner_cv_balanced_accuracy": b["rfecv_best_inner_cv_balanced_accuracy"],
                "train_sample_count": b["train_sample_count"],
                "outer_test_sample_count": b["outer_test_sample_count"],
            },
        }
        (phase3_dir / f"merged_selection_fold_{fold}.json").write_text(
            json.dumps(fold_payload, indent=4, ensure_ascii=False),
            encoding="utf-8",
        )

        consensus_sets.append(set(consensus))
        union_sets.append(set(ordered_union))
        fold_summaries[f"fold_{fold}"] = {
            "person_a_count": len(set_a),
            "person_b_count": len(set_b),
            "intersection_count": len(intersection),
            "union_count": len(ordered_union),
            "consensus_count": len(consensus),
            "jaccard_a_vs_b": jaccard_ab,
            "used_union_fallback": used_fallback,
        }
        print(
            f"[Phase 3 - Merge] Fold {fold}: A={len(set_a)}, B={len(set_b)}, "
            f"inter={len(intersection)}, consensus={len(consensus)}, "
            f"union={len(ordered_union)}, jaccard(A,B)={jaccard_ab:.4f}",
            flush=True,
        )

    manifest = {
        "phase": "phase_3_selection_merged",
        "n_splits": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "positive_label": POSITIVE_LABEL,
        "decision_threshold": DECISION_THRESHOLD,
        "min_votes": min_votes,
        "consensus_mean_pairwise_jaccard": _mean_pairwise_jaccard(consensus_sets),
        "union_mean_pairwise_jaccard": _mean_pairwise_jaccard(union_sets),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "folds": fold_summaries,
    }
    (phase3_dir / "phase3_merged_manifest.json").write_text(
        json.dumps(manifest, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge Stage 6 Phase 3 selections from Person A and Person B."
    )
    parser.add_argument("--project-root", type=str, default=None)
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--no-union-fallback", action="store_true")
    args = parser.parse_args()

    run_merge_phase3_selection(
        project_root=args.project_root,
        min_votes=args.min_votes,
        fallback_to_union_if_empty=not args.no_union_fallback,
    )


if __name__ == "__main__":
    main()