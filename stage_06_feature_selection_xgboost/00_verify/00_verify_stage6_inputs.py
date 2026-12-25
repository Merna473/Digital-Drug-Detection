from __future__ import annotations

import argparse
import json
import re
import sys

from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

N_SPLITS = 5
RANDOM_SEED = 42

EXPECTED_FEATURE_COUNT = 141

EXPECTED_GROUP_COUNTS = {
    "st_": 7,
    "fr_": 27,
    "tf_": 92,
    "md_": 15,
}

FEATURE_PREFIXES = tuple(EXPECTED_GROUP_COUNTS.keys())

POSITIVE_LABEL = "DD"
NEGATIVE_LABEL = "NDD"

LABEL_MAPPING = {
    "DD": 1,
    "NDD": 0,
}

KEY_COLUMNS = [
    "segment_path",
    "source_file_path",
    "group_id",
    "fold",
]

FEATURES_RELATIVE_PATH = (
    "data/processed/features/features_merged.parquet"
)

OOF_RELATIVE_PATH = (
    "outputs/stage_05/xgboost/oof_predictions.parquet"
)

MANIFEST_RELATIVE_PATH = (
    "data/processed/folds_manifest.csv"
)

DEFAULT_OUTPUT_DIR = (
    "outputs/stage_06_feature_selection_xgboost"
)


# ============================================================
# GENERAL HELPERS
# ============================================================

def resolve_project_root() -> Path:
    """
    The script is expected to be located inside:
    project/stage_06_feature_selection_xgboost/
    """

    return Path(__file__).resolve().parent.parent.parent


def normalize_path(value) -> str:
    """
    Normalize file paths for cross-platform comparison.

    - Convert backslashes to forward slashes.
    - Remove surrounding whitespace.
    - Normalize repeated separators.
    - Use lowercase for Windows-compatible comparison.
    """

    if pd.isna(value):
        return ""

    value = str(value).strip()

    if not value:
        return ""

    value = value.replace("\\", "/")
    value = re.sub(r"/+", "/", value)

    return value.lower()


def normalize_identifier(value) -> str:
    if pd.isna(value):
        return ""

    return str(value).strip()


def normalize_fold(value):
    if pd.isna(value):
        return None

    try:
        return int(value)
    except (ValueError, TypeError):
        return str(value).strip()


def json_safe(value):
    """
    Convert numpy and pandas values into JSON-compatible values.
    """

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, list):
        return [json_safe(v) for v in value]

    if isinstance(value, tuple):
        return [json_safe(v) for v in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if pd.isna(value) if np.isscalar(value) else False:
        return None

    return value


def load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Required reference file not found: {path}"
        )

    suffix = path.suffix.lower()

    if suffix == ".parquet":
        return pd.read_parquet(path)

    if suffix == ".csv":
        return pd.read_csv(path)

    raise ValueError(
        f"Unsupported file format: {path.suffix}"
    )


def add_issue(report: dict, message: str):
    report.setdefault("errors", []).append(message)


# ============================================================
# FEATURE DATASET
# ============================================================

def detect_target_column(df: pd.DataFrame) -> str | None:

    candidates = [
        "label",
        "target",
        "class",
        "y",
    ]

    for column in candidates:
        if column in df.columns:
            return column

    return None


def detect_feature_columns(
    df: pd.DataFrame,
    target_column: str | None,
) -> list[str]:

    excluded = set(KEY_COLUMNS)

    if target_column:
        excluded.add(target_column)

    features = []

    for column in df.columns:

        if column in excluded:
            continue

        if str(column).startswith(FEATURE_PREFIXES):
            features.append(column)

    return features


def map_target_labels(series: pd.Series) -> pd.Series:
    """
    Convert DD/NDD or binary labels into 1/0.
    """

    result = []

    for value in series:

        if pd.isna(value):
            result.append(np.nan)
            continue

        if isinstance(value, (int, float, np.integer, np.floating)):
            if float(value) in (0.0, 1.0):
                result.append(int(value))
            else:
                result.append(np.nan)
            continue

        label = str(value).strip().upper()

        if label in LABEL_MAPPING:
            result.append(LABEL_MAPPING[label])

        elif label in ("0", "0.0"):
            result.append(0)

        elif label in ("1", "1.0"):
            result.append(1)

        else:
            result.append(np.nan)

    return pd.Series(
        result,
        index=series.index,
        dtype="float64",
    )


def validate_target(
    df: pd.DataFrame,
    target_column: str | None,
) -> dict:

    result = {
        "passed": False,
        "column": target_column,
        "distribution": {},
        "invalid_values": 0,
        "missing_values": 0,
    }

    if target_column is None:
        result["message"] = "Target column not found."
        return result

    target = df[target_column]

    mapped = map_target_labels(target)

    result["distribution"] = (
        target.value_counts(dropna=False)
        .astype(int)
        .to_dict()
    )

    result["missing_values"] = int(target.isna().sum())

    result["invalid_values"] = int(mapped.isna().sum())

    valid_classes = set(mapped.dropna().astype(int).unique())

    result["passed"] = (
        result["missing_values"] == 0
        and result["invalid_values"] == 0
        and valid_classes == {0, 1}
    )

    return result


def validate_features(
    df: pd.DataFrame,
    feature_columns: list[str],
) -> dict:

    result = {
        "passed": False,
        "feature_count": len(feature_columns),
        "expected_feature_count": EXPECTED_FEATURE_COUNT,
        "groups": {},
        "null_values": 0,
        "infinite_values": 0,
        "non_numeric_columns": [],
    }

    for prefix, expected_count in EXPECTED_GROUP_COUNTS.items():

        actual = [
            col for col in feature_columns
            if str(col).startswith(prefix)
        ]

        result["groups"][prefix] = {
            "actual": len(actual),
            "expected": expected_count,
            "passed": len(actual) == expected_count,
        }

    if feature_columns:

        feature_df = df[feature_columns]

        non_numeric = [
            col
            for col in feature_columns
            if not pd.api.types.is_numeric_dtype(
                feature_df[col]
            )
        ]

        result["non_numeric_columns"] = non_numeric

        numeric_df = feature_df.select_dtypes(
            include=[np.number]
        )

        result["null_values"] = int(
            numeric_df.isna().sum().sum()
        )

        result["infinite_values"] = int(
            np.isinf(
                numeric_df.to_numpy(dtype=float)
            ).sum()
        )

    groups_passed = all(
        group["passed"]
        for group in result["groups"].values()
    )

    result["passed"] = (
        len(feature_columns) == EXPECTED_FEATURE_COUNT
        and groups_passed
        and result["null_values"] == 0
        and result["infinite_values"] == 0
        and len(result["non_numeric_columns"]) == 0
    )

    return result


def validate_dataset_keys(df: pd.DataFrame) -> dict:

    result = {
        "passed": False,
        "missing_columns": [],
        "null_counts": {},
        "duplicate_segments": 0,
    }

    result["missing_columns"] = [
        col for col in KEY_COLUMNS
        if col not in df.columns
    ]

    for column in KEY_COLUMNS:

        if column in df.columns:
            result["null_counts"][column] = int(
                df[column].isna().sum()
            )

    if "segment_path" in df.columns:

        normalized = df["segment_path"].map(
            normalize_path
        )

        result["duplicate_segments"] = int(
            normalized.duplicated().sum()
        )

    result["passed"] = (
        len(result["missing_columns"]) == 0
        and all(v == 0 for v in result["null_counts"].values())
        and result["duplicate_segments"] == 0
    )

    return result


# ============================================================
# FOLD STRUCTURAL VALIDATION
# ============================================================

def validate_folds(df: pd.DataFrame) -> dict:

    result = {
        "passed": False,
        "fold_values": [],
        "fold_distribution": {},
        "groups_per_fold": {},
        "group_leakage": 0,
        "class_presence_per_fold": {},
    }

    required = [
        "fold",
        "group_id",
        "label",
    ]

    if any(col not in df.columns for col in required):
        result["message"] = (
            "Cannot validate folds: required columns missing."
        )
        return result

    folds = pd.to_numeric(
        df["fold"],
        errors="coerce",
    )

    result["fold_values"] = sorted(
        folds.dropna().unique().astype(int).tolist()
    )

    result["fold_distribution"] = {
        str(int(k)): int(v)
        for k, v in folds.value_counts().sort_index().items()
        if pd.notna(k)
    }

    for fold in result["fold_values"]:

        fold_df = df.loc[folds == fold]

        result["groups_per_fold"][str(fold)] = int(
            fold_df["group_id"].nunique()
        )

        mapped = map_target_labels(fold_df["label"])

        result["class_presence_per_fold"][str(fold)] = (
            sorted(
                mapped.dropna().astype(int).unique().tolist()
            )
        )

    group_fold_counts = (
        df.groupby("group_id")["fold"]
        .nunique()
    )

    result["group_leakage"] = int(
        (group_fold_counts > 1).sum()
    )

    classes_valid = all(
        values == [0, 1]
        for values in result[
            "class_presence_per_fold"
        ].values()
    )

    result["passed"] = (
        result["fold_values"] == list(range(N_SPLITS))
        and result["group_leakage"] == 0
        and classes_valid
        and folds.notna().all()
    )

    return result


# ============================================================
# SAMPLE-LEVEL STAGE 05 OOF VERIFICATION
# ============================================================

def compare_sample_level(
    features_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    target_column: str,
) -> dict:

    result = {
        "passed": False,
        "features_rows": len(features_df),
        "oof_rows": len(oof_df),
        "matched_samples": 0,
        "missing_from_oof": 0,
        "missing_from_features": 0,
        "duplicate_feature_segments": 0,
        "duplicate_oof_segments": 0,
        "fold_mismatches": 0,
        "group_mismatches": 0,
        "source_path_mismatches": 0,
        "target_mismatches": 0,
        "model_names": [],
    }

    required_features = [
        "segment_path",
        "source_file_path",
        "group_id",
        "fold",
        target_column,
    ]

    required_oof = [
        "segment_path",
        "source_file_path",
        "group_id",
        "fold",
        "y_true",
    ]

    missing_features_columns = [
        c for c in required_features
        if c not in features_df.columns
    ]

    missing_oof_columns = [
        c for c in required_oof
        if c not in oof_df.columns
    ]

    result["missing_features_columns"] = (
        missing_features_columns
    )

    result["missing_oof_columns"] = missing_oof_columns

    if missing_features_columns or missing_oof_columns:
        result["message"] = (
            "Required columns are missing from the comparison."
        )
        return result

    features = features_df[required_features].copy()

    oof = oof_df[required_oof].copy()

    features["_key"] = features["segment_path"].map(
        normalize_path
    )

    oof["_key"] = oof["segment_path"].map(
        normalize_path
    )

    result["duplicate_feature_segments"] = int(
        features["_key"].duplicated().sum()
    )

    result["duplicate_oof_segments"] = int(
        oof["_key"].duplicated().sum()
    )

    if (
        result["duplicate_feature_segments"] > 0
        or result["duplicate_oof_segments"] > 0
    ):
        result["message"] = (
            "Duplicate segment paths prevent one-to-one comparison."
        )
        return result

    features = features.rename(
        columns={
            "fold": "fold_features",
            "group_id": "group_features",
            "source_file_path": "source_features",
            target_column: "target_features",
        }
    )

    oof = oof.rename(
        columns={
            "fold": "fold_oof",
            "group_id": "group_oof",
            "source_file_path": "source_oof",
            "y_true": "target_oof",
        }
    )

    merged = features.merge(
        oof,
        on="_key",
        how="outer",
        indicator=True,
        suffixes=("_features", "_oof"),
    )

    result["matched_samples"] = int(
        (merged["_merge"] == "both").sum()
    )

    result["missing_from_oof"] = int(
        (merged["_merge"] == "left_only").sum()
    )

    result["missing_from_features"] = int(
        (merged["_merge"] == "right_only").sum()
    )

    matched = merged.loc[
        merged["_merge"] == "both"
    ].copy()

    def compare_column(left, right):
        left_values = left.map(normalize_identifier)
        right_values = right.map(normalize_identifier)

        return int(
            (left_values != right_values).sum()
        )

    result["fold_mismatches"] = compare_column(
        matched["fold_features"].map(normalize_fold),
        matched["fold_oof"].map(normalize_fold),
    )

    result["group_mismatches"] = compare_column(
        matched["group_features"],
        matched["group_oof"],
    )

    result["source_path_mismatches"] = compare_column(
        matched["source_features"].map(normalize_path),
        matched["source_oof"].map(normalize_path),
    )

    feature_target = map_target_labels(
        matched["target_features"]
    )

    oof_target = map_target_labels(
        matched["target_oof"]
    )

    result["target_mismatches"] = int(
        (
            feature_target.isna()
            | oof_target.isna()
            | (feature_target != oof_target)
        ).sum()
    )

    if "model_name" in oof_df.columns:

        result["model_names"] = sorted(
            oof_df["model_name"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    result["passed"] = (
        result["matched_samples"] == len(features_df)
        and result["matched_samples"] == len(oof_df)
        and result["missing_from_oof"] == 0
        and result["missing_from_features"] == 0
        and result["duplicate_feature_segments"] == 0
        and result["duplicate_oof_segments"] == 0
        and result["fold_mismatches"] == 0
        and result["group_mismatches"] == 0
        and result["source_path_mismatches"] == 0
        and result["target_mismatches"] == 0
    )

    return result


# ============================================================
# SOURCE-LEVEL MANIFEST VERIFICATION
# ============================================================

def compare_manifest(
    features_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
) -> dict:

    result = {
        "passed": False,
        "manifest_rows": len(manifest_df),
        "accepted_manifest_rows": 0,
        "unique_manifest_sources": 0,
        "unique_feature_sources": 0,
        "duplicate_manifest_paths": 0,
        "sources_with_multiple_groups": 0,
        "sources_with_multiple_folds": 0,
        "matched_sources": 0,
        "missing_from_manifest": 0,
        "missing_from_features": 0,
        "group_mismatches": 0,
        "fold_mismatches": 0,
    }

    required_features = [
        "source_file_path",
        "group_id",
        "fold",
    ]

    required_manifest = [
        "file_path",
        "group_id",
        "fold",
        "status",
    ]

    missing_features = [
        c for c in required_features
        if c not in features_df.columns
    ]

    missing_manifest = [
        c for c in required_manifest
        if c not in manifest_df.columns
    ]

    result["missing_features_columns"] = missing_features
    result["missing_manifest_columns"] = missing_manifest

    if missing_features or missing_manifest:
        result["message"] = (
            "Required columns are missing from the manifest comparison."
        )
        return result

    manifest = manifest_df.copy()

    accepted_mask = (
        manifest["status"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "accepted"
    )

    manifest = manifest.loc[accepted_mask].copy()

    result["accepted_manifest_rows"] = len(manifest)

    manifest["_source_key"] = manifest["file_path"].map(
        normalize_path
    )

    features = features_df.copy()

    features["_source_key"] = (
        features["source_file_path"]
        .map(normalize_path)
    )

    manifest = manifest[
        manifest["_source_key"] != ""
    ].copy()

    features = features[
        features["_source_key"] != ""
    ].copy()

    result["duplicate_manifest_paths"] = int(
        manifest["_source_key"].duplicated().sum()
    )

    # Check whether one source has conflicting group IDs/folds.
    manifest_group_counts = (
        manifest.groupby("_source_key")["group_id"]
        .nunique()
    )

    manifest_fold_counts = (
        manifest.groupby("_source_key")["fold"]
        .nunique()
    )

    result["sources_with_multiple_groups"] = int(
        (manifest_group_counts > 1).sum()
    )

    result["sources_with_multiple_folds"] = int(
        (manifest_fold_counts > 1).sum()
    )

    # Build one row per source in both datasets.
    manifest_sources = (
        manifest[
            ["_source_key", "group_id", "fold"]
        ]
        .drop_duplicates("_source_key")
        .rename(
            columns={
                "group_id": "group_manifest",
                "fold": "fold_manifest",
            }
        )
    )

    feature_sources = (
        features[
            ["_source_key", "group_id", "fold"]
        ]
        .drop_duplicates("_source_key")
        .rename(
            columns={
                "group_id": "group_features",
                "fold": "fold_features",
            }
        )
    )

    result["unique_manifest_sources"] = len(
        manifest_sources
    )

    result["unique_feature_sources"] = len(
        feature_sources
    )

    merged = feature_sources.merge(
        manifest_sources,
        on="_source_key",
        how="outer",
        indicator=True,
    )

    result["matched_sources"] = int(
        (merged["_merge"] == "both").sum()
    )

    result["missing_from_manifest"] = int(
        (merged["_merge"] == "left_only").sum()
    )

    result["missing_from_features"] = int(
        (merged["_merge"] == "right_only").sum()
    )

    matched = merged.loc[
        merged["_merge"] == "both"
    ].copy()

    result["group_mismatches"] = int(
        (
            matched["group_features"].map(normalize_identifier)
            != matched["group_manifest"].map(normalize_identifier)
        ).sum()
    )

    result["fold_mismatches"] = int(
        (
            matched["fold_features"].map(normalize_fold)
            != matched["fold_manifest"].map(normalize_fold)
        ).sum()
    )

    result["passed"] = (
        result["unique_manifest_sources"] > 0
        and result["unique_feature_sources"] > 0
        and result["unique_manifest_sources"]
        == result["unique_feature_sources"]
        and result["duplicate_manifest_paths"] == 0
        and result["sources_with_multiple_groups"] == 0
        and result["sources_with_multiple_folds"] == 0
        and result["matched_sources"]
        == result["unique_feature_sources"]
        and result["missing_from_manifest"] == 0
        and result["missing_from_features"] == 0
        and result["group_mismatches"] == 0
        and result["fold_mismatches"] == 0
    )

    return result


# ============================================================
# MAIN VERIFICATION PIPELINE
# ============================================================

def verify_stage6_inputs(
    project_root: Path,
    features_path: Path,
    oof_path: Path,
    manifest_path: Path,
    output_json: Path,
) -> dict:

    report = {
        "stage": "Stage 06 — Feature Selection using XGBoost",
        "phase": "Phase 0 — Input Verification",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "project_root": str(project_root),
        "status": "FAILED",
        "checks": {},
        "errors": [],
    }

    report["files"] = {
        "features": str(features_path),
        "stage_05_oof": str(oof_path),
        "folds_manifest": str(manifest_path),
    }

    # --------------------------------------------------------
    # 1. Load files
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("STAGE 06 — PHASE 0 INPUT VERIFICATION")
    print("=" * 65)

    try:

        print("\n[1] Loading feature dataset...")

        features_df = load_table(features_path)

        print(
            f"    Features rows: {len(features_df):,}"
        )

        print("\n[2] Loading Stage 05 OOF reference...")

        oof_df = load_table(oof_path)

        print(
            f"    OOF rows: {len(oof_df):,}"
        )

        print("\n[3] Loading folds manifest...")

        manifest_df = load_table(manifest_path)

        print(
            f"    Manifest rows: {len(manifest_df):,}"
        )

    except Exception as exc:

        add_issue(report, str(exc))

        report["status"] = "FAILED"

        report["report_path"] = str(output_json)

        output_json.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_json.write_text(
            json.dumps(
                json_safe(report),
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        return report

    report["dataset"] = {
        "rows": len(features_df),
        "columns": len(features_df.columns),
        "column_names": features_df.columns.tolist(),
    }

    # --------------------------------------------------------
    # 2. Dataset key integrity
    # --------------------------------------------------------

    print("\n[4] Dataset key integrity...")

    keys_report = validate_dataset_keys(features_df)

    report["dataset_keys"] = keys_report

    report["checks"]["dataset_keys"] = (
        keys_report["passed"]
    )

    print(
        f"    Passed: {keys_report['passed']}"
    )

    # --------------------------------------------------------
    # 3. Target validation
    # --------------------------------------------------------

    print("\n[5] Target validation...")

    target_column = detect_target_column(features_df)

    target_report = validate_target(
        features_df,
        target_column,
    )

    report["target"] = target_report

    report["checks"]["target"] = (
        target_report["passed"]
    )

    print(
        f"    Target: {target_column}"
    )

    print(
        f"    Passed: {target_report['passed']}"
    )

    # --------------------------------------------------------
    # 4. Feature validation
    # --------------------------------------------------------

    print("\n[6] Feature validation...")

    feature_columns = detect_feature_columns(
        features_df,
        target_column,
    )

    feature_report = validate_features(
        features_df,
        feature_columns,
    )

    report["features"] = feature_report

    report["checks"]["features"] = (
        feature_report["passed"]
    )

    print(
        f"    Feature count: {len(feature_columns)}"
    )

    print(
        f"    Passed: {feature_report['passed']}"
    )

    # --------------------------------------------------------
    # 5. Fold structural validation
    # --------------------------------------------------------

    print("\n[7] Fold structural validation...")

    fold_report = validate_folds(features_df)

    report["folds"] = fold_report

    report["checks"]["fold_structure"] = (
        fold_report["passed"]
    )

    print(
        f"    Fold values: {fold_report['fold_values']}"
    )

    print(
        f"    Group leakage: {fold_report['group_leakage']}"
    )

    print(
        f"    Passed: {fold_report['passed']}"
    )

    # --------------------------------------------------------
    # 6. Stage 05 sample-level comparison
    # --------------------------------------------------------

    print("\n[8] Stage 05 sample-level verification...")

    if target_column is not None:

        sample_report = compare_sample_level(
            features_df,
            oof_df,
            target_column,
        )

    else:

        sample_report = {
            "passed": False,
            "message": "Target column not found.",
        }

    report["stage_05_reference"] = sample_report

    report["checks"]["stage_05_sample_reference"] = (
        sample_report["passed"]
    )

    print(
        f"    Matched samples: "
        f"{sample_report.get('matched_samples', 0):,}"
    )

    print(
        f"    Missing from OOF: "
        f"{sample_report.get('missing_from_oof', 0):,}"
    )

    print(
        f"    Missing from features: "
        f"{sample_report.get('missing_from_features', 0):,}"
    )

    print(
        f"    Fold mismatches: "
        f"{sample_report.get('fold_mismatches', 0):,}"
    )

    print(
        f"    Group mismatches: "
        f"{sample_report.get('group_mismatches', 0):,}"
    )

    print(
        f"    Source mismatches: "
        f"{sample_report.get('source_path_mismatches', 0):,}"
    )

    print(
        f"    Target mismatches: "
        f"{sample_report.get('target_mismatches', 0):,}"
    )

    print(
        f"    Passed: {sample_report['passed']}"
    )

    # --------------------------------------------------------
    # 7. Manifest source-level comparison
    # --------------------------------------------------------

    print("\n[9] Folds manifest source-level verification...")

    manifest_report = compare_manifest(
        features_df,
        manifest_df,
    )

    report["manifest_reference"] = manifest_report

    report["checks"]["manifest_source_reference"] = (
        manifest_report["passed"]
    )

    print(
        f"    Unique manifest sources: "
        f"{manifest_report['unique_manifest_sources']:,}"
    )

    print(
        f"    Unique feature sources: "
        f"{manifest_report['unique_feature_sources']:,}"
    )

    print(
        f"    Matched sources: "
        f"{manifest_report['matched_sources']:,}"
    )

    print(
        f"    Missing from manifest: "
        f"{manifest_report['missing_from_manifest']:,}"
    )

    print(
        f"    Missing from features: "
        f"{manifest_report['missing_from_features']:,}"
    )

    print(
        f"    Group mismatches: "
        f"{manifest_report['group_mismatches']:,}"
    )

    print(
        f"    Fold mismatches: "
        f"{manifest_report['fold_mismatches']:,}"
    )

    print(
        f"    Passed: {manifest_report['passed']}"
    )

    # --------------------------------------------------------
    # 8. Final status
    # --------------------------------------------------------

    all_passed = (
        len(report["checks"]) > 0
        and all(report["checks"].values())
        and len(report["errors"]) == 0
    )

    report["status"] = (
        "PASSED" if all_passed else "FAILED"
    )

    report["summary"] = {
        "total_checks": len(report["checks"]),
        "passed_checks": sum(
            bool(v) for v in report["checks"].values()
        ),
        "failed_checks": sum(
            not bool(v) for v in report["checks"].values()
        ),
        "all_passed": all_passed,
    }

    # Add report path BEFORE saving JSON.
    report["report_path"] = str(output_json)

    output_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_json.write_text(
        json.dumps(
            json_safe(report),
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # 9. Console summary
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("VERIFICATION SUMMARY")
    print("=" * 65)

    for check_name, passed in report["checks"].items():

        status = "PASS" if passed else "FAIL"

        print(
            f"{check_name:<35} {status}"
        )

    print("-" * 65)

    print(
        f"Total checks: {report['summary']['total_checks']}"
    )

    print(
        f"Passed:       {report['summary']['passed_checks']}"
    )

    print(
        f"Failed:       {report['summary']['failed_checks']}"
    )

    print("-" * 65)

    print(
        f"OVERALL STATUS: {report['status']}"
    )

    print(
        f"Report saved: {output_json}"
    )

    print("=" * 65 + "\n")

    return report


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Complete Stage 06 Phase 0 input verification."
        )
    )

    parser.add_argument(
        "--features-path",
        type=str,
        default=FEATURES_RELATIVE_PATH,
    )

    parser.add_argument(
        "--oof-reference",
        type=str,
        default=OOF_RELATIVE_PATH,
    )

    parser.add_argument(
        "--manifest-reference",
        type=str,
        default=MANIFEST_RELATIVE_PATH,
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default=(
            f"{DEFAULT_OUTPUT_DIR}/verify_report.json"
        ),
    )

    args = parser.parse_args()

    project_root = resolve_project_root()

    features_path = Path(args.features_path)

    oof_path = Path(args.oof_reference)

    manifest_path = Path(args.manifest_reference)

    output_json = Path(args.output_json)

    if not features_path.is_absolute():
        features_path = project_root / features_path

    if not oof_path.is_absolute():
        oof_path = project_root / oof_path

    if not manifest_path.is_absolute():
        manifest_path = project_root / manifest_path

    if not output_json.is_absolute():
        output_json = project_root / output_json

    report = verify_stage6_inputs(
        project_root=project_root,
        features_path=features_path,
        oof_path=oof_path,
        manifest_path=manifest_path,
        output_json=output_json,
    )

    if report["status"] != "PASSED":
        sys.exit(1)

    sys.exit(0)


if __name__ == "__main__":
    main()
