"""
Stage 3 — Feature Merging and Validation
Task 3: Merge Stereo/Frequency and Time-Frequency/Modulation Features

Main function: run_merge_and_validate_features

Inputs:
    data/processed/features/features_stereo_freq.parquet
    data/processed/features/features_timefreq_mod.parquet
    data/processed/preprocessing_manifest.csv (optional fallback for source_file_path)

Output:
    data/processed/features/features_merged.parquet
"""

from pathlib import Path

import numpy as np
import pandas as pd


ID_COLUMNS = ["segment_path", "source_file_path", "fold", "group_id", "label"]
COMPARE_COLUMNS = ["fold", "group_id", "label"]
FEATURE_PREFIXES = ("st_", "fr_", "tf_", "md_")


def resolve_project_root() -> Path:
    """Find the project root from this file or the current working folder."""
    here = Path(__file__).resolve()

    candidates = [
        here.parent.parent,
        Path.cwd().resolve(),
        Path.cwd().resolve().parent,
        Path.cwd().resolve().parent.parent,
    ]

    for candidate in candidates:
        features_dir = candidate / "data" / "processed" / "features"
        if features_dir.exists():
            return candidate

    raise FileNotFoundError(
        "Could not find project root containing data/processed/features"
    )


def normalize_path_series(series: pd.Series) -> pd.Series:
    """Normalize relative path separators and whitespace for reliable alignment."""
    return (
        series.astype(str)
        .str.replace("\\", "/", regex=False)
        .str.strip()
    )


def fill_missing_source_file_path(
    merged_df: pd.DataFrame,
    st_df: pd.DataFrame,
    tf_df: pd.DataFrame,
    project_root: Path,
) -> pd.DataFrame:
    """Populate source_file_path from available sources if any entries are missing."""
    source_series = pd.Series(pd.NA, index=merged_df.index, dtype="object")

    for df in (tf_df, st_df):
        if "source_file_path" in df.columns:
            norm_keys = normalize_path_series(df["segment_path"])
            lookup = dict(zip(norm_keys, df["source_file_path"]))
            mapped = merged_df["_align_key"].map(lookup)
            source_series = source_series.combine_first(mapped)

    manifest_path = project_root / "data" / "processed" / "preprocessing_manifest.csv"
    if manifest_path.exists() and source_series.isna().any():
        manifest_df = pd.read_csv(manifest_path)
        if "segment_path" in manifest_df.columns:
            source_col = None
            for candidate_col in (
                "source_file_path",
                "source_path",
                "original_file",
                "file_path",
                "audio_path",
            ):
                if candidate_col in manifest_df.columns:
                    source_col = candidate_col
                    break

            if source_col is not None:
                manifest_keys = normalize_path_series(manifest_df["segment_path"])
                manifest_lookup = dict(zip(manifest_keys, manifest_df[source_col]))
                manifest_mapped = merged_df["_align_key"].map(manifest_lookup)
                source_series = source_series.combine_first(manifest_mapped)

    merged_df["source_file_path"] = source_series
    return merged_df


def validate_single_dataset(df: pd.DataFrame, name: str) -> None:
    """Validate basic integrity of one feature table."""
    if df.empty:
        raise ValueError(f"{name} is empty")

    if "segment_path" not in df.columns:
        raise ValueError(f"{name} is missing required column 'segment_path'")

    if df["segment_path"].isna().any():
        raise ValueError(f"{name} contains missing segment_path values")

    if df["segment_path"].duplicated().any():
        raise ValueError(f"{name} contains duplicate segment_path values")

    numeric_columns = df.select_dtypes(include=[np.number]).columns
    if len(numeric_columns) > 0:
        numeric_values = df[numeric_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric_values).all():
            raise ValueError(f"{name} contains NaN or Inf in numeric columns")


def run_merge_and_validate_features() -> pd.DataFrame:
    """Merge stereo/frequency and time-frequency/modulation features and validate."""
    project_root = resolve_project_root()
    features_dir = project_root / "data" / "processed" / "features"

    st_path = features_dir / "features_stereo_freq.parquet"
    tf_path = features_dir / "features_timefreq_mod.parquet"
    output_path = features_dir / "features_merged.parquet"

    if not st_path.exists():
        raise FileNotFoundError(f"Stereo/Frequency file not found: {st_path}")

    if not tf_path.exists():
        raise FileNotFoundError(f"TimeFreq/Modulation file not found: {tf_path}")

    st_df = pd.read_parquet(st_path)
    tf_df = pd.read_parquet(tf_path)

    validate_single_dataset(st_df, "features_stereo_freq")
    validate_single_dataset(tf_df, "features_timefreq_mod")

    if len(st_df) != len(tf_df):
        raise ValueError(
            f"Row count mismatch: stereo_freq={len(st_df)}, timefreq_mod={len(tf_df)}"
        )

    st_df = st_df.copy()
    tf_df = tf_df.copy()
    st_df["_align_key"] = normalize_path_series(st_df["segment_path"])
    tf_df["_align_key"] = normalize_path_series(tf_df["segment_path"])

    if set(st_df["_align_key"]) != set(tf_df["_align_key"]):
        raise ValueError("segment_path sets do not match between feature files")

    st_aligned = st_df.set_index("_align_key").loc[tf_df["_align_key"]].reset_index()

    for col in COMPARE_COLUMNS:
        if col in st_aligned.columns and col in tf_df.columns:
            st_vals = st_aligned[col].astype(str).to_numpy()
            tf_vals = tf_df[col].astype(str).to_numpy()
            mismatches = int(np.sum(st_vals != tf_vals))
            if mismatches > 0:
                raise ValueError(
                    f"Identifier mismatch in column '{col}': {mismatches} rows differ"
                )

    st_feature_cols = [c for c in st_aligned.columns if c.startswith(("st_", "fr_"))]
    tf_feature_cols = [c for c in tf_df.columns if c.startswith(("tf_", "md_"))]

    overlap_features = set(st_feature_cols).intersection(tf_feature_cols)
    if overlap_features:
        raise ValueError(f"Overlapping feature column names: {sorted(overlap_features)}")

    if not st_feature_cols:
        raise ValueError("No stereo/frequency feature columns (st_/fr_) found")

    if not tf_feature_cols:
        raise ValueError("No time-frequency/modulation feature columns (tf_/md_) found")

    merged_df = pd.DataFrame({"_align_key": tf_df["_align_key"]})

    for col in ("segment_path", "fold", "group_id", "label"):
        if col in tf_df.columns:
            merged_df[col] = tf_df[col].to_numpy()
        elif col in st_aligned.columns:
            merged_df[col] = st_aligned[col].to_numpy()
        else:
            raise ValueError(f"Required identifier column '{col}' missing in both files")

    merged_df = fill_missing_source_file_path(
        merged_df=merged_df,
        st_df=st_aligned,
        tf_df=tf_df,
        project_root=project_root,
    )

    for col in st_feature_cols:
        merged_df[col] = st_aligned[col].to_numpy()

    for col in tf_feature_cols:
        merged_df[col] = tf_df[col].to_numpy()

    merged_df = merged_df.drop(columns=["_align_key"])

    ordered_cols = ID_COLUMNS + [
        c for c in merged_df.columns if c.startswith(FEATURE_PREFIXES)
    ]
    merged_df = merged_df[ordered_cols]

    if len(merged_df) != len(tf_df):
        raise RuntimeError("Merged row count changed unexpectedly")

    if merged_df["segment_path"].isna().any() or merged_df["segment_path"].duplicated().any():
        raise RuntimeError("Merged segment_path has missing or duplicate values")

    numeric_cols = merged_df.select_dtypes(include=[np.number]).columns
    numeric_values = merged_df[numeric_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Merged dataset contains NaN or Inf in numeric columns")

    features_dir.mkdir(parents=True, exist_ok=True)
    merged_df.to_parquet(output_path, index=False)

    print("=== Stage 3: Feature Merge and Validation ===")
    print(f"Stereo/Freq features   : {len(st_feature_cols)}")
    print(f"TimeFreq/Mod features  : {len(tf_feature_cols)}")
    print(f"Total merged features  : {len(st_feature_cols) + len(tf_feature_cols)}")
    print(f"Final dataset shape    : {merged_df.shape}")
    print(f"Missing source_file_path: {int(merged_df['source_file_path'].isna().sum())}")
    print(f"Saved merged dataset   : {output_path}")

    return merged_df


if __name__ == "__main__":
    run_merge_and_validate_features()