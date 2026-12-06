"""
Stage 5 — Classification
Task 0: Verify Merged Features & Split Integrity Before Classification

Main function: verify_stage5_data

Input:
    data/processed/features/features_merged.parquet
    data/processed/preprocessing_manifest.csv (optional cross-check)
    data/interim/segments_10s (checked if YAMNet audio input is used)
"""

from pathlib import Path
import numpy as np
import pandas as pd


REQUIRED_ID_COLUMNS = ["segment_path", "source_file_path", "fold", "group_id", "label"]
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


def verify_stage5_data(check_audio_segments: bool = True) -> dict:
    """Verify features_merged.parquet and group-level CV integrity for Stage 5."""
    project_root = resolve_project_root()
    features_dir = project_root / "data" / "processed" / "features"

    merged_path = features_dir / "features_merged.parquet"
    st_path = features_dir / "features_stereo_freq.parquet"
    tf_path = features_dir / "features_timefreq_mod.parquet"
    manifest_path = project_root / "data" / "processed" / "preprocessing_manifest.csv"
    segments_dir = project_root / "data" / "interim" / "segments_10s"

    if not merged_path.exists():
        raise FileNotFoundError(f"Merged dataset not found: {merged_path}")

    df = pd.read_parquet(merged_path)
    if df.empty:
        raise ValueError("features_merged.parquet is empty")

    missing_ids = [col for col in REQUIRED_ID_COLUMNS if col not in df.columns]
    if missing_ids:
        raise ValueError("Missing required identifier columns: " + ", ".join(missing_ids))

    for col in REQUIRED_ID_COLUMNS:
        if df[col].isna().any():
            raise ValueError(f"Null values found in identifier column '{col}'")

    if df["segment_path"].duplicated().any():
        raise ValueError("Duplicate segment_path values found in features_merged.parquet")

    merged_mtime = merged_path.stat().st_mtime
    for src_name, src_path in [
        ("features_stereo_freq", st_path),
        ("features_timefreq_mod", tf_path),
        ("preprocessing_manifest", manifest_path),
    ]:
        if src_path.exists() and merged_mtime < src_path.stat().st_mtime:
            raise RuntimeError(
                f"{src_name} is newer than features_merged.parquet; re-run Stage 3 merge first."
            )

    if manifest_path.exists():
        manifest_df = pd.read_csv(manifest_path)
        if len(manifest_df) != len(df):
            raise ValueError(
                f"Row count mismatch with manifest: merged={len(df)}, manifest={len(manifest_df)}"
            )

    # Check group leakage across folds (critical for Grouped 5-Fold CV)
    folds_per_group = df.groupby("group_id")["fold"].nunique()
    leaked_groups = folds_per_group[folds_per_group > 1]
    if not leaked_groups.empty:
        raise ValueError(
            f"Group leakage detected: {len(leaked_groups)} group_id values appear in multiple folds"
        )

    # Check label consistency per group
    labels_per_group = df.groupby("group_id")["label"].nunique()
    mixed_label_groups = labels_per_group[labels_per_group > 1]
    if not mixed_label_groups.empty:
        raise ValueError(
            f"Inconsistent labels detected in {len(mixed_label_groups)} group_id values"
        )

    feature_cols = [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]
    if not feature_cols:
        raise ValueError("No feature columns (st_, fr_, tf_, md_) found")

    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError("Non-numeric feature columns found: " + ", ".join(non_numeric))

    numeric_matrix = df[feature_cols].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_matrix).all():
        raise ValueError("NaN or Inf values found in feature columns")

    zero_var_cols = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]

    audio_available = False
    missing_audio_sample = 0
    if check_audio_segments and segments_dir.exists():
        audio_available = True
        sample_paths = df["segment_path"].sample(n=min(200, len(df)), random_state=42)
        for rel in sample_paths:
            p = Path(str(rel))
            full_p = p if p.is_absolute() else segments_dir / p
            if not full_p.exists():
                missing_audio_sample += 1
        if missing_audio_sample > 0:
            raise FileNotFoundError(
                f"{missing_audio_sample} sampled WAV segments were not found under {segments_dir}"
            )

    st_count = sum(c.startswith("st_") for c in feature_cols)
    fr_count = sum(c.startswith("fr_") for c in feature_cols)
    tf_count = sum(c.startswith("tf_") for c in feature_cols)
    md_count = sum(c.startswith("md_") for c in feature_cols)

    print("=== Stage 5: Classification Data Verification ===")
    print(f"Project root        : {project_root}")
    print(f"Dataset             : {merged_path}")
    print(f"Total rows          : {len(df):,}")
    print(f"Total columns       : {df.shape[1]} (5 IDs + {len(feature_cols)} features)")
    print(
        f"Feature breakdown   : st={st_count}, fr={fr_count}, tf={tf_count}, md={md_count}"
    )
    print(f"Unique groups       : {df['group_id'].nunique():,}")
    print(f"Unique source files : {df['source_file_path'].nunique():,}")
    print(f"Group fold leakage  : 0 groups across multiple folds")
    print(f"Zero-variance feats : {len(zero_var_cols)}")
    print(f"Audio dir (YAMNet)  : {'OK' if audio_available else 'Not found (tabular models only)'}")

    print("\n--- Samples per Fold ---")
    print(df["fold"].value_counts().sort_index().to_string())

    print("\n--- Class Distribution ---")
    class_counts = df["label"].value_counts()
    class_pct = (df["label"].value_counts(normalize=True) * 100.0).round(2)
    summary_df = pd.DataFrame({"count": class_counts, "percent": class_pct})
    print(summary_df.to_string())

    print("\n[OK] Stage 5 verification passed. Ready for classifier training.")

    return {
        "rows": len(df),
        "features": len(feature_cols),
        "zero_variance_features": zero_var_cols,
        "audio_available": audio_available,
    }


if __name__ == "__main__":
    verify_stage5_data()