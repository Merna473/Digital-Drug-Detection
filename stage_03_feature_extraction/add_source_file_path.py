"""
Add `source_file_path` to features_stereo_freq.parquet WITHOUT redoing the
2-hour extraction.

The Stage 3 PDF requires these inherited columns, in this order:
    segment_path, source_file_path, fold, group_id, label
followed by the st_* and fr_* features.

How it works:
    * `source_file_path` is read from data/processed/preprocessing_manifest.csv
      and matched to each row by `segment_path` (a unique key).
    * Before changing anything it checks that every segment_path exists in the
      manifest and that fold / group_id / label agree with the manifest.
      If anything is wrong, it stops and the file stays untouched.
    * A backup of the original file is saved first:
          features_stereo_freq_backup_before_source_path.parquet

Run from the project root:
    py stage_03_feature_extraction/add_source_file_path.py
"""

from pathlib import Path
import shutil

import pandas as pd

META_ORDER = ["segment_path", "source_file_path", "fold", "group_id", "label"]


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parent.parent,
        Path.cwd().resolve(),
        Path.cwd().resolve().parent,
    ]
    for candidate in candidates:
        if (candidate / "data" / "processed" / "preprocessing_manifest.csv").exists():
            return candidate
    raise FileNotFoundError("Could not find data/processed/preprocessing_manifest.csv")


def add_source_file_path(features: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    for name, table in [("features file", features), ("manifest", manifest)]:
        if "segment_path" not in table.columns:
            raise ValueError(f"The {name} has no segment_path column.")
        if table["segment_path"].duplicated().any():
            raise ValueError(f"The {name} has duplicate segment_path values.")

    if "source_file_path" not in manifest.columns:
        raise ValueError(
            "The manifest has no 'source_file_path' column. Its columns are: "
            f"{list(manifest.columns)}. Send this list to Claude."
        )

    if len(features) != len(manifest):
        raise ValueError(
            f"Row counts differ: features={len(features):,}, manifest={len(manifest):,}"
        )

    lookup = manifest.set_index("segment_path")

    not_found = ~features["segment_path"].isin(lookup.index)
    if not_found.any():
        raise ValueError(
            f"{int(not_found.sum()):,} segment_path values are not in the manifest."
        )

    for column in ["fold", "group_id", "label"]:
        if column not in lookup.columns:
            continue
        from_manifest = features["segment_path"].map(lookup[column]).astype(str)
        same = features[column].astype(str).to_numpy() == from_manifest.to_numpy()
        if not same.all():
            raise ValueError(
                f"Column '{column}' differs from the manifest in {int((~same).sum()):,} rows. "
                "Nothing was changed."
            )

    source = features["segment_path"].map(lookup["source_file_path"])
    if source.isna().any():
        raise ValueError("Some source_file_path values are empty in the manifest.")

    result = features.copy()
    result["source_file_path"] = source.to_numpy()

    ordered = [c for c in META_ORDER if c in result.columns]
    rest = [c for c in result.columns if c not in ordered]
    return result[ordered + rest]


def main():
    root = resolve_project_root()
    features_dir = root / "data" / "processed" / "features"
    features_path = features_dir / "features_stereo_freq.parquet"
    manifest_path = root / "data" / "processed" / "preprocessing_manifest.csv"

    features = pd.read_parquet(features_path)
    print("Columns now (first 6):", list(features.columns[:6]))

    if "source_file_path" in features.columns:
        print("\nThe file ALREADY has source_file_path. Nothing to do.")
        return

    manifest = pd.read_csv(manifest_path)
    result = add_source_file_path(features, manifest)

    backup_path = features_dir / "features_stereo_freq_backup_before_source_path.parquet"
    temp_path = features_dir / "features_stereo_freq_new.tmp"

    shutil.copy2(features_path, backup_path)
    result.to_parquet(temp_path, index=False)
    temp_path.replace(features_path)

    print(f"\nDone. Rows: {len(result):,}, columns: {len(result.columns)}")
    print(f"Backup of the old file: {backup_path.name}")
    print("\nFirst columns now:", list(result.columns[:6]))
    print(result[["segment_path", "source_file_path", "fold", "group_id", "label"]]
          .head(5).to_string(index=False))


if __name__ == "__main__":
    main()