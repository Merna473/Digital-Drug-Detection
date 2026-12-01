from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import soundfile as sf


def compute_sha256(file_path: Path) -> str:
  h = hashlib.sha256()
  with file_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def resolve_project_root() -> Path:
  here = Path(__file__).resolve()
  cwd = Path.cwd().resolve()
  for candidate in [
      cwd,
      cwd.parent,
      cwd.parent.parent,
      here.parent.parent,
      here.parent.parent.parent,
  ]:
    if (candidate / "data" / "processed" / "folds_manifest.csv").exists():
      return candidate
  raise FileNotFoundError(
      "Could not locate project root containing"
      " data/processed/folds_manifest.csv"
  )


def validate_preprocessing(sample_audio_checks: int = 200) -> None:
  project_root = resolve_project_root()
  folds_path = project_root / "data" / "processed" / "folds_manifest.csv"
  prep_manifest_path = (
      project_root / "data" / "processed" / "preprocessing_manifest.csv"
  )
  segments_dir = project_root / "data" / "interim" / "segments_10s"

  assert folds_path.exists(), f"Missing folds manifest: {folds_path}"
  assert (
      prep_manifest_path.exists()
  ), f"Missing preprocessing manifest: {prep_manifest_path}"
  assert segments_dir.exists(), f"Missing segments directory: {segments_dir}"

  folds_df = pd.read_csv(folds_path)
  prep_df = pd.read_csv(prep_manifest_path)
  actual_folds_sha = compute_sha256(folds_path)

  assert len(prep_df) > 0, "preprocessing_manifest.csv is empty"

  required_cols = {
      "source_file_path",
      "source_sha256",
      "segment_path",
      "segment_index",
      "duration_sec",
      "sample_rate",
      "channels",
      "target_lufs",
      "fold",
      "group_id",
      "label",
      "folds_manifest_sha256",
  }
  missing_cols = required_cols - set(prep_df.columns)
  assert not missing_cols, f"Missing required columns: {sorted(missing_cols)}"

  manifest_shas = set(prep_df["folds_manifest_sha256"].dropna().unique())
  assert manifest_shas == {
      actual_folds_sha
  }, "folds_manifest_sha256 mismatch with current folds_manifest.csv"

  assert prep_df["segment_path"].isna().sum() == 0, (
      "Null segment_path values found"
  )
  assert prep_df["segment_path"].nunique() == len(prep_df), (
      "Duplicate segment_path values found"
  )

  expected_paths = {
      (
          project_root / "data" / "interim" / "segments_10s" / Path(rel)
      ).resolve()
      if not Path(rel).is_absolute()
      else Path(rel).resolve()
      for rel in prep_df["segment_path"]
  }
  disk_wavs = {p.resolve() for p in segments_dir.rglob("*.wav")}

  missing_on_disk = expected_paths - disk_wavs
  orphan_on_disk = disk_wavs - expected_paths
  assert len(missing_on_disk) == 0, (
      f"Segments missing on disk: {len(missing_on_disk)}"
  )
  assert len(orphan_on_disk) == 0, (
      f"Orphan wav files on disk: {len(orphan_on_disk)}"
  )
  assert len(disk_wavs) == len(prep_df), (
      f"WAV count ({len(disk_wavs)}) != manifest rows ({len(prep_df)})"
  )

  group_folds = prep_df.groupby("group_id")["fold"].nunique()
  leaked_groups = group_folds[group_folds > 1]
  assert len(leaked_groups) == 0, (
      f"Group leakage across folds: {leaked_groups.to_dict()}"
  )

  source_folds = prep_df.groupby("source_file_path")["fold"].nunique()
  leaked_sources = source_folds[source_folds > 1]
  assert len(leaked_sources) == 0, (
      f"Source file leakage across folds: {leaked_sources.to_dict()}"
  )

  assert set(prep_df["sample_rate"].unique()) == {
      44100
  }, f"Unexpected sample rates: {prep_df['sample_rate'].unique()}"
  assert set(prep_df["channels"].unique()) == {
      2
  }, f"Unexpected channels: {prep_df['channels'].unique()}"
  assert (
      prep_df["duration_sec"] - 10.0
  ).abs().max() < 1e-6, "Unexpected segment duration"
  assert (
      prep_df["target_lufs"] - (-14.0)
  ).abs().max() < 1e-6, "Unexpected target_lufs"

  sample_n = min(sample_audio_checks, len(prep_df))
  sampled_rows = prep_df.sample(n=sample_n, random_state=42)
  rms_values: list[float] = []
  clipped_ratios: list[float] = []
  near_silent_count = 0

  for _, row in sampled_rows.iterrows():
    rel_p = Path(row["segment_path"])
    wav_p = (
        rel_p
        if rel_p.is_absolute()
        else (project_root / "data" / "interim" / "segments_10s" / rel_p)
    )
    info = sf.info(str(wav_p))
    assert (
        info.samplerate == 44100
    ), f"Audio SR mismatch in {wav_p}: {info.samplerate}"
    assert (
        info.channels == 2
    ), f"Audio channels mismatch in {wav_p}: {info.channels}"
    assert (
        abs(info.duration - 10.0) < 1e-3
    ), f"Audio duration mismatch in {wav_p}: {info.duration}"

    audio, _ = sf.read(str(wav_p), dtype="float32", always_2d=True)
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    clipped_ratio = float(np.mean(np.abs(audio) >= 0.999))
    rms_values.append(rms)
    clipped_ratios.append(clipped_ratio)
    if rms < 1e-4:
      near_silent_count += 1

  label_counts = prep_df["label"].value_counts()
  label_pcts = (prep_df["label"].value_counts(normalize=True) * 100.0).round(2)
  fold_label_table = pd.crosstab(prep_df["fold"], prep_df["label"])

  print("==========================================")
  print("PREPROCESSING VALIDATION REPORT")
  print("==========================================")
  print(f"Folds manifest rows     : {len(folds_df):,}")
  print(f"Total 10s segments      : {len(prep_df):,}")
  print(f"WAV files on disk       : {len(disk_wavs):,}")
  print(f"Unique source files     : {prep_df['source_file_path'].nunique():,}")
  print(f"Unique groups           : {prep_df['group_id'].nunique():,}")
  print(f"Sampled WAVs verified   : {sample_n}")

  print("\n[1] Data Leakage Check:")
  print(f"    Leaked groups across folds : {len(leaked_groups)}")
  print(f"    Leaked sources across folds: {len(leaked_sources)}")

  print("\n[2] Class Balance (Segments):")
  for lbl, cnt in label_counts.items():
    print(f"    {lbl:<4} : {cnt:>7,} ({label_pcts[lbl]:>5.2f}%)")
  print("\n    Segments by fold & label:")
  print(fold_label_table.to_string())

  print("\n[3] Audio Quality (Sampled):")
  print(f"    Mean RMS amplitude         : {np.mean(rms_values):.6f}")
  print(
      f"    Mean clipped sample ratio  : {np.mean(clipped_ratios) * 100.0:.4f}%"
  )
  print(f"    Near-silent segments (<1e-4): {near_silent_count}/{sample_n}")

  print("\n[DONE] 03_preprocessing_validation.py passed all checks.")


if __name__ == "__main__":
  validate_preprocessing()