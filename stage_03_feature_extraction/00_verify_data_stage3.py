from datetime import datetime
import hashlib
from pathlib import Path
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
      here.parent,
      here.parent.parent,
      here.parent.parent.parent,
  ]:
    if (candidate / "data" / "processed" / "folds_manifest.csv").exists():
      return candidate
  raise FileNotFoundError(
      "Could not locate project root containing"
      " data/processed/folds_manifest.csv"
  )


def verify_stage3_input_data(
    sample_audio_checks: int = 100, expected_lufs: float = -23.0
) -> None:
  project_root = resolve_project_root()
  folds_path = project_root / "data" / "processed" / "folds_manifest.csv"
  prep_path = project_root / "data" / "processed" / "preprocessing_manifest.csv"
  segments_dir = project_root / "data" / "interim" / "segments_10s"

  assert folds_path.exists(), f"Missing folds_manifest.csv: {folds_path}"
  assert prep_path.exists(), f"Missing preprocessing_manifest.csv: {prep_path}"
  assert segments_dir.exists(), f"Missing segments_10s directory: {segments_dir}"

  folds_df = pd.read_csv(folds_path)
  prep_df = pd.read_csv(prep_path)
  actual_folds_sha = compute_sha256(folds_path)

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
  assert not missing_cols, f"Missing columns in preprocessing manifest: {sorted(missing_cols)}"
  assert len(prep_df) > 0, "preprocessing_manifest.csv is empty."

  # 1. Verify manifest provenance
  manifest_shas = set(prep_df["folds_manifest_sha256"].dropna().unique())
  assert manifest_shas == {
      actual_folds_sha
  }, "folds_manifest_sha256 does not match current folds_manifest.csv!"

  # 2. Verify audio parameters & target LUFS (-23.0)
  assert set(prep_df["sample_rate"].unique()) == {
      44100
  }, f"Unexpected sample_rate: {prep_df['sample_rate'].unique()}"
  assert set(prep_df["channels"].unique()) == {
      2
  }, f"Unexpected channels: {prep_df['channels'].unique()}"
  assert (
      prep_df["duration_sec"] - 10.0
  ).abs().max() < 1e-6, "Unexpected segment duration (expected 10.0s)"
  assert (
      prep_df["target_lufs"] - expected_lufs
  ).abs().max() < 1e-6, f"Expected target_lufs={expected_lufs}, got {prep_df['target_lufs'].unique()}"

  # 3. Verify no fold leakage
  assert prep_df["segment_path"].isna().sum() == 0, "Null segment_path found."
  assert prep_df["segment_path"].nunique() == len(prep_df), "Duplicate segment_path found."

  group_folds = prep_df.groupby("group_id")["fold"].nunique()
  leaked_groups = group_folds[group_folds > 1]
  assert len(leaked_groups) == 0, f"Group leakage across folds: {leaked_groups.to_dict()}"

  source_folds = prep_df.groupby("source_file_path")["fold"].nunique()
  leaked_sources = source_folds[source_folds > 1]
  assert len(leaked_sources) == 0, f"Source leakage across folds: {leaked_sources.to_dict()}"

  # 4. Verify disk files match manifest
  expected_files = {
      (segments_dir / Path(rel)).resolve()
      if not Path(rel).is_absolute()
      else Path(rel).resolve()
      for rel in prep_df["segment_path"]
  }
  disk_wavs = {p.resolve() for p in segments_dir.rglob("*.wav")}

  assert len(expected_files - disk_wavs) == 0, f"Missing wav files: {len(expected_files - disk_wavs)}"
  assert len(disk_wavs - expected_files) == 0, f"Orphan wav files: {len(disk_wavs - expected_files)}"
  assert len(disk_wavs) == len(prep_df), "Disk wav count != manifest rows."

  # 5. Sample actual audio headers & basic signal integrity
  n_check = min(sample_audio_checks, len(prep_df))
  sampled = prep_df.sample(n=n_check, random_state=42)
  rms_vals = []
  for _, row in sampled.iterrows():
    rel_p = Path(row["segment_path"])
    wav_p = rel_p if rel_p.is_absolute() else (segments_dir / rel_p)
    info = sf.info(str(wav_p))
    assert info.samplerate == 44100, f"SR mismatch in {wav_p}: {info.samplerate}"
    assert info.channels == 2, f"Channels mismatch in {wav_p}: {info.channels}"
    assert abs(info.duration - 10.0) < 1e-3, f"Duration mismatch in {wav_p}: {info.duration}"
    audio, _ = sf.read(str(wav_p), dtype="float32", always_2d=True)
    rms_vals.append(float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))))

  prep_mtime = datetime.fromtimestamp(prep_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
  print("==========================================================")
  print("  STAGE 3 INPUT DATA VERIFICATION REPORT")
  print("==========================================================")
  print(f"Project root            : {project_root}")
  print(f"Folds rows              : {len(folds_df):,}")
  print(f"Preprocessing manifest  : {prep_path}")
  print(f"Prep last modified      : {prep_mtime}")
  print(f"Target LUFS             : {expected_lufs:.1f} LUFS (Verified)")
  print(f"Total 10s segments      : {len(prep_df):,}")
  print(f"WAV files on disk       : {len(disk_wavs):,}")
  print(f"Unique groups           : {prep_df['group_id'].nunique():,}")
  print(f"Leaked groups / sources : {len(leaked_groups)} / {len(leaked_sources)}")
  print("Class distribution:")
  for lbl, cnt in prep_df["label"].value_counts().items():
    pct = cnt / len(prep_df) * 100.0
    print(f"  - {lbl:<4}: {cnt:>7,} ({pct:.2f}%)")
  print(f"Sampled WAVs checked    : {n_check} | Mean RMS: {np.mean(rms_vals):.6f}")
  print("----------------------------------------------------------")
  print("[PASS] Ready to start Stage 3 (Hybrid Feature Extraction).")
  print("==========================================================\n")


if __name__ == "__main__":
  verify_stage3_input_data()