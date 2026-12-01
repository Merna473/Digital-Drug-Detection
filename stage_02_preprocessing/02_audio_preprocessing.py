from datetime import datetime
import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd

TARGET_SR = 44100
TARGET_CHANNELS = 2
TARGET_LUFS = -14.0
SEGMENT_DURATION_SEC = 10.0
SEGMENT_SAMPLES = int(TARGET_SR * SEGMENT_DURATION_SEC)
RANDOM_SEED = 42


def resolve_project_root() -> Path:
  cwd = Path.cwd().resolve()
  for candidate in [cwd, cwd.parent, cwd.parent.parent]:
    if (candidate / "data" / "processed" / "folds_manifest.csv").exists():
      return candidate
  raise FileNotFoundError(
      "Could not locate project root containing"
      " data/processed/folds_manifest.csv"
  )


def _compute_file_sha256(file_path: Path) -> str:
  hasher = hashlib.sha256()
  with file_path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
      hasher.update(chunk)
  return hasher.hexdigest()


def _verify_fresh_dataset_state(
    folds_manifest_path: Path, df: pd.DataFrame
) -> str:
  assert (
      folds_manifest_path.exists()
  ), f"Missing folds manifest: {folds_manifest_path}"

  stat = folds_manifest_path.stat()
  manifest_sha256 = _compute_file_sha256(folds_manifest_path)
  modified_str = datetime.fromtimestamp(stat.st_mtime).strftime(
      "%Y-%m-%d %H:%M:%S"
  )

  required_cols = {"file_path", "fold", "group_id", "label"}
  missing_cols = required_cols - set(df.columns)
  assert (
      not missing_cols
  ), f"Missing required columns in folds manifest: {missing_cols}"

  assert len(df) > 0, "Folds manifest is empty."
  assert df["fold"].nunique() > 1, "Folds manifest does not contain multiple folds."

  if "is_duplicate" in df.columns:
    assert not bool(
        df["is_duplicate"].astype(bool).any()
    ), "Duplicate rows detected in folds manifest."
  if "status" in df.columns:
    assert (
        df["status"].astype(str).str.lower() == "accepted"
    ).all(), "Non-accepted status rows detected in folds manifest."
  if "channels" in df.columns:
    assert (
        df["channels"].astype(int) == TARGET_CHANNELS
    ).all(), "Non-stereo rows detected in folds manifest."

  print("[INFO] Verifying fresh dataset & manifest provenance...")
  print(f"       Manifest path : {folds_manifest_path}")
  print(f"       Last modified : {modified_str}  |  Size: {stat.st_size:,} bytes")
  print(f"       Manifest SHA256: {manifest_sha256[:16]}...")
  print(
      f"       Rows: {len(df):,}  |  Folds: {sorted(df['fold'].unique().tolist())}  |  "
      f"Unique groups: {df['group_id'].nunique():,}"
  )
  print(
      f"       Labels: DD={(df['label'] == 'DD').sum():,}  |  "
      f"NDD={(df['label'] == 'NDD').sum():,}\n"
  )

  return manifest_sha256


def _build_search_bases(project_root: Path, df: pd.DataFrame) -> list[Path]:
  bases: list[Path] = []
  home = Path.home()

  env_dirs: list[Path] = []
  for var_name in ("DIGITAL_DRUG_RAW_DIR", "RAW_DATA_DIR"):
    val = os.environ.get(var_name, "").strip()
    if val:
      env_dirs.append(Path(val))

  candidates = [
      *env_dirs,
      project_root,
      project_root.parent,
      project_root / "data",
      project_root / "data" / "raw",
      project_root.parent / "data",
      project_root.parent / "data" / "raw",
      home / "Documents" / "archive",
      home / "Documents" / "archive" / "digital-drug-music",
      home / ".cache" / "kagglehub" / "datasets" / "mohamedgharzouli" / "digital-drug-music" / "versions" / "2",
  ]

  kaggle_root = home / ".cache" / "kagglehub" / "datasets" / "mohamedgharzouli" / "digital-drug-music"
  if kaggle_root.exists():
    try:
      for ver_dir in sorted(kaggle_root.rglob("*"), reverse=True):
        if ver_dir.is_dir():
          candidates.append(ver_dir)
    except OSError:
      pass

  for base in candidates:
    try:
      resolved = base.resolve()
      if resolved.exists() and resolved not in bases:
        bases.append(resolved)
    except OSError:
      continue

  sample_rel = None
  for val in df["file_path"].astype(str):
    cleaned = val.strip().replace("\\", "/")
    if cleaned and not Path(cleaned).is_absolute():
      sample_rel = Path(cleaned)
      break

  if sample_rel is not None:
    for base in bases:
      if (base / sample_rel).exists():
        bases.remove(base)
        bases.insert(0, base)
        return bases

    narrow_roots = [
        project_root,
        project_root.parent,
        home / "Documents",
        home / ".cache" / "kagglehub",
    ]
    for s_root in narrow_roots:
      try:
        if not s_root.exists():
          continue
        for match in s_root.rglob(sample_rel.name):
          if not match.is_file():
            continue
          cand_base = match
          for _ in range(len(sample_rel.parts)):
            cand_base = cand_base.parent
          if (cand_base / sample_rel).exists() and cand_base not in bases:
            bases.insert(0, cand_base)
            return bases
      except OSError:
        continue

  return bases


def _resolve_raw_audio_path(
    raw_path_str: str, project_root: Path, search_bases: list[Path]
) -> Path:
  cleaned = str(raw_path_str).strip().replace("\\", "/")
  p = Path(cleaned)

  if p.is_absolute():
    try:
      if p.exists() and p.is_file():
        return p.resolve()
    except OSError:
      pass

  rel_variants = [p]
  for prefix in ("data/raw/", "data/"):
    if cleaned.startswith(prefix):
      rel_variants.append(Path(cleaned[len(prefix) :]))

  for base in search_bases:
    for rel in rel_variants:
      cand = base / rel
      try:
        if cand.exists() and cand.is_file():
          return cand.resolve()
      except OSError:
        continue

  return project_root / p


def _load_audio_stereo_44k(audio_path: Path) -> np.ndarray:
  try:
    import librosa

    audio, _ = librosa.load(
        str(audio_path), sr=TARGET_SR, mono=False, dtype=np.float32
    )
    if audio.ndim == 1:
      stereo = np.stack([audio, audio], axis=0)
    elif audio.shape[0] == 1:
      stereo = np.repeat(audio, TARGET_CHANNELS, axis=0)
    elif audio.shape[0] > TARGET_CHANNELS:
      stereo = audio[:TARGET_CHANNELS, :]
    else:
      stereo = audio
    return np.ascontiguousarray(stereo, dtype=np.float32)
  except ImportError:
    import soundfile as sf

    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    audio_ch_first = data.T
    if audio_ch_first.shape[0] == 1:
      stereo = np.repeat(audio_ch_first, TARGET_CHANNELS, axis=0)
    elif audio_ch_first.shape[0] > TARGET_CHANNELS:
      stereo = audio_ch_first[:TARGET_CHANNELS, :]
    else:
      stereo = audio_ch_first

    if sr != TARGET_SR and stereo.shape[1] > 1:
      old_len = stereo.shape[1]
      new_len = max(1, int(round(old_len * (TARGET_SR / float(sr)))))
      old_idx = np.linspace(0.0, old_len - 1, num=old_len, dtype=np.float64)
      new_idx = np.linspace(0.0, old_len - 1, num=new_len, dtype=np.float64)
      resampled = np.vstack([
          np.interp(new_idx, old_idx, stereo[ch])
          for ch in range(TARGET_CHANNELS)
      ])
      stereo = resampled.astype(np.float32)

    return np.ascontiguousarray(stereo, dtype=np.float32)


def _normalize_loudness(
    stereo: np.ndarray, target_lufs: float = TARGET_LUFS
) -> np.ndarray:
  if stereo.size == 0:
    return stereo

  try:
    import pyloudnorm as pyln

    meter = pyln.Meter(TARGET_SR)
    loudness = meter.integrated_loudness(stereo.T)
    if np.isfinite(loudness):
      normalized_t = pyln.normalize.loudness(stereo.T, loudness, target_lufs)
      normalized = np.clip(normalized_t.T, -1.0, 1.0).astype(np.float32)
      return np.ascontiguousarray(normalized, dtype=np.float32)
  except Exception:
    pass

  rms = float(np.sqrt(np.mean(np.square(stereo), dtype=np.float64)))
  if rms > 1e-8:
    target_rms = 10.0 ** (target_lufs / 20.0)
    gain = min(target_rms / rms, 10.0)
    return np.clip(stereo * gain, -1.0, 1.0).astype(np.float32)

  return stereo


def _segment_into_10s_windows(
    stereo: np.ndarray, seg_samples: int = SEGMENT_SAMPLES
) -> list[tuple[int, np.ndarray]]:
  total_samples = stereo.shape[1]
  if total_samples == 0:
    return []

  segments: list[tuple[int, np.ndarray]] = []
  if total_samples < seg_samples:
    padded = np.zeros((TARGET_CHANNELS, seg_samples), dtype=np.float32)
    padded[:, :total_samples] = stereo
    segments.append((0, padded))
    return segments

  for seg_idx, start in enumerate(range(0, total_samples, seg_samples)):
    end = start + seg_samples
    chunk = stereo[:, start:end]
    if chunk.shape[1] < seg_samples:
      padded = np.zeros((TARGET_CHANNELS, seg_samples), dtype=np.float32)
      padded[:, : chunk.shape[1]] = chunk
      chunk = padded
    segments.append((seg_idx, np.ascontiguousarray(chunk, dtype=np.float32)))

  return segments


def _save_wav_stereo_44k(out_file: Path, stereo: np.ndarray) -> None:
  out_file.parent.mkdir(parents=True, exist_ok=True)
  try:
    import soundfile as sf

    sf.write(str(out_file), stereo.T, TARGET_SR, subtype="PCM_16")
  except ImportError:
    import wave

    clipped = np.clip(stereo.T, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(out_file), "wb") as wf:
      wf.setnchannels(TARGET_CHANNELS)
      wf.setsampwidth(2)
      wf.setframerate(TARGET_SR)
      wf.writeframes(pcm16.tobytes())


def run_audio_preprocessing(
    folds_manifest_path: Path | None = None,
    segments_output_dir: Path | None = None,
    preprocessing_manifest_path: Path | None = None,
) -> pd.DataFrame:
  print("\n============================================================")
  print("  STAGE 2 - STEP 2: AUDIO PREPROCESSING (44.1kHz / STEREO / 10s)")
  print("============================================================\n")

  project_root = resolve_project_root()
  processed_dir = project_root / "data" / "processed"
  interim_dir = project_root / "data" / "interim"

  in_manifest = (
      Path(folds_manifest_path)
      if folds_manifest_path
      else processed_dir / "folds_manifest.csv"
  )
  seg_root = (
      Path(segments_output_dir)
      if segments_output_dir
      else interim_dir / "segments_10s"
  )
  out_manifest = (
      Path(preprocessing_manifest_path)
      if preprocessing_manifest_path
      else processed_dir / "preprocessing_manifest.csv"
  )

  df = pd.read_csv(in_manifest)
  manifest_sha256 = _verify_fresh_dataset_state(in_manifest, df)
  search_bases = _build_search_bases(project_root, df)

  print(f"[INFO] Project root      : {project_root}")
  print(f"[INFO] Active search base: {search_bases[0] if search_bases else 'None'}")
  print(f"[INFO] Segments output dir : {seg_root}")
  print(f"[INFO] Output manifest   : {out_manifest}\n")

  seg_root.mkdir(parents=True, exist_ok=True)
  records: list[dict] = []
  missing_files = 0
  failed_files = 0
  processed_source_files = 0
  sample_issues: list[str] = []

  for row_idx, row in enumerate(df.itertuples(index=False)):
    raw_path_str = str(getattr(row, "file_path"))
    clean_source_rel = raw_path_str.strip().replace("\\", "/")
    audio_path = _resolve_raw_audio_path(
        raw_path_str, project_root, search_bases
    )

    if not audio_path.exists():
      missing_files += 1
      if len(sample_issues) < 5:
        sample_issues.append(
            f"MISSING: raw='{raw_path_str}' -> tried='{audio_path}'"
        )
      continue

    try:
      src_sha256 = _compute_file_sha256(audio_path)
      stereo = _load_audio_stereo_44k(audio_path)
      norm_stereo = _normalize_loudness(stereo, target_lufs=TARGET_LUFS)
      windows = _segment_into_10s_windows(
          norm_stereo, seg_samples=SEGMENT_SAMPLES
      )
    except Exception as exc:
      failed_files += 1
      if len(sample_issues) < 5:
        sample_issues.append(
            f"FAILED: '{audio_path}' ({type(exc).__name__}: {exc})"
        )
      continue

    processed_source_files += 1
    fold_val = int(getattr(row, "fold"))
    group_val = str(getattr(row, "group_id"))
    label_val = str(getattr(row, "label"))
    stem = audio_path.stem

    for seg_idx, seg_audio in windows:
      seg_rel = (
          Path(f"fold_{fold_val}")
          / label_val
          / f"{stem}_seg{seg_idx:03d}.wav"
      )
      seg_abs = seg_root / seg_rel
      _save_wav_stereo_44k(seg_abs, seg_audio)

      records.append({
          "source_file_path": clean_source_rel,
          "source_sha256": src_sha256,
          "segment_path": str(seg_rel.as_posix()),
          "segment_index": seg_idx,
          "duration_sec": SEGMENT_DURATION_SEC,
          "sample_rate": TARGET_SR,
          "channels": TARGET_CHANNELS,
          "target_lufs": TARGET_LUFS,
          "fold": fold_val,
          "group_id": group_val,
          "label": label_val,
          "folds_manifest_sha256": manifest_sha256,
      })

    if (row_idx + 1) % 300 == 0 or (row_idx + 1) == len(df):
      print(
          f"[INFO] Progress: {row_idx + 1:,}/{len(df):,} source rows checked |"
          f" Processed: {processed_source_files:,} | Segments created:"
          f" {len(records):,}"
      )

  if processed_source_files == 0:
    print("[ERROR] Sample path/load issues:")
    for item in sample_issues:
      print(f"        {item}")
    raise AssertionError(
        "No raw audio files could be loaded from folds_manifest.csv."
    )

  out_df = pd.DataFrame(records)
  out_manifest.parent.mkdir(parents=True, exist_ok=True)
  out_df.to_csv(out_manifest, index=False)

  print("\n------------------------------------------------------------")
  print("  PREPROCESSING SUMMARY")
  print("------------------------------------------------------------")
  print(f"  Source rows in manifest : {len(df):,}")
  print(f"  Processed source files  : {processed_source_files:,}")
  print(f"  Missing source files    : {missing_files:,}")
  print(f"  Failed source files     : {failed_files:,}")
  print(f"  Total 10s segments      : {len(out_df):,}")
  print(
      f"  Sample rate / Channels  : {TARGET_SR} Hz / {TARGET_CHANNELS}ch"
      " (Stereo)"
  )
  print(f"  Target loudness         : {TARGET_LUFS:.1f} LUFS")
  print(f"  Saved manifest to       : {out_manifest}")
  print("------------------------------------------------------------\n")
  print("[DONE] 02_audio_preprocessing.py completed successfully.\n")

  return out_df


if __name__ == "__main__":
  run_audio_preprocessing()