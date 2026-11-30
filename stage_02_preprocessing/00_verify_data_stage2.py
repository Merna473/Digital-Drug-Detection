from datetime import datetime
import os
from pathlib import Path
import pandas as pd


def resolve_project_root() -> Path:
  cwd = Path.cwd().resolve()
  for candidate in [cwd, cwd.parent, cwd.parent.parent]:
    if (candidate / "data" / "processed" / "dataset_manifest.csv").exists():
      return candidate
  raise FileNotFoundError(
      "Could not locate project root containing"
      " data/processed/dataset_manifest.csv"
  )


def resolve_raw_audio_dir() -> Path:
  env_dir = os.environ.get("DIGITAL_DRUG_RAW_DIR")
  candidates = []
  if env_dir:
    candidates.append(Path(env_dir))
  candidates.extend([
      Path.home()
      / ".cache"
      / "kagglehub"
      / "datasets"
      / "mohamedgharzouli"
      / "digital-drug-music"
      / "versions"
      / "2",
      Path.home() / "Documents" / "archive",
  ])
  for p in candidates:
    if p.exists():
      return p
  raise FileNotFoundError(
      "Raw audio directory not found. Set DIGITAL_DRUG_RAW_DIR or place dataset"
      " in kagglehub cache / Documents/archive."
  )


PROJECT_ROOT = resolve_project_root()
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "dataset_manifest.csv"
VALIDATION_PATH = PROCESSED_DIR / "dataset_validation.csv"
INSPECTION_PATH = PROCESSED_DIR / "audio_inspection.csv"
RAW_AUDIO_DIR = resolve_raw_audio_dir()

df = pd.read_csv(MANIFEST_PATH)
clean_df = df[
    (df["is_duplicate"] == False)
    & (df["status"] == "accepted")
    & (df["channels"] == 2)
].copy()

first_row = clean_df.iloc[0]
last_row = clean_df.iloc[-1]
first_audio = RAW_AUDIO_DIR / first_row["file_path"]
last_audio = RAW_AUDIO_DIR / last_row["file_path"]

print("=== Stage 2 Data Verification Check ===")
print(f"Project Root      : {PROJECT_ROOT}")
print(
    f"Manifest          : {MANIFEST_PATH} | size={MANIFEST_PATH.stat().st_size}"
    f" B | modified={datetime.fromtimestamp(MANIFEST_PATH.stat().st_mtime)}"
)
print(f"Validation CSV    : exists={VALIDATION_PATH.exists()}")
print(f"Inspection CSV    : exists={INSPECTION_PATH.exists()}")
print(f"Raw Audio Dir     : {RAW_AUDIO_DIR}")
print(
    f"Manifest rows     : {len(df)} | Clean stereo rows: {len(clean_df)} "
    f"(DD={(clean_df['label']=='DD').sum()}, NDD={(clean_df['label']=='NDD').sum()})"
)
print(f"Unique group_id   : {clean_df['group_id'].nunique()}")
print(
    f"First clean file  : {first_row['file_path']} | group={first_row['group_id']}"
    f" | exists={first_audio.exists()}"
)
print(
    f"Last clean file   : {last_row['file_path']} | group={last_row['group_id']}"
    f" | exists={last_audio.exists()}"
)

assert len(df) == 3176, f"Expected 3176 rows, got {len(df)}"
assert len(clean_df) == 2934, f"Expected 2934 clean rows, got {len(clean_df)}"
assert (
    first_audio.exists() and last_audio.exists()
), "Sample audio files missing!"
print("[OK] Verified fresh Stage 1 manifest and raw audio paths.")