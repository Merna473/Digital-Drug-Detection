import os
import shutil
import hashlib
from pathlib import Path
import kagglehub
import pandas as pd

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import librosa
except ImportError:
    librosa = None

DATASET_HANDLE = "mohamedgharzouli/digital-drug-music"
dataset_path = kagglehub.dataset_download(DATASET_HANDLE)
DATASET_PATH = Path(dataset_path)

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
INPUT_CSV = PROCESSED_DIR / "audio_inspection.csv"
OUTPUT_CSV = PROCESSED_DIR / "dataset_validation.csv"

SEGMENT_DURATION_SEC = 10.0


def _resolve_audio_path(raw_path_value: object) -> Path:
    """Resolve relative dataset paths against kagglehub DATASET_PATH while supporting full paths."""
    raw_str = "" if pd.isna(raw_path_value) else str(raw_path_value).strip()
    if not raw_str:
        return Path("")
    # Normalize Windows backslashes so it works smoothly across OSes
    normalized_str = raw_str.replace("\\", "/")
    candidate = Path(normalized_str)
    if candidate.is_absolute():
        return candidate
    return DATASET_PATH / candidate


def _compute_sha256(file_path: str) -> str:
    """Compute SHA-256 hash for an audio file to detect exact duplicates."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def _get_actual_audio_info(file_path: str) -> tuple[float, int, int]:
    """Read true duration (sec), sample rate, and channels without corrupting shape order."""
    if sf is not None:
        try:
            info = sf.info(file_path)
            if info.samplerate > 0 and info.frames > 0:
                return float(info.duration), int(info.samplerate), int(info.channels)
        except Exception:
            pass

    if librosa is not None:
        y, sr = librosa.load(file_path, sr=None, mono=False)
        if y.ndim == 1:
            n_samples = y.shape[0]
            channels = 1
        else:
            # librosa returns (channels, samples) when mono=False
            channels = y.shape[0]
            n_samples = y.shape[1]
        return float(n_samples / sr), int(sr), int(channels)

    raise RuntimeError("Neither soundfile nor librosa is available to read audio duration.")


def _preview_duplicates(df: pd.DataFrame, limit: int = 5) -> None:
    """Print sample duplicate files alongside their matching original file to verify manually."""
    dups = df[df["is_duplicate"] == True]
    print(f"\n========== DUPLICATE VERIFICATION SAMPLE (showing up to {limit} of {len(dups)}) ==========")
    if dups.empty:
        print("No duplicate files found.")
        return

    originals = df[(df["is_duplicate"] == False) & (df["sha256"] != "")]
    for _, row in dups.head(limit).iterrows():
        matched = originals[originals["sha256"] == row["sha256"]]
        orig_name = matched.iloc[0]["file_name"] if not matched.empty else "N/A"
        orig_path = matched.iloc[0]["file_path"] if not matched.empty else "N/A"
        print(
            f"- Duplicate: {row['file_name']} ({row['file_path']}) "
            f"| Original: {orig_name} ({orig_path}) "
            f"| SHA-256: {str(row['sha256'])[:16]}..."
        )


def run_validation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Main validation function:
    1. Verify label validity.
    2. Check file existence, compute SHA-256 hash, and detect exact duplicates.
    3. Recompute true duration_sec, orig_sr, channels, and estimated_segments.
    """
    print("\n========== DATASET VALIDATION, DURATION FIX & DUPLICATE CHECK ==========")
    print(f"Total incoming rows: {len(df)}")

    df = df.copy()

    df["sha256"] = ""
    df["is_duplicate"] = False
    if "estimated_segments" not in df.columns:
        df["estimated_segments"] = 0

    if "status" not in df.columns:
        df["status"] = "accepted"
    if "reject_reason" not in df.columns:
        df["reject_reason"] = ""

    df["status"] = df["status"].fillna("accepted").astype(str)
    df["reject_reason"] = df["reject_reason"].fillna("").astype(str)

    seen_hashes = {}
    valid_labels = {"DD", "NDD", 0, 1, "0", "1"}

    skipped_count = 0
    invalid_label_count = 0
    missing_file_count = 0
    audio_read_error_count = 0
    duplicate_count = 0
    accepted_final_count = 0

    for idx, row in df.iterrows():
        if row.get("status") != "accepted":
            skipped_count += 1
            continue

        # 1. Label Verification
        label_val = row.get("label")
        normalized_label = label_val.strip().upper() if isinstance(label_val, str) else label_val
        if pd.isna(label_val) or (label_val not in valid_labels and normalized_label not in valid_labels):
            df.at[idx, "status"] = "rejected"
            df.at[idx, "reject_reason"] = "unverified_label"
            invalid_label_count += 1
            continue

        # 2. Check file existence
        resolved_path = _resolve_audio_path(row.get("file_path", ""))
        file_path = str(resolved_path)

        if not file_path or not os.path.isfile(file_path):
            df.at[idx, "status"] = "rejected"
            df.at[idx, "reject_reason"] = "file_not_found"
            missing_file_count += 1
            continue

        # 3. Compute SHA-256 & True Audio Duration
        try:
            file_hash = _compute_sha256(file_path)
            true_dur, true_sr, true_ch = _get_actual_audio_info(file_path)

            df.at[idx, "sha256"] = file_hash
            df.at[idx, "duration_sec"] = round(true_dur, 6)
            df.at[idx, "orig_sr"] = true_sr
            df.at[idx, "channels"] = true_ch
            df.at[idx, "estimated_segments"] = int(true_dur // SEGMENT_DURATION_SEC)
        except Exception as e:
            df.at[idx, "status"] = "rejected"
            df.at[idx, "reject_reason"] = f"audio_or_hash_error: {e}"
            audio_read_error_count += 1
            continue

        # 4. Exact Duplicate Removal
        if file_hash in seen_hashes:
            df.at[idx, "is_duplicate"] = True
            df.at[idx, "status"] = "rejected"
            df.at[idx, "reject_reason"] = "exact_duplicate"
            duplicate_count += 1
        else:
            seen_hashes[file_hash] = row.get("file_name", "")
            accepted_final_count += 1

    accepted_df = df[df["status"] == "accepted"]
    print("\nValidation Summary:")
    print(f"- Skipped (already rejected earlier): {skipped_count}")
    print(f"- Rejected due to invalid label: {invalid_label_count}")
    print(f"- Rejected due to missing file: {missing_file_count}")
    print(f"- Rejected due to audio/hash error: {audio_read_error_count}")
    print(f"- Rejected due to exact duplicate: {duplicate_count}")
    print(f"- Accepted unique files: {accepted_final_count}")
    print(f"- Duration range (accepted): {accepted_df['duration_sec'].min():.2f}s to {accepted_df['duration_sec'].max():.2f}s")
    print(f"- Total estimated 10s segments: {accepted_df['estimated_segments'].sum()}")

    return df


if __name__ == "__main__":
    print(f"Dataset path: {dataset_path}")
    print(f"Processed folder: {PROCESSED_DIR}")

    if INPUT_CSV.is_file():
        print(f"\nLoading inspection data from: {INPUT_CSV}")
        inspection_df = pd.read_csv(INPUT_CSV)
        result_df = run_validation(inspection_df)

        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        if OUTPUT_CSV.is_file():
            backup_path = PROCESSED_DIR / "dataset_validation_backup.csv"
            shutil.copy2(OUTPUT_CSV, backup_path)
            print(f"Backed up existing validation CSV to: {backup_path}")

        result_df.to_csv(OUTPUT_CSV, index=False)
        print(f"Saved updated validation output to: {OUTPUT_CSV}")
        _preview_duplicates(result_df, limit=5)
    else:
        print(f"\nInspection CSV not found at {INPUT_CSV}.")