"""
Stage 3 — Hybrid Feature Extraction
Tasks 1 & 2: Stereo Features + Frequency Features

Main function: run_stereo_freq_extraction

Input:
    data/processed/preprocessing_manifest.csv
    data/interim/segments_10s/<segment_path>

Output:
    data/processed/features/features_stereo_freq.parquet

Frequency design:
- FFT is calculated independently for Left and Right channels.
- Dominant peaks are extracted independently for both channels.
- The difference between dominant channel peaks is retained as a
      binaural-frequency-difference candidate (not proof of a binaural beat).
- Band power is calculated per channel in broad audio-spectrum bands.

The PDF requires FFT, Peaks, and Band Power, but does not prescribe exact
peak counts or band boundaries. Those implementation choices are documented
below and should be confirmed with the project supervisor/team.

SPEED-UP VERSION:
- Files are processed in parallel on several CPU cores.
- Results are saved every BATCH_SIZE files (checkpoints), so if the
      run is stopped you can start it again and it continues from where
      it stopped instead of starting from zero.
- The feature math is exactly the same as the original version.
"""

import os
import shutil
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import coherence, find_peaks


# ---------------------------------------------------------------------
# Standard constants — copied from the Stage 3 PDF
# ---------------------------------------------------------------------
TARGET_SR = 44100
TARGET_CHANNELS = 2
TARGET_LUFS = -23.0
SEGMENT_DURATION_SEC = 10.0
RANDOM_SEED = 42

# Broad audio-spectrum bands (Hz), applied separately to Left and Right.
# These are engineering choices for audio-content characterization, not
# EEG bands and not numeric limits stated in the PDF.
# A separate inter-channel peak-frequency difference is computed below.
FREQUENCY_BANDS = {
    "sub_bass_20_60hz": (20.0, 60.0),
    "bass_60_250hz": (60.0, 250.0),
    "low_mid_250_500hz": (250.0, 500.0),
    "mid_500_2000hz": (500.0, 2000.0),
    "high_mid_2000_4000hz": (2000.0, 4000.0),
    "presence_4000_6000hz": (4000.0, 6000.0),
    "brilliance_6000_20000hz": (6000.0, 20000.0),
}

REQUIRED_COLUMNS = ["segment_path", "fold", "group_id", "label"]
OUTPUT_ID_COLUMNS = ["segment_path", "source_file_path", "fold", "group_id", "label"]

# ---------------------------------------------------------------------
# Speed settings
# ---------------------------------------------------------------------
# Leave one core free so the computer stays usable while this runs.
NUM_WORKERS = max(1, (os.cpu_count() or 2) - 1)

# Save progress after every this-many files.
BATCH_SIZE = 2000

# How many files each worker takes at a time.
CHUNK_SIZE = 20


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------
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
        manifest = candidate / "data" / "processed" / "preprocessing_manifest.csv"
        if manifest.exists():
            return candidate

    raise FileNotFoundError(
        "Could not find project root containing "
        "data/processed/preprocessing_manifest.csv"
    )


def resolve_audio_path(project_root: Path, segment_path: str) -> Path:
    """Resolve segment_path using Stage 2's segments_10s directory."""
    relative_path = Path(str(segment_path))

    if relative_path.is_absolute():
        audio_path = relative_path
    else:
        audio_path = (
            project_root / "data" / "interim" / "segments_10s" / relative_path
        )

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio segment not found: {audio_path}")

    return audio_path


# ---------------------------------------------------------------------
# Audio loading and validation
# ---------------------------------------------------------------------
def load_audio(audio_path: Path) -> np.ndarray:
    """Load one Stage 2 WAV segment and verify its agreed audio format."""
    audio, sample_rate = sf.read(
        str(audio_path),
        dtype="float64",
        always_2d=True,
    )

    if sample_rate != TARGET_SR:
        raise ValueError(
            f"{audio_path.name}: expected {TARGET_SR} Hz, got {sample_rate} Hz"
        )

    if audio.shape[1] != TARGET_CHANNELS:
        raise ValueError(
            f"{audio_path.name}: expected {TARGET_CHANNELS} channels, "
            f"got {audio.shape[1]}"
        )

    expected_samples = int(TARGET_SR * SEGMENT_DURATION_SEC)
    if abs(audio.shape[0] - expected_samples) > 1:
        actual_duration = audio.shape[0] / sample_rate
        raise ValueError(
            f"{audio_path.name}: expected {SEGMENT_DURATION_SEC} seconds, "
            f"got {actual_duration:.6f} seconds"
        )

    if not np.isfinite(audio).all():
        raise ValueError(f"{audio_path.name}: audio contains NaN or Inf")

    return audio


# ---------------------------------------------------------------------
# Task 1 — Stereo Features (st_)
# ---------------------------------------------------------------------
def extract_stereo_features(audio: np.ndarray) -> dict:
    """
    Extract channel difference, correlation, coherence, and energy difference.
    """
    left = audio[:, 0]
    right = audio[:, 1]
    epsilon = 1e-12

    # Inter-channel difference
    channel_difference = left - right

    # Time-domain correlation
    if np.std(left) <= epsilon or np.std(right) <= epsilon:
        time_correlation = 0.0
    else:
        time_correlation = float(np.corrcoef(left, right)[0, 1])

    # Energy in each channel and difference between channel energies
    left_energy = float(np.mean(left ** 2))
    right_energy = float(np.mean(right ** 2))
    energy_difference_db = float(
        10.0 * np.log10((left_energy + epsilon) / (right_energy + epsilon))
    )

    # Spectral coherence between left and right channels.
    # Silent parts give 0/0 -> NaN. We silence that warning here and
    # ignore the NaN bins below (same behavior as the original code).
    with np.errstate(divide="ignore", invalid="ignore"):
        coherence_frequencies, coherence_values = coherence(
            left,
            right,
            fs=TARGET_SR,
        )

    valid_coherence = np.isfinite(coherence_values)
    mean_coherence = (
        float(np.mean(coherence_values[valid_coherence]))
        if np.any(valid_coherence)
        else 0.0
    )

    return {
        "st_inter_channel_difference_rms": float(
            np.sqrt(np.mean(channel_difference ** 2))
        ),
        "st_inter_channel_difference_mean_abs": float(
            np.mean(np.abs(channel_difference))
        ),
        "st_time_correlation": time_correlation,
        "st_mean_coherence": mean_coherence,
        "st_left_energy": left_energy,
        "st_right_energy": right_energy,
        "st_energy_difference_db": energy_difference_db,
    }


# ---------------------------------------------------------------------
# Task 2 — Frequency Features (fr_)
# ---------------------------------------------------------------------
def calculate_fft_power(audio_channel: np.ndarray):
    """
    Calculate a one-sided power spectrum using a Hann window.

    A 10-second segment at 44.1 kHz gives 0.1 Hz FFT-bin spacing.
    """
    sample_count = len(audio_channel)
    window = np.hanning(sample_count)
    windowed_audio = audio_channel * window

    fft_values = np.fft.rfft(windowed_audio)
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / TARGET_SR)

    window_energy = np.sum(window ** 2)
    power = (np.abs(fft_values) ** 2) / max(window_energy, 1e-12)

    # One-sided spectrum: double positive-frequency bins except DC/Nyquist.
    if len(power) > 2:
        power[1:-1] *= 2.0

    return frequencies, power


def extract_top_peaks(
    frequencies: np.ndarray,
    power: np.ndarray,
    prefix: str,
    number_of_peaks: int = 3,
) -> dict:
    """Return the strongest local spectral peaks for one channel."""
    # Ignore DC; it is not an oscillatory audio tone.
    searchable_power = power.copy()
    searchable_power[0] = 0.0

    peak_indices, _ = find_peaks(searchable_power)

    # If the spectrum has no local maximum (e.g. a very simple signal),
    # retain its strongest non-DC bin.
    if len(peak_indices) == 0:
        peak_indices = np.array([int(np.argmax(searchable_power))])

    ranked = peak_indices[np.argsort(searchable_power[peak_indices])[::-1]]
    selected = ranked[:number_of_peaks]

    result = {}
    for rank in range(number_of_peaks):
        if rank < len(selected):
            index = int(selected[rank])
            result[f"{prefix}_peak_{rank + 1}_hz"] = float(frequencies[index])
            result[f"{prefix}_peak_{rank + 1}_power"] = float(power[index])
        else:
            result[f"{prefix}_peak_{rank + 1}_hz"] = 0.0
            result[f"{prefix}_peak_{rank + 1}_power"] = 0.0

    return result


def calculate_band_powers(
    frequencies: np.ndarray,
    power: np.ndarray,
    prefix: str,
) -> dict:
    """Integrate spectral power inside each predefined frequency band."""
    # rFFT bin spacing is fs / N.
    frequency_resolution = frequencies[1] - frequencies[0]

    result = {}
    for band_name, (low_hz, high_hz) in FREQUENCY_BANDS.items():
        mask = (frequencies >= low_hz) & (frequencies < high_hz)
        result[f"{prefix}_band_power_{band_name}"] = float(
            np.sum(power[mask]) * frequency_resolution
        )

    return result


def extract_frequency_features(audio: np.ndarray) -> dict:
    """
    Extract per-channel FFT peaks, inter-channel peak difference,
    and per-channel band power.
    """
    left_frequencies, left_power = calculate_fft_power(audio[:, 0])
    right_frequencies, right_power = calculate_fft_power(audio[:, 1])

    if not np.array_equal(left_frequencies, right_frequencies):
        raise RuntimeError("Left and right FFT frequency axes do not match")

    frequencies = left_frequencies

    features = {}

    # Peaks are extracted independently to preserve binaural channel details.
    features.update(extract_top_peaks(
        frequencies, left_power, "fr_left", number_of_peaks=3
    ))
    features.update(extract_top_peaks(
        frequencies, right_power, "fr_right", number_of_peaks=3
    ))

    left_dominant_hz = features["fr_left_peak_1_hz"]
    right_dominant_hz = features["fr_right_peak_1_hz"]

    features["fr_inter_channel_dominant_peak_difference_hz"] = float(
        abs(left_dominant_hz - right_dominant_hz)
    )

    # Band power is calculated for each channel separately.
    features.update(calculate_band_powers(
        frequencies, left_power, "fr_left"
    ))
    features.update(calculate_band_powers(
        frequencies, right_power, "fr_right"
    ))

    return features


# ---------------------------------------------------------------------
# One file = one task for a worker process
# ---------------------------------------------------------------------
def process_one_file(task: tuple) -> dict:
    """
    Process a single audio segment (runs inside a worker process).

    task = (project_root_as_text, row_as_dict)
    """
    project_root_text, row = task
    project_root = Path(project_root_text)

    audio_path = resolve_audio_path(project_root, row["segment_path"])
    audio = load_audio(audio_path)

    result = {
        "segment_path": row["segment_path"],
        "source_file_path": row.get("source_file_path", pd.NA),
        "fold": row["fold"],
        "group_id": row["group_id"],
        "label": row["label"],
    }

    result.update(extract_stereo_features(audio))
    result.update(extract_frequency_features(audio))
    return result


def format_time(seconds: float) -> str:
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s"


# ---------------------------------------------------------------------
# Main function — exact name from the Stage 3 PDF
# ---------------------------------------------------------------------
def run_stereo_freq_extraction() -> pd.DataFrame:
    """Extract Stereo and Frequency features for every manifest segment."""
    np.random.seed(RANDOM_SEED)

    project_root = resolve_project_root()

    manifest_path = (
        project_root / "data" / "processed" / "preprocessing_manifest.csv"
    )
    segments_root = project_root / "data" / "interim" / "segments_10s"
    output_dir = project_root / "data" / "processed" / "features"
    output_path = output_dir / "features_stereo_freq.parquet"
    checkpoint_dir = output_dir / "_checkpoints_stereo_freq"

    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    if not segments_root.exists():
        raise FileNotFoundError(f"Segments directory not found: {segments_root}")

    manifest = pd.read_csv(manifest_path)

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in manifest.columns
    ]
    if missing_columns:
        raise ValueError(
            "Missing required manifest columns: " + ", ".join(missing_columns)
        )

    if manifest.empty:
        raise ValueError("preprocessing_manifest.csv is empty")

    if manifest["segment_path"].isna().any():
        raise ValueError("Manifest contains empty segment_path values")

    if manifest["segment_path"].duplicated().any():
        raise ValueError("Manifest contains duplicate segment_path values")

    # Keep source_file_path if present in manifest so merged tables stay aligned.
    if "source_file_path" not in manifest.columns:
        for alt in ("source_path", "original_file", "file_path", "audio_path"):
            if alt in manifest.columns:
                manifest = manifest.rename(columns={alt: "source_file_path"})
                break
    if "source_file_path" not in manifest.columns:
        manifest["source_file_path"] = pd.NA

    total = len(manifest)
    records = manifest[OUTPUT_ID_COLUMNS].to_dict("records")
    tasks = [(str(project_root), record) for record in records]

    print("=== Stage 3: Stereo + Frequency Feature Extraction ===")
    print(f"Project root : {project_root}")
    print(f"Manifest rows: {total:,}")
    print(f"Frequency bands configured: {len(FREQUENCY_BANDS)}")
    print(f"Worker processes: {NUM_WORKERS}")
    print(f"Checkpoint every: {BATCH_SIZE:,} files")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    batch_starts = list(range(0, total, BATCH_SIZE))
    part_frames = []
    start_time = time.time()
    files_done_this_run = 0

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
        for batch_index, batch_start in enumerate(batch_starts):
            batch_end = min(batch_start + BATCH_SIZE, total)
            part_path = checkpoint_dir / f"part_{batch_index:05d}.parquet"

            # Already done in a previous run -> just load it.
            if part_path.exists():
                part_frames.append(pd.read_parquet(part_path))
                print(f"Loaded saved batch {batch_index + 1}/{len(batch_starts)}"
                      f" (files {batch_start + 1:,}-{batch_end:,})")
                continue

            batch_tasks = tasks[batch_start:batch_end]
            batch_rows = list(
                pool.map(process_one_file, batch_tasks, chunksize=CHUNK_SIZE)
            )
            batch_df = pd.DataFrame(batch_rows)

            # Write to a temp file first, then rename, so a half-written
            # file can never be mistaken for a finished batch.
            temp_path = part_path.with_suffix(".tmp")
            batch_df.to_parquet(temp_path, index=False)
            temp_path.replace(part_path)

            part_frames.append(batch_df)

            files_done_this_run += len(batch_tasks)
            elapsed = time.time() - start_time
            rate = files_done_this_run / max(elapsed, 1e-9)
            remaining_files = total - batch_end
            eta = remaining_files / rate if rate > 0 else 0

            print(
                f"Processed {batch_end:,}/{total:,} | "
                f"speed: {rate:.1f} files/sec | "
                f"time left: ~{format_time(eta)}"
            )

    features_df = pd.concat(part_frames, ignore_index=True)

    if len(features_df) != total:
        raise RuntimeError(
            f"Row count mismatch: manifest={total}, "
            f"features={len(features_df)}"
        )

    numeric_columns = features_df.select_dtypes(include=[np.number]).columns
    numeric_values = features_df[numeric_columns].to_numpy(dtype=np.float64)

    if not np.isfinite(numeric_values).all():
        raise ValueError("Extracted features contain NaN or Inf")

    output_dir.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(output_path, index=False)

    # Everything is safely saved in the final file, remove the temp parts.
    shutil.rmtree(checkpoint_dir, ignore_errors=True)

    print("\n[DONE] Stereo + Frequency extraction finished.")
    print(f"Rows saved     : {len(features_df):,}")
    print(f"Feature columns: {len(features_df.columns) - len(OUTPUT_ID_COLUMNS)}")
    print(f"Output         : {output_path}")
    print(f"Total time     : {format_time(time.time() - start_time)}")

    return features_df


if __name__ == "__main__":
    # This guard is required on Windows when using multiprocessing.
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    run_stereo_freq_extraction()