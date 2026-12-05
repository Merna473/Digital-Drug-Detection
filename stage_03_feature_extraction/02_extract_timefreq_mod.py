from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import signal


# ---------------------------------------------------------------------------
# Project Constants & Configuration
# ---------------------------------------------------------------------------
EXPECTED_SR: int = 44100
EXPECTED_DURATION_SEC: float = 10.0
EXPECTED_SAMPLES: int = int(EXPECTED_SR * EXPECTED_DURATION_SEC)
EXPECTED_CHANNELS: int = 2
EXPECTED_LUFS: float = -23.0
EXPECTED_ROW_COUNT: int = 64397

DEFAULT_OUTPUT_REL_PATH: str = "data/processed/features/features_timefreq_mod.parquet"
DEFAULT_LOG_EVERY: int = 6000

N_FFT: int = 2048
HOP_LENGTH: int = 512

# Morlet wavelet center frequencies (Hz) covering low binaural/modulation bands
# up to upper spectral regions at 44.1 kHz.
WAVELET_FREQS_HZ: tuple[float, ...] = (
    8.0,
    16.0,
    40.0,
    120.0,
    350.0,
    1000.0,
    3000.0,
    8000.0,
)

ID_COLUMNS: tuple[str, ...] = (
    "segment_path",
    "source_file_path",
    "fold",
    "group_id",
    "label",
)

# Worker globals for clean process pool execution
_WORKER_PROJECT_ROOT: Path | None = None


def resolve_project_root(start_path: Path | None = None) -> Path:
    """Resolve the repository root directory reliably across machines."""
    current = (start_path or Path(__file__).resolve()).parent
    for candidate in [current, *current.parents]:
        if (candidate / "data").exists() and (
            (candidate / "stage_03_feature_extraction").exists()
            or (candidate / "README.md").exists()
        ):
            return candidate
    return current


def resolve_audio_path(raw_path: str, project_root: Path) -> Path:
    """Resolve a segment path across project root and common processed/interim directories."""
    p = Path(str(raw_path).strip())
    if p.is_absolute():
        return p

    normalized = str(p).replace("\\", "/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    rel = Path(normalized)

    candidates: list[Path] = [
        project_root / rel,
        project_root / "data" / "processed" / "segments_10s" / rel,
        project_root / "data" / "processed" / rel,
        project_root / "data" / "interim" / "segments_10s" / rel,
        project_root / "data" / "interim" / rel,
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def load_segments_manifest(project_root: Path, manifest_override: str | None = None) -> pd.DataFrame:
    """Load segment metadata from available manifests in data/processed/."""
    processed_dir = project_root / "data" / "processed"
    candidates: list[Path] = []

    if manifest_override:
        candidates.append(resolve_audio_path(manifest_override, project_root))

    candidates.extend([
        processed_dir / "preprocessing_manifest.csv",
        processed_dir / "folds_manifest.csv",
        processed_dir / "dataset_validation.csv",
    ])

    existing = [path for path in candidates if path.exists()]
    if not existing:
        raise FileNotFoundError(
            f"No segment manifest found in {processed_dir}. Checked: {[str(c) for c in candidates]}"
        )

    dfs: list[pd.DataFrame] = []
    for path in existing:
        df = pd.read_csv(path)
        dfs.append(df)

    # Prefer the richest manifest first, filling any missing metadata columns from others
    base_df = dfs[0].copy()
    path_col = _detect_segment_path_column(base_df)
    if path_col != "segment_path":
        base_df = base_df.rename(columns={path_col: "segment_path"})

    base_df["segment_path"] = base_df["segment_path"].astype(str).str.replace("\\", "/", regex=False).str.strip()

    for extra_df in dfs[1:]:
        extra_path_col = _detect_segment_path_column(extra_df)
        extra_clean = extra_df.copy()
        if extra_path_col != "segment_path":
            extra_clean = extra_clean.rename(columns={extra_path_col: "segment_path"})
        extra_clean["segment_path"] = (
            extra_clean["segment_path"].astype(str).str.replace("\\", "/", regex=False).str.strip()
        )
        extra_clean = extra_clean.drop_duplicates(subset=["segment_path"])

        missing_cols = [c for c in extra_clean.columns if c not in base_df.columns and c != "segment_path"]
        if missing_cols:
            base_df = base_df.merge(extra_clean[["segment_path", *missing_cols]], on="segment_path", how="left")

    # Normalize optional identifier columns
    rename_map: dict[str, str] = {}
    if "source_file_path" not in base_df.columns:
        for alt in ("source_path", "original_file", "file_path", "audio_path"):
            if alt in base_df.columns:
                rename_map[alt] = "source_file_path"
                break
    if "group_id" not in base_df.columns:
        for alt in ("group", "track_id", "source_id"):
            if alt in base_df.columns:
                rename_map[alt] = "group_id"
                break
    if "label" not in base_df.columns:
        for alt in ("target", "class_label", "class"):
            if alt in base_df.columns:
                rename_map[alt] = "label"
                break
    if "fold" not in base_df.columns:
        for alt in ("fold_id", "split_fold"):
            if alt in base_df.columns:
                rename_map[alt] = "fold"
                break

    if rename_map:
        base_df = base_df.rename(columns=rename_map)

    for required_col in ID_COLUMNS:
        if required_col not in base_df.columns:
            base_df[required_col] = pd.NA

    base_df = base_df.drop_duplicates(subset=["segment_path"]).reset_index(drop=True)
    return base_df


def _detect_segment_path_column(df: pd.DataFrame) -> str:
    for col in ("segment_path", "seg_path", "filepath", "file_path", "path"):
        if col in df.columns:
            return col
    raise KeyError(f"Could not find segment path column in manifest columns: {list(df.columns)}")


# ---------------------------------------------------------------------------
# Statistical & Signal Feature Helpers
# ---------------------------------------------------------------------------
def _safe_stat_summary(values: np.ndarray, prefix: str, stats: dict[str, float]) -> None:
    """Compute finite summary statistics (mean, std, median, iqr) for a 1D array."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        stats[f"{prefix}_mean"] = 0.0
        stats[f"{prefix}_std"] = 0.0
        stats[f"{prefix}_median"] = 0.0
        stats[f"{prefix}_iqr"] = 0.0
        return

    q25, q50, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    stats[f"{prefix}_mean"] = float(np.mean(arr))
    stats[f"{prefix}_std"] = float(np.std(arr, ddof=0))
    stats[f"{prefix}_median"] = float(q50)
    stats[f"{prefix}_iqr"] = float(q75 - q25)


def _load_stereo_segment(audio_path: Path, target_sr: int = EXPECTED_SR) -> tuple[np.ndarray, np.ndarray]:
    """Load an audio segment preserving stereo channels (left, right) at target_sr."""
    y, sr = librosa.load(audio_path, sr=target_sr, mono=False)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)

    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 1:
        left = y
        right = y
    else:
        if y.shape[0] >= 2:
            left = y[0]
            right = y[1]
        else:
            left = y[0]
            right = y[0]

    # Ensure exact expected segment length if minor rounding occurs
    if left.shape[0] != EXPECTED_SAMPLES:
        left = librosa.util.fix_length(left, size=EXPECTED_SAMPLES)
        right = librosa.util.fix_length(right, size=EXPECTED_SAMPLES)

    return left, right


def _complex_morlet_wavelet(length: int, scale: float, w: float = 6.0) -> np.ndarray:
    """Generate a zero-mean complex Morlet wavelet of given length and scale."""
    half = min(length // 2, max(8, int(np.ceil(5.0 * scale))))
    t = np.arange(-half, half + 1, dtype=np.float64) / scale
    norm = (np.pi ** -0.25) / np.sqrt(scale)
    wavelet = norm * np.exp(1j * w * t) * np.exp(-0.5 * (t ** 2))
    # Subtract mean to ensure admissibility (zero DC response)
    wavelet = wavelet - np.mean(wavelet)
    return wavelet


def _morlet_cwt_magnitude(x: np.ndarray, freqs_hz: list[float], sr: int, w: float = 6.0) -> np.ndarray:
    """Compute |CWT| across target center frequencies using FFT-based convolution."""
    n = x.shape[0]
    out = np.zeros((len(freqs_hz), n), dtype=np.float64)
    if n == 0 or not freqs_hz:
        return out

    n_fft_cwt = 1 << int(np.ceil(np.log2(max(2, 2 * n - 1))))
    x_fft = np.fft.fft(np.asarray(x, dtype=np.complex128), n=n_fft_cwt)

    for idx, freq in enumerate(freqs_hz):
        scale = (w * sr) / (2.0 * np.pi * float(freq))
        psi = _complex_morlet_wavelet(n, scale=scale, w=w)
        # Time-reversed conjugate for cross-correlation / CWT definition
        psi_conj_rev = np.conj(psi[::-1]).astype(np.complex128)
        psi_fft = np.fft.fft(psi_conj_rev, n=n_fft_cwt)
        conv = np.fft.ifft(x_fft * psi_fft, n=n_fft_cwt)

        start = psi.shape[0] // 2
        out[idx] = np.abs(conv[start : start + n])

    return out


def extract_timefreq_features(
    left: np.ndarray,
    right: np.ndarray,
    sr: int = EXPECTED_SR,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
) -> dict[str, float]:
    """Extract time-frequency features (tf_*) from STFT and Morlet Wavelet transforms."""
    feats: dict[str, float] = {}
    mono = 0.5 * (left + right)
    mid = mono
    side = 0.5 * (left - right)

    # 1. STFT-based spectral descriptors across time frames (Mid & Side)
    stft_mid = np.abs(librosa.stft(mid, n_fft=n_fft, hop_length=hop_length, window="hann", center=True))
    stft_side = np.abs(librosa.stft(side, n_fft=n_fft, hop_length=hop_length, window="hann", center=True))

    centroid_mid = librosa.feature.spectral_centroid(S=stft_mid, sr=sr)[0]
    bandwidth_mid = librosa.feature.spectral_bandwidth(S=stft_mid, sr=sr)[0]
    rolloff_mid = librosa.feature.spectral_rolloff(S=stft_mid, sr=sr, roll_percent=0.85)[0]
    flux_mid = librosa.onset.onset_strength(S=librosa.amplitude_to_db(stft_mid + 1e-12), sr=sr, hop_length=hop_length)

    centroid_side = librosa.feature.spectral_centroid(S=stft_side, sr=sr)[0]
    bandwidth_side = librosa.feature.spectral_bandwidth(S=stft_side, sr=sr)[0]
    flux_side = librosa.onset.onset_strength(S=librosa.amplitude_to_db(stft_side + 1e-12), sr=sr, hop_length=hop_length)

    _safe_stat_summary(centroid_mid, "tf_stft_centroid_mid", feats)
    _safe_stat_summary(bandwidth_mid, "tf_stft_bandwidth_mid", feats)
    _safe_stat_summary(rolloff_mid, "tf_stft_rolloff85_mid", feats)
    _safe_stat_summary(flux_mid, "tf_stft_flux_mid", feats)

    _safe_stat_summary(centroid_side, "tf_stft_centroid_side", feats)
    _safe_stat_summary(bandwidth_side, "tf_stft_bandwidth_side", feats)
    _safe_stat_summary(flux_side, "tf_stft_flux_side", feats)

    # 2. Morlet Wavelet time-frequency summaries (computed on downsampled signal for speed & stability)
    wt_sr: int = 11025
    mid_wt = librosa.resample(mid, orig_sr=sr, target_sr=wt_sr) if sr != wt_sr else mid
    side_wt = librosa.resample(side, orig_sr=sr, target_sr=wt_sr) if sr != wt_sr else side

    valid_freqs = [f for f in WAVELET_FREQS_HZ if f < (0.45 * wt_sr)]
    w_param: float = 6.0

    cwt_mid = _morlet_cwt_magnitude(mid_wt, valid_freqs, sr=wt_sr, w=w_param)
    cwt_side = _morlet_cwt_magnitude(side_wt, valid_freqs, sr=wt_sr, w=w_param)

    # Global time-frequency energy dynamics across scales
    frame_energy_mid = np.sqrt(np.mean(cwt_mid ** 2, axis=0))
    frame_energy_side = np.sqrt(np.mean(cwt_side ** 2, axis=0))
    _safe_stat_summary(frame_energy_mid, "tf_morlet_energy_mid", feats)
    _safe_stat_summary(frame_energy_side, "tf_morlet_energy_side", feats)

    # Per-frequency-band wavelet magnitude summaries
    for idx, freq_hz in enumerate(valid_freqs):
        freq_tag = f"{int(round(freq_hz))}hz"
        _safe_stat_summary(cwt_mid[idx], f"tf_morlet_mid_{freq_tag}", feats)
        _safe_stat_summary(cwt_side[idx], f"tf_morlet_side_{freq_tag}", feats)

    return feats


def extract_modulation_features(
    left: np.ndarray,
    right: np.ndarray,
    sr: int = EXPECTED_SR,
) -> dict[str, float]:
    """Extract temporal envelope, modulation depth, and periodicity features (md_*)."""
    feats: dict[str, float] = {}
    mono = 0.5 * (left + right)

    # Analytic signal envelope via Hilbert transform (on 11025 Hz for efficient periodicity analysis)
    mod_sr: int = 11025
    mono_mod = librosa.resample(mono, orig_sr=sr, target_sr=mod_sr) if sr != mod_sr else mono
    left_mod = librosa.resample(left, orig_sr=sr, target_sr=mod_sr) if sr != mod_sr else left
    right_mod = librosa.resample(right, orig_sr=sr, target_sr=mod_sr) if sr != mod_sr else right

    analytic_mono = signal.hilbert(mono_mod)
    env_mono = np.abs(analytic_mono)

    # Smooth envelope lightly to suppress raw carrier ripple while preserving modulation beats
    win_len = max(5, int(0.02 * mod_sr))  # ~20 ms smoothing window
    kernel = np.ones(win_len, dtype=np.float64) / win_len
    env_smooth = np.convolve(env_mono, kernel, mode="same")

    # Envelope statistics & rate of change
    _safe_stat_summary(env_smooth, "md_env_mono", feats)
    env_diff = np.diff(env_smooth) * mod_sr
    _safe_stat_summary(np.abs(env_diff), "md_env_slope_abs_mono", feats)

    # Modulation depth indices:
    env_mean = float(np.mean(env_smooth))
    env_std = float(np.std(env_smooth))
    env_max = float(np.max(env_smooth))
    env_min = float(np.min(env_smooth))

    eps = 1e-12
    feats["md_depth_cv_mono"] = float(env_std / (env_mean + eps))
    feats["md_depth_minmax_mono"] = float((env_max - env_min) / (env_max + env_min + eps))
    feats["md_crest_factor_mono"] = float(env_max / (np.sqrt(np.mean(env_smooth ** 2)) + eps))

    # Inter-channel modulation depth difference (left vs right envelope variability)
    env_left = np.convolve(np.abs(signal.hilbert(left_mod)), kernel, mode="same")
    env_right = np.convolve(np.abs(signal.hilbert(right_mod)), kernel, mode="same")
    mod_idx_left = float(np.std(env_left) / (np.mean(env_left) + eps))
    mod_idx_right = float(np.std(env_right) / (np.mean(env_right) + eps))
    feats["md_depth_diff_lr"] = float(abs(mod_idx_left - mod_idx_right))

    # Periodicity & beat/modulation rate estimation via envelope autocorrelation (0.5 Hz to 40 Hz)
    centered_env = env_smooth - np.mean(env_smooth)
    autocorr = signal.correlate(centered_env, centered_env, mode="full")
    autocorr = autocorr[autocorr.size // 2 :]
    if autocorr.size > 0 and autocorr[0] > eps:
        autocorr = autocorr / autocorr[0]
    else:
        autocorr = np.zeros_like(autocorr)

    min_lag = max(1, int(mod_sr / 40.0))
    max_lag = min(autocorr.size - 1, int(mod_sr / 0.5))

    if max_lag > min_lag:
        search_region = autocorr[min_lag : max_lag + 1]
        best_rel_idx = int(np.argmax(search_region))
        best_lag = min_lag + best_rel_idx
        peak_corr = float(search_region[best_rel_idx])
        dominant_mod_hz = float(mod_sr / best_lag)
        mean_periodicity = float(np.mean(np.maximum(search_region, 0.0)))
    else:
        peak_corr = 0.0
        dominant_mod_hz = 0.0
        mean_periodicity = 0.0

    feats["md_periodicity_peak_corr"] = peak_corr
    feats["md_periodicity_dominant_hz"] = dominant_mod_hz
    feats["md_periodicity_mean_pos"] = mean_periodicity

    return feats


def _init_worker(project_root_str: str) -> None:
    global _WORKER_PROJECT_ROOT
    _WORKER_PROJECT_ROOT = Path(project_root_str)


def _process_single_row(row_dict: dict[str, Any]) -> dict[str, Any]:
    """Process one audio segment and return identifier columns + tf_*/md_* features."""
    project_root = _WORKER_PROJECT_ROOT if _WORKER_PROJECT_ROOT is not None else resolve_project_root()
    seg_rel = str(row_dict["segment_path"])
    audio_path = resolve_audio_path(seg_rel, project_root)

    if not audio_path.exists():
        raise FileNotFoundError(f"Audio segment not found: {audio_path}")

    left, right = _load_stereo_segment(audio_path, target_sr=EXPECTED_SR)
    tf_feats = extract_timefreq_features(left, right, sr=EXPECTED_SR)
    md_feats = extract_modulation_features(left, right, sr=EXPECTED_SR)

    out_row: dict[str, Any] = {
        "segment_path": row_dict["segment_path"],
        "source_file_path": row_dict.get("source_file_path", pd.NA),
        "fold": row_dict.get("fold", pd.NA),
        "group_id": row_dict.get("group_id", pd.NA),
        "label": row_dict.get("label", pd.NA),
    }
    out_row.update(tf_feats)
    out_row.update(md_feats)
    return out_row


def _log_progress(completed: int, total_rows: int, start_time: float) -> None:
    elapsed = time.perf_counter() - start_time
    pct = (completed / total_rows) * 100.0 if total_rows > 0 else 100.0
    rate = completed / elapsed if elapsed > 0 else 0.0
    remaining_sec = ((total_rows - completed) / rate) if rate > 0 else 0.0
    eta_min = remaining_sec / 60.0
    print(
        f"  [ALIVE] Processed {completed:,} / {total_rows:,} ({pct:.1f}%) | "
        f"Elapsed: {elapsed:.1f}s | ETA: ~{eta_min:.1f} min",
        flush=True,
    )


def validate_extracted_dataframe(df: pd.DataFrame) -> None:
    """Validate naming prefixes, finiteness, and row consistency before saving."""
    if df.empty:
        raise RuntimeError("Extracted feature DataFrame is empty.")

    feature_cols = [c for c in df.columns if c not in ID_COLUMNS]
    if not feature_cols:
        raise RuntimeError("No feature columns extracted.")

    invalid_prefixes = [c for c in feature_cols if not (c.startswith("tf_") or c.startswith("md_"))]
    if invalid_prefixes:
        raise ValueError(f"Disallowed feature column prefixes found: {invalid_prefixes[:10]}")

    numeric_vals = df[feature_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(numeric_vals)):
        bad_cols = [
            col for col in feature_cols if not np.all(np.isfinite(df[col].to_numpy(dtype=np.float64)))
        ]
        raise ValueError(f"Non-finite values (NaN/Inf) detected in feature columns: {bad_cols[:10]}")

    if len(df) != EXPECTED_ROW_COUNT:
        raise ValueError(
            f"Row count mismatch: extracted {len(df):,} rows, expected {EXPECTED_ROW_COUNT:,} rows."
        )


def run_timefreq_mod_extraction(
    manifest_path: str | None = None,
    output_path: str | None = None,
    workers: int | None = None,
    log_every: int = DEFAULT_LOG_EVERY,
) -> Path:
    """Run full Stage 3 time-frequency (tf_*) and modulation (md_*) feature extraction."""
    start_time = time.perf_counter()
    project_root = resolve_project_root()

    df_manifest = load_segments_manifest(project_root, manifest_override=manifest_path)

    total_rows = len(df_manifest)
    resolved_workers = workers if workers is not None else max(1, (os.cpu_count() or 2) - 1)
    resolved_workers = min(resolved_workers, max(1, total_rows))
    step = max(1, int(log_every))

    out_file = (
        resolve_audio_path(output_path, project_root)
        if output_path
        else (project_root / Path(DEFAULT_OUTPUT_REL_PATH))
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[Stage 3 - 02_extract_timefreq_mod (FULL RUN)] Segments: {total_rows:,} | "
        f"Workers: {resolved_workers} | Log every: {step}",
        flush=True,
    )
    print(f"[Stage 3 - 02_extract_timefreq_mod] Output: {out_file}", flush=True)

    rows_payload = df_manifest[list(ID_COLUMNS)].to_dict(orient="records")
    results: list[dict[str, Any]] = []

    if resolved_workers == 1:
        _init_worker(str(project_root))
        for idx, item in enumerate(rows_payload, start=1):
            results.append(_process_single_row(item))
            if idx % step == 0 or idx == total_rows:
                _log_progress(idx, total_rows, start_time)
    else:
        with ProcessPoolExecutor(
            max_workers=resolved_workers,
            initializer=_init_worker,
            initargs=(str(project_root),),
        ) as executor:
            futures = [executor.submit(_process_single_row, item) for item in rows_payload]
            completed = 0
            for fut in as_completed(futures):
                results.append(fut.result())
                completed += 1
                if completed % step == 0 or completed == total_rows:
                    _log_progress(completed, total_rows, start_time)

    df_out = pd.DataFrame(results)

    # Restore deterministic order matching the input manifest
    order_map = {seg: i for i, seg in enumerate(df_manifest["segment_path"])}
    df_out["_sort_idx"] = df_out["segment_path"].map(order_map)
    df_out = df_out.sort_values("_sort_idx").drop(columns=["_sort_idx"]).reset_index(drop=True)

    validate_extracted_dataframe(df_out)

    table = pa.Table.from_pandas(df_out, preserve_index=False)
    pq.write_table(table, out_file, compression="snappy")

    total_elapsed = time.perf_counter() - start_time
    tf_count = sum(1 for c in df_out.columns if c.startswith("tf_"))
    md_count = sum(1 for c in df_out.columns if c.startswith("md_"))
    print(
        f"[Stage 3 - 02_extract_timefreq_mod] Completed in {total_elapsed:.1f}s | "
        f"Rows: {len(df_out):,} | tf_* cols: {tf_count} | md_* cols: {md_count}",
        flush=True,
    )
    return out_file


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract time-frequency (tf_*) and modulation (md_*) features for all 64,397 segments."
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional path to a custom segment manifest CSV.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=f"Optional output .parquet path (default: {DEFAULT_OUTPUT_REL_PATH}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker processes (default: CPU count - 1).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=DEFAULT_LOG_EVERY,
        help=f"Print a progress update every N processed segments (default: {DEFAULT_LOG_EVERY}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_timefreq_mod_extraction(
        manifest_path=args.manifest,
        output_path=args.output,
        workers=args.workers,
        log_every=args.log_every,
    )