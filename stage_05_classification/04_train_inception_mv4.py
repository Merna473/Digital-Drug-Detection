"""
Comparable Inception-MV4 Spectrogram experiment.

- Uses the same predefined outer folds (df["fold"]) as the 141-feature experiment.
- Uses StratifiedGroupKFold for an inner train/validation split.
- Fits the spectrogram scaler on inner-training data only.
- Uses class-weighted training, validation Macro-F1 early stopping, and best checkpoints.
- Evaluates each outer test fold with the same classification metrics.
"""

import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.signal import resample_poly
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

N_SPLITS = 5
RANDOM_SEED = 42

POSITIVE_LABEL = "DD"
NEGATIVE_LABEL = "NDD"

TARGET_SAMPLE_RATE = 44100
MAX_AUDIO_SECONDS = 10.0
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
N_AUDIO_CHANNELS = 2

# Store cached spectrograms in float16 to reduce disk usage.
# Scaling and model input remain float32.
CACHE_DTYPE = np.float16

BATCH_SIZE = 8
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 12
EARLY_STOPPING_MIN_DELTA = 0.0001
LR = 1e-3
MIN_LR = 1e-6
LR_PATIENCE = 4
LR_FACTOR = 0.5

SCALER_CHUNK_SIZE = 4096
DECISION_THRESHOLD = 0.5

MODEL_NAME = "Inception-MV4-Spectrogram"
OUTPUT_FOLDER_NAME = "inception_mv4_spectrogram_comparable"


# ---------------------------------------------------------------------
# Reproducibility and GPU
# ---------------------------------------------------------------------

def configure_gpu_memory() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass

    if gpus:
        # Mixed precision reduces GPU memory use. The final Dense layer
        # explicitly outputs float32 for numerically stable probabilities.
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print(f"GPU detected: {len(gpus)} device(s). Mixed precision enabled.")
    else:
        print("No TensorFlow GPU detected. Training will use CPU.")


def set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def get_project_root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "data").exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate project root containing the 'data/' directory."
    )


# ---------------------------------------------------------------------
# Labels and audio paths
# ---------------------------------------------------------------------

def map_labels(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        labels = series.astype(int).to_numpy()
        if not set(np.unique(labels)).issubset({0, 1}):
            raise ValueError(f"Expected numeric labels 0/1, got {np.unique(labels)}")
        return labels

    label_map = {
        "DD": 1,
        "NDD": 0,
        "dd": 1,
        "ndd": 0,
    }
    mapped = series.astype(str).str.strip().map(label_map)

    if mapped.isna().any():
        bad_values = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unexpected label values found: {bad_values}")

    return mapped.astype(int).to_numpy()


def resolve_audio_path(project_root: Path, raw_path: str) -> Path:
    path = Path(str(raw_path).strip())

    if path.is_absolute():
        candidate = path
    elif (project_root / path).exists():
        candidate = project_root / path
    else:
        possible_bases = [
            Path("data/interim/segments_10s"),
            Path("data/processed/segments_10s"),
        ]
        candidate = project_root / path
        for base_rel in possible_bases:
            possible = project_root / base_rel / path
            if possible.exists():
                candidate = possible
                break

    if not candidate.exists():
        raise FileNotFoundError(f"Audio file not found: {candidate}")

    return candidate


# ---------------------------------------------------------------------
# Stereo Log-Mel extraction
# ---------------------------------------------------------------------

def make_mel_matrix() -> tf.Tensor:
    with tf.device("/CPU:0"):
        return tf.signal.linear_to_mel_weight_matrix(
            num_mel_bins=N_MELS,
            num_spectrogram_bins=N_FFT // 2 + 1,
            sample_rate=TARGET_SAMPLE_RATE,
            lower_edge_hertz=20.0,
            upper_edge_hertz=20000.0,
            dtype=tf.float32,
        )


def resample_waveform(
    waveform: np.ndarray,
    original_sample_rate: int,
) -> np.ndarray:
    if original_sample_rate == TARGET_SAMPLE_RATE:
        return waveform.astype(np.float32, copy=False)

    divisor = math.gcd(original_sample_rate, TARGET_SAMPLE_RATE)
    up = TARGET_SAMPLE_RATE // divisor
    down = original_sample_rate // divisor

    return resample_poly(
        waveform,
        up=up,
        down=down,
        axis=0,
    ).astype(np.float32)


def channel_log_mel(
    channel_wave: tf.Tensor,
    mel_matrix: tf.Tensor,
) -> tf.Tensor:
    stft = tf.signal.stft(
        channel_wave,
        frame_length=N_FFT,
        frame_step=HOP_LENGTH,
        fft_length=N_FFT,
    )
    magnitude_spectrogram = tf.abs(stft)
    mel_spectrogram = tf.matmul(magnitude_spectrogram, mel_matrix)
    return tf.math.log(mel_spectrogram + 1e-6)


def compute_stereo_log_mel(
    audio_path: Path,
    mel_matrix: tf.Tensor,
) -> np.ndarray:
    # Spectrogram preprocessing is intentionally performed on CPU.
    with tf.device("/CPU:0"):
        audio_bytes = tf.io.read_file(str(audio_path))
        waveform_tensor, sample_rate_tensor = tf.audio.decode_wav(
            audio_bytes,
            desired_channels=N_AUDIO_CHANNELS,
        )

        original_sample_rate = int(sample_rate_tensor.numpy())
        waveform = waveform_tensor.numpy().astype(np.float32)

        if waveform.ndim != 2 or waveform.shape[1] != N_AUDIO_CHANNELS:
            raise ValueError(
                f"Expected {N_AUDIO_CHANNELS} audio channels in {audio_path}, "
                f"got shape {waveform.shape}"
            )

        waveform = resample_waveform(waveform, original_sample_rate)

        target_length = int(TARGET_SAMPLE_RATE * MAX_AUDIO_SECONDS)

        if len(waveform) < target_length:
            padding = target_length - len(waveform)
            waveform = np.pad(
                waveform,
                ((0, padding), (0, 0)),
                mode="constant",
            )
        else:
            waveform = waveform[:target_length, :]

        waveform_tensor = tf.convert_to_tensor(waveform, dtype=tf.float32)

        left_mel = channel_log_mel(waveform_tensor[:, 0], mel_matrix)
        right_mel = channel_log_mel(waveform_tensor[:, 1], mel_matrix)

        stereo_mel = tf.stack(
            [left_mel, right_mel],
            axis=-1,
        )

        result = stereo_mel.numpy().astype(np.float32)

    return np.nan_to_num(
        result,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

def dataset_fingerprint(df: pd.DataFrame) -> str:
    """
    Hash the ordered segment paths. This prevents accidentally reusing a
    memmap created for a different row order or a different dataset version.
    """
    ordered_paths = df["segment_path"].astype(str).tolist()
    payload = "\n".join(ordered_paths).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_or_open_memmap(
    project_root: Path,
    df: pd.DataFrame,
    memmap_path: Path,
    metadata_path: Path,
) -> tuple[np.memmap, int, int, int]:
    n_samples = len(df)
    fingerprint = dataset_fingerprint(df)

    if memmap_path.exists() and metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        expected_fingerprint = metadata.get("dataset_fingerprint")
        n_frames = int(metadata.get("n_frames", 0))
        n_mels = int(metadata.get("n_mels", 0))
        n_channels = int(metadata.get("n_channels", 0))

        expected_bytes = (
            n_samples * n_frames * n_mels * n_channels * np.dtype(CACHE_DTYPE).itemsize
        )

        if (
            metadata.get("n_samples") == n_samples
            and expected_fingerprint == fingerprint
            and n_frames > 0
            and n_mels == N_MELS
            and n_channels == N_AUDIO_CHANNELS
            and metadata.get("cache_dtype") == np.dtype(CACHE_DTYPE).name
            and memmap_path.stat().st_size == expected_bytes
        ):
            print(f"Using verified cached Spectrogram memmap: {memmap_path}")
            mm = np.memmap(
                memmap_path,
                dtype=CACHE_DTYPE,
                mode="r",
                shape=(n_samples, n_frames, n_mels, n_channels),
            )
            return mm, n_frames, n_mels, n_channels

    print(f"Building Stereo Log-Mel Spectrogram cache ({np.dtype(CACHE_DTYPE).name})...")
    print("This may require substantial disk space and processing time.")

    mel_matrix = make_mel_matrix()

    first_path = resolve_audio_path(
        project_root,
        df["segment_path"].iloc[0],
    )
    first_mel = compute_stereo_log_mel(first_path, mel_matrix)
    n_frames, n_mels, n_channels = first_mel.shape

    if n_mels != N_MELS or n_channels != N_AUDIO_CHANNELS:
        raise ValueError(
            f"Unexpected Spectrogram shape: {first_mel.shape}"
        )

    # mode='w+' replaces any old unverified cache at this exact path.
    mm = np.memmap(
        memmap_path,
        dtype=CACHE_DTYPE,
        mode="w+",
        shape=(n_samples, n_frames, n_mels, n_channels),
    )

    mm[0] = first_mel

    for idx in range(1, n_samples):
        audio_path = resolve_audio_path(
            project_root,
            df["segment_path"].iloc[idx],
        )
        mel = compute_stereo_log_mel(audio_path, mel_matrix)
        mm[idx] = mel

        if (idx + 1) % 1000 == 0 or (idx + 1) == n_samples:
            mm.flush()
            print(
                f"Computed Spectrograms: {idx + 1}/{n_samples}"
            )

    mm.flush()

    metadata = {
        "n_samples": n_samples,
        "n_frames": n_frames,
        "n_mels": n_mels,
        "n_channels": n_channels,
        "cache_dtype": np.dtype(CACHE_DTYPE).name,
        "dataset_fingerprint": fingerprint,
        "sample_rate": TARGET_SAMPLE_RATE,
        "max_audio_seconds": MAX_AUDIO_SECONDS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    del mm
    gc.collect()

    mm_read = np.memmap(
        memmap_path,
        dtype=CACHE_DTYPE,
        mode="r",
        shape=(n_samples, n_frames, n_mels, n_channels),
    )

    return mm_read, n_frames, n_mels, n_channels


# ---------------------------------------------------------------------
# Group-aware train/validation split
# ---------------------------------------------------------------------

def make_validation_split(
    y_outer_train: np.ndarray,
    groups_outer_train: np.ndarray,
    outer_train_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    inner_train_relative, val_relative = next(
        splitter.split(
            np.zeros(len(outer_train_indices)),
            y_outer_train,
            groups=groups_outer_train,
        )
    )

    train_indices = outer_train_indices[inner_train_relative]
    val_indices = outer_train_indices[val_relative]

    train_groups = set(groups_outer_train[inner_train_relative])
    val_groups = set(groups_outer_train[val_relative])

    if train_groups.intersection(val_groups):
        raise RuntimeError("Group leakage detected between train and validation.")

    return train_indices, val_indices


# ---------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------

def fit_scaler_chunked(
    mm: np.memmap,
    indices: np.ndarray,
    n_mels: int,
    n_channels: int,
    chunk_size: int = SCALER_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    feature_dim = n_mels * n_channels
    scaler = StandardScaler()

    sorted_indices = np.sort(indices)

    for start in range(0, len(sorted_indices), chunk_size):
        batch_indices = sorted_indices[start : start + chunk_size]
        chunk = np.asarray(
            mm[batch_indices],
            dtype=np.float32,
        ).reshape(-1, feature_dim)

        scaler.partial_fit(chunk)

    mean = scaler.mean_.astype(np.float32).reshape(
        1, 1, n_mels, n_channels
    )
    scale = np.where(
        scaler.scale_ == 0,
        1.0,
        scaler.scale_,
    ).astype(np.float32).reshape(
        1, 1, n_mels, n_channels
    )

    return mean, scale


# ---------------------------------------------------------------------
# TensorFlow datasets
# ---------------------------------------------------------------------

def make_dataset(
    mm: np.memmap,
    indices: np.ndarray,
    labels: np.ndarray | None,
    mean: np.ndarray,
    scale: np.ndarray,
    n_frames: int,
    n_mels: int,
    n_channels: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
    class_weights: dict[int, float] | None = None,
    repeat: bool = False,
) -> tf.data.Dataset:
    mean_b = mean.reshape(
        1, 1, n_mels, n_channels
    ).astype(np.float32)
    scale_b = scale.reshape(
        1, 1, n_mels, n_channels
    ).astype(np.float32)

    def generator():
        rng = np.random.default_rng(seed)

        while True:
            order = indices.copy()

            if shuffle:
                rng.shuffle(order)

            for start in range(0, len(order), batch_size):
                raw_batch_indices = order[start : start + batch_size]

                # Read memmap rows in sorted order for more efficient disk access,
                # then restore the randomized batch order.
                sort_order = np.argsort(raw_batch_indices)
                inverse_order = np.argsort(sort_order)
                sorted_indices = raw_batch_indices[sort_order]

                x_sorted = np.array(
                    mm[sorted_indices],
                    dtype=np.float32,
                    copy=True,
                )
                x_batch = x_sorted[inverse_order]

                x_scaled = (x_batch - mean_b) / scale_b
                x_scaled = x_scaled.astype(np.float32, copy=False)

                if labels is None:
                    yield x_scaled
                elif class_weights is None:
                    yield (
                        x_scaled,
                        labels[raw_batch_indices].astype(np.float32),
                    )
                else:
                    batch_labels = labels[raw_batch_indices].astype(np.int32)
                    sample_weights = np.asarray(
                        [class_weights[int(label)] for label in batch_labels],
                        dtype=np.float32,
                    )

                    yield (
                        x_scaled,
                        batch_labels.astype(np.float32),
                        sample_weights,
                    )

            if not repeat:
                break

    x_signature = tf.TensorSpec(
        shape=(None, n_frames, n_mels, n_channels),
        dtype=tf.float32,
    )

    if labels is None:
        output_signature = x_signature
    elif class_weights is None:
        output_signature = (
            x_signature,
            tf.TensorSpec(shape=(None,), dtype=tf.float32),
        )
    else:
        output_signature = (
            x_signature,
            tf.TensorSpec(shape=(None,), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.float32),
        )

    return tf.data.Dataset.from_generator(
        generator,
        output_signature=output_signature,
    ).prefetch(1)


# ---------------------------------------------------------------------
# Inception-inspired CNN architecture
# ---------------------------------------------------------------------

def inception_mv4_block(
    x: tf.Tensor,
    filters: int,
) -> tf.Tensor:
    branch_1 = tf.keras.layers.Conv2D(
        filters,
        (1, 1),
        padding="same",
        activation="relu",
    )(x)

    branch_3 = tf.keras.layers.Conv2D(
        filters,
        (1, 1),
        padding="same",
        activation="relu",
    )(x)
    branch_3 = tf.keras.layers.Conv2D(
        filters,
        (3, 3),
        padding="same",
        activation="relu",
    )(branch_3)

    branch_5 = tf.keras.layers.Conv2D(
        filters,
        (1, 1),
        padding="same",
        activation="relu",
    )(x)
    branch_5 = tf.keras.layers.Conv2D(
        filters,
        (3, 3),
        padding="same",
        activation="relu",
    )(branch_5)
    branch_5 = tf.keras.layers.Conv2D(
        filters,
        (3, 3),
        padding="same",
        activation="relu",
    )(branch_5)

    branch_pool = tf.keras.layers.MaxPooling2D(
        (3, 3),
        strides=(1, 1),
        padding="same",
    )(x)
    branch_pool = tf.keras.layers.Conv2D(
        filters,
        (1, 1),
        padding="same",
        activation="relu",
    )(branch_pool)

    return tf.keras.layers.Concatenate(axis=-1)(
        [branch_1, branch_3, branch_5, branch_pool]
    )


def build_inception_mv4(
    input_shape: tuple[int, int, int],
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape)

    x = tf.keras.layers.Conv2D(
        32,
        (3, 3),
        strides=(2, 2),
        padding="same",
        activation="relu",
    )(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D(
        (2, 2),
        padding="same",
    )(x)

    x = inception_mv4_block(x, filters=24)
    x = tf.keras.layers.MaxPooling2D(
        (2, 2),
        padding="same",
    )(x)

    x = inception_mv4_block(x, filters=32)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
        1,
        activation="sigmoid",
        dtype="float32",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="inception_mv4_spectrogram",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ---------------------------------------------------------------------
# Validation metrics and early stopping
# ---------------------------------------------------------------------

def calculate_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, float]:
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


class ValidationMetricsAndCheckpoint(tf.keras.callbacks.Callback):
    def __init__(
        self,
        validation_dataset: tf.data.Dataset,
        y_validation: np.ndarray,
        checkpoint_path: Path,
        patience: int,
        min_delta: float,
        fold_id: int,
    ):
        super().__init__()
        self.validation_dataset = validation_dataset
        self.y_validation = y_validation
        self.checkpoint_path = checkpoint_path
        self.patience = patience
        self.min_delta = min_delta
        self.fold_id = fold_id

        self.best_macro_f1 = -np.inf
        self.best_epoch = 0
        self.wait = 0
        self.history_rows: list[dict] = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}

        y_prob = self.model.predict(
            self.validation_dataset,
            verbose=0,
        ).reshape(-1)

        metrics = calculate_metrics(self.y_validation, y_prob)

        # Unweighted validation binary cross-entropy for monitoring.
        eps = 1e-7
        clipped_prob = np.clip(y_prob, eps, 1.0 - eps)
        val_loss = float(
            -np.mean(
                self.y_validation * np.log(clipped_prob)
                + (1 - self.y_validation) * np.log(1 - clipped_prob)
            )
        )

        logs["val_loss"] = val_loss
        logs["val_accuracy"] = metrics["accuracy"]
        logs["val_balanced_accuracy"] = metrics["balanced_accuracy"]
        logs["val_precision"] = metrics["precision"]
        logs["val_recall"] = metrics["recall"]
        logs["val_f1"] = metrics["f1"]
        logs["val_macro_f1"] = metrics["macro_f1"]
        logs["val_roc_auc"] = metrics["roc_auc"]
        logs["val_pr_auc"] = metrics["pr_auc"]

        row = {
            "epoch": epoch + 1,
            "train_loss": float(logs.get("loss", np.nan)),
            "val_loss": val_loss,
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            "val_f1": metrics["f1"],
            "val_macro_f1": metrics["macro_f1"],
            "val_roc_auc": metrics["roc_auc"],
            "val_pr_auc": metrics["pr_auc"],
        }
        self.history_rows.append(row)

        improved = (
            metrics["macro_f1"]
            > self.best_macro_f1 + self.min_delta
        )

        if improved:
            self.best_macro_f1 = metrics["macro_f1"]
            self.best_epoch = epoch + 1
            self.wait = 0
            self.model.save_weights(str(self.checkpoint_path))
            status = "BEST CHECKPOINT SAVED"
        else:
            self.wait += 1
            status = f"Early-stop wait: {self.wait}/{self.patience}"

        print(
            f"  Fold {self.fold_id} | Epoch {epoch + 1}/{MAX_EPOCHS} "
            f"| train_loss={row['train_loss']:.4f} "
            f"| val_macro_f1={metrics['macro_f1']:.4f} "
            f"| val_bal_acc={metrics['balanced_accuracy']:.4f} "
            f"| {status}"
        )

        if self.wait >= self.patience:
            print(
                f"  Fold {self.fold_id}: Early stopping. "
                f"Best epoch = {self.best_epoch}, "
                f"best validation Macro F1 = {self.best_macro_f1:.4f}"
            )
            self.model.stop_training = True


class ProgressCallback(tf.keras.callbacks.Callback):
    def __init__(self, fold_id: int, start_time: float):
        super().__init__()
        self.fold_id = fold_id
        self.start_time = start_time

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 3 == 0:
            logs = logs or {}
            print(
                f"  Fold {self.fold_id} progress: "
                f"epoch {epoch + 1}, "
                f"elapsed={time.perf_counter() - self.start_time:.1f}s"
            )


# ---------------------------------------------------------------------
# Test evaluation and saving
# ---------------------------------------------------------------------

def evaluate_test_fold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_fold_dir: Path,
    test_df: pd.DataFrame,
    test_indices: np.ndarray,
    fold_id: int,
) -> dict:
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)

    metrics = calculate_metrics(y_true, y_prob)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[NEGATIVE_LABEL, POSITIVE_LABEL],
        output_dict=True,
        zero_division=0,
    )

    with open(
        output_fold_dir / "classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    cm_df = pd.DataFrame(
        cm,
        index=["true_NDD", "true_DD"],
        columns=["pred_NDD", "pred_DD"],
    )
    cm_df.to_csv(output_fold_dir / "confusion_matrix.csv")

    predictions_df = pd.DataFrame(
        {
            "row_index": test_indices,
            "segment_path": test_df["segment_path"].astype(str).to_numpy(),
            "source_file_path": test_df["source_file_path"].astype(str).to_numpy(),
            "fold": fold_id,
            "group_id": test_df["group_id"].to_numpy(),
            "y_true": y_true,
            "y_prob": y_prob,
            "y_pred": y_pred,
        }
    )
    predictions_df.to_csv(
        output_fold_dir / "test_predictions.csv",
        index=False,
    )

    return metrics


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def run_inception_mv4_training(
    project_root: Path | None = None,
) -> pd.DataFrame:
    configure_gpu_memory()
    set_seeds(RANDOM_SEED)

    root = project_root if project_root is not None else get_project_root()

    features_path = (
        root
        / "data"
        / "processed"
        / "features"
        / "features_merged.parquet"
    )

    output_dir = (
        root
        / "outputs"
        / "stage_05"
        / OUTPUT_FOLDER_NAME
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    memmap_path = output_dir / "log_mel_specs_44k_stereo.dat"
    metadata_path = output_dir / "log_mel_specs_44k_stereo_metadata.json"

    print(f"Project root: {root}")
    print(f"Dataset: {features_path}")
    print(f"Output directory: {output_dir}")

    df = pd.read_parquet(features_path).reset_index(drop=True)

    required_columns = [
        "segment_path",
        "source_file_path",
        "fold",
        "group_id",
        "label",
    ]
    missing_columns = [
        column for column in required_columns if column not in df.columns
    ]
    if missing_columns:
        raise KeyError(
            f"Missing required metadata columns: {missing_columns}"
        )

    y_true = map_labels(df["label"])
    groups = df["group_id"].astype(str).to_numpy()
    fold_values = df["fold"].to_numpy()

    unique_folds = sorted(np.unique(fold_values).tolist())

    if len(unique_folds) != N_SPLITS:
        raise ValueError(
            f"Expected exactly {N_SPLITS} predefined folds, "
            f"but found {unique_folds}. "
            "This script intentionally does not silently create different folds."
        )

    # Confirm the dataset has both classes.
    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("The dataset must contain both NDD=0 and DD=1.")

    # Confirm that each group belongs to exactly one outer fold.
    group_fold_counts = (
        pd.DataFrame({"group_id": groups, "fold": fold_values})
        .groupby("group_id")["fold"]
        .nunique()
    )
    if (group_fold_counts > 1).any():
        raise ValueError(
            "Some group_id values appear in multiple outer folds. "
            "Resolve this before training to prevent group leakage."
        )

    print(f"Dataset shape: {df.shape}")
    print(f"Class counts: NDD={(y_true == 0).sum()}, DD={(y_true == 1).sum()}")
    print(f"Outer folds: {unique_folds}")

    X_specs, n_frames, n_mels, n_channels = build_or_open_memmap(
        root,
        df,
        memmap_path,
        metadata_path,
    )

    all_fold_records: list[dict] = []
    oof_prob = np.full(len(df), np.nan, dtype=np.float64)
    oof_fold = np.full(len(df), -1, dtype=int)

    for fold_id in unique_folds:
        fold_start = time.perf_counter()

        output_fold_dir = output_dir / f"fold_{fold_id}"
        output_fold_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = (
            output_fold_dir / "best_model.weights.h5"
        )

        history_path = (
            output_fold_dir / "training_history.csv"
        )

        test_predictions_path = (
            output_fold_dir / "test_predictions.csv"
        )

        metrics_path = (
            output_fold_dir / "metrics.json"
        )

        outer_train_indices = np.flatnonzero(fold_values != fold_id)
        test_indices = np.flatnonzero(fold_values == fold_id)

        print(
            f"\n========== FOLD {fold_id} =========="
        )
        print(
            f"Outer train pool: {len(outer_train_indices)} | "
            f"Test: {len(test_indices)}"
        )

        # Resume only if the fold's complete test outputs are present.
        if (
            test_predictions_path.exists()
            and metrics_path.exists()
            and history_path.exists()
            and checkpoint_path.exists()
        ):
            print(f"Fold {fold_id} already completed. Loading saved results.")

            saved_predictions = pd.read_csv(test_predictions_path)
            saved_metrics = json.loads(
                metrics_path.read_text(encoding="utf-8")
            )

            saved_indices = saved_predictions["row_index"].to_numpy(dtype=int)

            if (
                len(saved_indices) != len(test_indices)
                or set(saved_indices.tolist()) != set(test_indices.tolist())
            ):
                raise RuntimeError(
                    f"Saved predictions for fold {fold_id} do not match "
                    "the current test indices. Use a fresh output directory."
                )

            oof_prob[saved_indices] = saved_predictions["y_prob"].to_numpy()
            oof_fold[saved_indices] = fold_id

            all_fold_records.append(
                {
                    "model_name": MODEL_NAME,
                    "fold": fold_id,
                    **saved_metrics,
                    "test_samples": len(test_indices),
                    "best_epoch": int(
                        pd.read_csv(history_path)
                        .loc[
                            pd.read_csv(history_path)["val_macro_f1"].idxmax(),
                            "epoch",
                        ]
                    ),
                }
            )
            continue

        # Inner group-aware validation split, matching the tabular experiment.
        train_indices, val_indices = make_validation_split(
            y_outer_train=y_true[outer_train_indices],
            groups_outer_train=groups[outer_train_indices],
            outer_train_indices=outer_train_indices,
        )

        print(
            f"Inner train: {len(train_indices)} | "
            f"Validation: {len(val_indices)} | "
            f"Outer test: {len(test_indices)}"
        )

        # Fit scaler on inner training data only.
        mean, scale = fit_scaler_chunked(
            X_specs,
            train_indices,
            n_mels=n_mels,
            n_channels=n_channels,
        )

        np.savez_compressed(
            output_fold_dir / "spectrogram_scaler.npz",
            mean=mean,
            scale=scale,
        )

        # Balanced class weights from inner training data only.
        train_labels = y_true[train_indices]
        class_counts = np.bincount(train_labels, minlength=2)
        total_train = len(train_labels)

        class_weights = {
            0: total_train / (2.0 * max(class_counts[0], 1)),
            1: total_train / (2.0 * max(class_counts[1], 1)),
        }

        print(
            f"Class weights: NDD={class_weights[0]:.4f}, "
            f"DD={class_weights[1]:.4f}"
        )

        train_ds = make_dataset(
            mm=X_specs,
            indices=train_indices,
            labels=y_true,
            mean=mean,
            scale=scale,
            n_frames=n_frames,
            n_mels=n_mels,
            n_channels=n_channels,
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=RANDOM_SEED + fold_id,
            class_weights=class_weights,
            repeat=True,
        )

        val_ds = make_dataset(
            mm=X_specs,
            indices=val_indices,
            labels=None,
            mean=mean,
            scale=scale,
            n_frames=n_frames,
            n_mels=n_mels,
            n_channels=n_channels,
            batch_size=BATCH_SIZE,
            shuffle=False,
            seed=RANDOM_SEED + fold_id,
            repeat=False,
        )

        test_ds = make_dataset(
            mm=X_specs,
            indices=test_indices,
            labels=None,
            mean=mean,
            scale=scale,
            n_frames=n_frames,
            n_mels=n_mels,
            n_channels=n_channels,
            batch_size=BATCH_SIZE,
            shuffle=False,
            seed=RANDOM_SEED + fold_id,
            repeat=False,
        )

        steps_per_epoch = int(
            np.ceil(len(train_indices) / BATCH_SIZE)
        )

        y_val = y_true[val_indices]
        y_test = y_true[test_indices]

        model = build_inception_mv4(
            input_shape=(n_frames, n_mels, n_channels)
        )

        validation_callback = ValidationMetricsAndCheckpoint(
            validation_dataset=val_ds,
            y_validation=y_val,
            checkpoint_path=checkpoint_path,
            patience=EARLY_STOPPING_PATIENCE,
            min_delta=EARLY_STOPPING_MIN_DELTA,
            fold_id=fold_id,
        )

        reduce_lr_callback = tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_macro_f1",
            mode="max",
            factor=LR_FACTOR,
            patience=LR_PATIENCE,
            min_lr=MIN_LR,
            verbose=1,
        )

        progress_callback = ProgressCallback(
            fold_id=fold_id,
            start_time=fold_start,
        )

        model.fit(
            train_ds,
            epochs=MAX_EPOCHS,
            steps_per_epoch=steps_per_epoch,
            callbacks=[
                validation_callback,
                reduce_lr_callback,
                progress_callback,
            ],
            verbose=0,
        )

        if not checkpoint_path.exists():
            raise RuntimeError(
                f"No best checkpoint was saved for fold {fold_id}."
            )

        # Restore the best validation Macro-F1 checkpoint before test evaluation.
        model.load_weights(str(checkpoint_path))

        pd.DataFrame(
            validation_callback.history_rows
        ).to_csv(history_path, index=False)

        best_epoch = validation_callback.best_epoch
        best_val_macro_f1 = validation_callback.best_macro_f1

        print(
            f"Best checkpoint: epoch {best_epoch}, "
            f"validation Macro F1={best_val_macro_f1:.4f}"
        )

        y_prob_test = model.predict(
            test_ds,
            verbose=0,
        ).reshape(-1)

        if len(y_prob_test) != len(test_indices):
            raise RuntimeError(
                f"Fold {fold_id}: expected {len(test_indices)} predictions, "
                f"received {len(y_prob_test)}."
            )

        test_df = df.iloc[test_indices].reset_index(drop=True)

        test_metrics = evaluate_test_fold(
            y_true=y_test,
            y_prob=y_prob_test,
            output_fold_dir=output_fold_dir,
            test_df=test_df,
            test_indices=test_indices,
            fold_id=fold_id,
        )

        fold_record = {
            "model_name": MODEL_NAME,
            "fold": fold_id,
            **test_metrics,
            "test_samples": len(test_indices),
            "best_epoch": best_epoch,
            "best_validation_macro_f1": best_val_macro_f1,
        }

        all_fold_records.append(fold_record)

        with open(metrics_path, "w", encoding="utf-8") as file:
            json.dump(
                {
                    key: value
                    for key, value in test_metrics.items()
                },
                file,
                indent=2,
            )

        oof_prob[test_indices] = y_prob_test
        oof_fold[test_indices] = fold_id

        # Save partial fold summary after every completed fold.
        pd.DataFrame(all_fold_records).to_csv(
            output_dir / "fold_metrics_partial.csv",
            index=False,
        )

        print(
            f"Fold {fold_id} test results: "
            f"Accuracy={test_metrics['accuracy']:.4f}, "
            f"Balanced Accuracy={test_metrics['balanced_accuracy']:.4f}, "
            f"Macro F1={test_metrics['macro_f1']:.4f}, "
            f"ROC-AUC={test_metrics['roc_auc']:.4f}"
        )
        print(
            f"Fold {fold_id} completed in "
            f"{time.perf_counter() - fold_start:.1f}s"
        )

        del model, train_ds, val_ds, test_ds
        gc.collect()
        tf.keras.backend.clear_session()

    # Ensure every sample received exactly one out-of-fold prediction.
    if np.isnan(oof_prob).any() or (oof_fold < 0).any():
        missing_count = int(np.isnan(oof_prob).sum())
        raise RuntimeError(
            f"OOF predictions incomplete: {missing_count} samples missing."
        )

    oof_pred = (
        oof_prob >= DECISION_THRESHOLD
    ).astype(int)

    oof_df = pd.DataFrame(
        {
            "segment_path": df["segment_path"].astype(str),
            "source_file_path": df["source_file_path"].astype(str),
            "fold": oof_fold,
            "group_id": groups,
            "y_true": y_true,
            "y_prob": oof_prob,
            "y_pred": oof_pred,
            "model_name": MODEL_NAME,
        }
    )

    oof_path = output_dir / "oof_predictions.parquet"
    oof_df.to_parquet(oof_path, index=False)

    # Per-fold metrics and mean/std summary.
    metrics_df = pd.DataFrame(all_fold_records).sort_values("fold")

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "roc_auc",
        "pr_auc",
    ]

    summary_rows = [
        {
            "model_name": MODEL_NAME,
            "fold": "mean",
            **metrics_df[metric_columns].mean().to_dict(),
        },
        {
            "model_name": MODEL_NAME,
            "fold": "std",
            **metrics_df[metric_columns].std(ddof=1).to_dict(),
        },
    ]

    full_metrics_df = pd.concat(
        [
            metrics_df,
            pd.DataFrame(summary_rows),
        ],
        ignore_index=True,
    )

    metrics_output_path = output_dir / "fold_metrics.csv"
    full_metrics_df.to_csv(metrics_output_path, index=False)

    overall_report = classification_report(
        y_true,
        oof_pred,
        labels=[0, 1],
        target_names=[NEGATIVE_LABEL, POSITIVE_LABEL],
        output_dict=True,
        zero_division=0,
    )

    with open(
        output_dir / "overall_oof_classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(overall_report, file, indent=2)

    overall_cm = confusion_matrix(
        y_true,
        oof_pred,
        labels=[0, 1],
    )

    pd.DataFrame(
        overall_cm,
        index=["true_NDD", "true_DD"],
        columns=["pred_NDD", "pred_DD"],
    ).to_csv(output_dir / "overall_oof_confusion_matrix.csv")

    print("\n========== FINAL FOLD METRICS ==========")
    print(full_metrics_df.to_string(index=False))
    print(f"\nSaved OOF predictions: {oof_path}")
    print(f"Saved fold metrics: {metrics_output_path}")
    print(f"Spectrogram shape: ({len(df)}, {n_frames}, {n_mels}, {n_channels})")
    print(f"Results directory: {output_dir}")

    del X_specs
    gc.collect()

    return full_metrics_df


def main() -> None:
    run_inception_mv4_training()


if __name__ == "__main__":
    main()
