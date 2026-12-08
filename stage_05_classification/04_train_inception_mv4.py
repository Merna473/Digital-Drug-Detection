import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
TARGET_SAMPLE_RATE = 44100
MAX_AUDIO_SECONDS = 10.0
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 512
BATCH_SIZE = 64
EPOCHS = 12
LOG_EVERY_EPOCHS = 3
SCALER_CHUNK_SIZE = 4096
MODEL_NAME = "inception_mv4"


def configure_gpu_memory() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    if gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")


def set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_project_root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "data").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing 'data/' directory.")


def map_labels(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int).to_numpy()
    label_map = {POSITIVE_LABEL: 1, "NDD": 0, POSITIVE_LABEL.lower(): 1, "ndd": 0}
    mapped = series.astype(str).str.strip().map(label_map)
    if mapped.isna().any():
        bad_vals = series[mapped.isna()].unique().tolist()
        raise ValueError(f"Unexpected label values found: {bad_vals}")
    return mapped.astype(int).to_numpy()


def resolve_audio_path(project_root: Path, raw_path: str) -> Path:
    p = Path(str(raw_path).strip())
    if p.is_absolute():
        return p
    if (project_root / p).exists():
        return project_root / p
    for base_rel in [
        Path("data/interim/segments_10s"),
        Path("data/processed/segments_10s"),
    ]:
        candidate = project_root / base_rel / p
        if candidate.exists():
            return candidate
    return project_root / p


def compute_log_mel(audio_path: Path) -> np.ndarray:
    target_len = int(TARGET_SAMPLE_RATE * MAX_AUDIO_SECONDS)
    audio_bytes = tf.io.read_file(str(audio_path))
    waveform, sample_rate = tf.audio.decode_wav(audio_bytes, desired_channels=1)
    waveform = tf.squeeze(waveform, axis=-1)
    sample_rate = tf.cast(sample_rate, tf.int32)

    if sample_rate != TARGET_SAMPLE_RATE:
        length = tf.cast(tf.shape(waveform)[0], tf.float32)
        new_length = tf.cast(
            tf.round(length * (TARGET_SAMPLE_RATE / tf.cast(sample_rate, tf.float32))),
            tf.int32,
        )
        waveform = tf.signal.resample(waveform, new_length)

    waveform = tf.cast(waveform, tf.float32)
    cur_len = tf.shape(waveform)[0]
    if cur_len < target_len:
        waveform = tf.pad(waveform, [[0, target_len - cur_len]])
    else:
        waveform = waveform[:target_len]

    stft = tf.signal.stft(
        waveform,
        frame_length=N_FFT,
        frame_step=HOP_LENGTH,
        fft_length=N_FFT,
    )
    spectrogram = tf.abs(stft)
    num_bins = tf.shape(spectrogram)[-1]
    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=N_MELS,
        num_spectrogram_bins=num_bins,
        sample_rate=TARGET_SAMPLE_RATE,
        lower_edge_hertz=20.0,
        upper_edge_hertz=20000.0,
    )
    mel_spec = tf.matmul(spectrogram, mel_matrix)
    log_mel = tf.math.log(mel_spec + 1e-6)
    return log_mel.numpy().astype(np.float32)


def inception_mv4_block(x: tf.Tensor, filters: int) -> tf.Tensor:
    b1 = tf.keras.layers.Conv2D(filters, (1, 1), padding="same", activation="relu")(x)

    b3 = tf.keras.layers.Conv2D(filters, (1, 1), padding="same", activation="relu")(x)
    b3 = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(b3)

    b5 = tf.keras.layers.Conv2D(filters, (1, 1), padding="same", activation="relu")(x)
    b5 = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(b5)
    b5 = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(b5)

    bp = tf.keras.layers.MaxPooling2D((3, 3), strides=(1, 1), padding="same")(x)
    bp = tf.keras.layers.Conv2D(filters, (1, 1), padding="same", activation="relu")(bp)

    return tf.keras.layers.Concatenate(axis=-1)([b1, b3, b5, bp])


def build_inception_mv4(input_shape: tuple[int, int, int]) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Conv2D(32, (3, 3), strides=(2, 2), padding="same", activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.MaxPooling2D((2, 2), padding="same")(x)

    x = inception_mv4_block(x, filters=24)
    x = tf.keras.layers.MaxPooling2D((2, 2), padding="same")(x)

    x = inception_mv4_block(x, filters=32)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", dtype="float32")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_or_open_memmap(
    root: Path,
    df: pd.DataFrame,
    memmap_path: Path,
    meta_path: Path,
) -> tuple[np.memmap, int, int]:
    n_samples = len(df)
    if memmap_path.exists() and meta_path.exists():
        meta = np.load(meta_path)
        if int(meta[0]) == n_samples:
            n_frames, n_mels = int(meta[1]), int(meta[2])
            mm = np.memmap(memmap_path, dtype=np.float32, mode="r", shape=(n_samples, n_frames, n_mels))
            print(f"Loaded existing Log-Mel memmap: {memmap_path} with shape {(n_samples, n_frames, n_mels)}")
            return mm, n_frames, n_mels

    first_mel = compute_log_mel(resolve_audio_path(root, df["segment_path"].iloc[0]))
    first_mel = np.nan_to_num(first_mel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    n_frames, n_mels = first_mel.shape

    mm = np.memmap(memmap_path, dtype=np.float32, mode="w+", shape=(n_samples, n_frames, n_mels))
    mm[0] = first_mel

    total = n_samples
    for idx in range(1, total):
        mel = compute_log_mel(resolve_audio_path(root, df["segment_path"].iloc[idx]))
        mel = np.nan_to_num(mel, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        mm[idx] = mel
        if (idx + 1) % 10000 == 0 or (idx + 1) == total:
            mm.flush()
            print(f"Computed Log-Mel spectrograms: {idx + 1}/{total}")

    mm.flush()
    np.save(meta_path, np.array([n_samples, n_frames, n_mels], dtype=np.int64))
    del mm
    mm_read = np.memmap(memmap_path, dtype=np.float32, mode="r", shape=(n_samples, n_frames, n_mels))
    return mm_read, n_frames, n_mels


def fit_scaler_chunked(
    mm: np.memmap,
    indices: np.ndarray,
    n_mels: int,
    chunk_size: int = SCALER_CHUNK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    sorted_idx = np.sort(indices)
    for start in range(0, len(sorted_idx), chunk_size):
        batch_idx = sorted_idx[start : start + chunk_size]
        chunk = np.asarray(mm[batch_idx], dtype=np.float32).reshape(-1, n_mels)
        scaler.partial_fit(chunk)
    mean = scaler.mean_.astype(np.float32).reshape(1, 1, n_mels, 1)
    scale = np.where(scaler.scale_ == 0, 1.0, scaler.scale_).astype(np.float32).reshape(1, 1, n_mels, 1)
    return mean, scale


def make_dataset(
    mm: np.memmap,
    indices: np.ndarray,
    labels: np.ndarray | None,
    mean: np.ndarray,
    scale: np.ndarray,
    n_frames: int,
    n_mels: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
    repeat: bool = False,
) -> tf.data.Dataset:
    mean_1d = mean.reshape(1, 1, n_mels, 1).astype(np.float32)
    scale_1d = scale.reshape(1, 1, n_mels, 1).astype(np.float32)

    def gen():
        rng = np.random.default_rng(seed)
        while True:
            order = indices.copy()
            if shuffle:
                rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                raw_batch_idx = order[start : start + batch_size]
                sort_order = np.argsort(raw_batch_idx)
                inv_order = np.argsort(sort_order)
                sorted_idx = raw_batch_idx[sort_order]

                x_sorted = np.array(mm[sorted_idx], dtype=np.float32, copy=True)[..., np.newaxis]
                x_batch = x_sorted[inv_order]
                x_scaled = (x_batch - mean_1d) / scale_1d
                if labels is not None:
                    yield x_scaled, labels[raw_batch_idx].astype(np.float32)
                else:
                    yield x_scaled
            if not repeat:
                break

    if labels is not None:
        output_signature = (
            tf.TensorSpec(shape=(None, n_frames, n_mels, 1), dtype=tf.float32),
            tf.TensorSpec(shape=(None,), dtype=tf.float32),
        )
    else:
        output_signature = tf.TensorSpec(shape=(None, n_frames, n_mels, 1), dtype=tf.float32)

    return tf.data.Dataset.from_generator(gen, output_signature=output_signature).prefetch(1)


def run_inception_mv4_training(project_root: Path | None = None) -> pd.DataFrame:
    configure_gpu_memory()
    set_seeds(RANDOM_SEED)
    root = project_root if project_root is not None else get_project_root()
    features_path = root / "data" / "processed" / "features" / "features_merged.parquet"
    output_dir = root / "outputs" / "stage_05" / MODEL_NAME
    ckpt_dir = output_dir / "fold_checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    memmap_path = output_dir / "log_mel_specs_44k.dat"
    meta_path = output_dir / "log_mel_specs_44k_shape.npy"
    partial_metrics_path = output_dir / "fold_metrics_partial.csv"

    df = pd.read_parquet(features_path).reset_index(drop=True)

    meta_cols = ["segment_path", "source_file_path", "fold", "group_id", "label"]
    missing_meta = [c for c in meta_cols if c not in df.columns]
    if missing_meta:
        raise KeyError(f"Missing expected metadata columns: {missing_meta}")

    y_true = map_labels(df["label"])
    groups = df["group_id"]

    X_specs, n_frames, n_mels = build_or_open_memmap(root, df, memmap_path, meta_path)
    n_samples = len(df)

    oof_prob = np.zeros(n_samples, dtype=np.float64)
    oof_fold = np.full(n_samples, -1, dtype=int)

    unique_folds = sorted(df["fold"].unique())
    if len(unique_folds) == N_SPLITS:
        splits = [
            (
                int(f),
                np.flatnonzero(df["fold"].to_numpy() != f),
                np.flatnonzero(df["fold"].to_numpy() == f),
            )
            for f in unique_folds
        ]
    else:
        gkf = GroupKFold(n_splits=N_SPLITS)
        splits = [
            (fold_idx, train_idx, test_idx)
            for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(np.zeros(n_samples), y_true, groups=groups))
        ]

    fold_records: list[dict] = []
    completed_folds: set[int] = set()
    if partial_metrics_path.exists():
        existing_df = pd.read_csv(partial_metrics_path)
        for _, row in existing_df.iterrows():
            f_id = int(row["fold"])
            fold_oof_path = ckpt_dir / f"oof_fold_{f_id}.npy"
            if fold_oof_path.exists():
                fold_records.append(row.to_dict())
                completed_folds.add(f_id)
                fold_probs = np.load(fold_oof_path)
                f_test_idx = next(t_idx for s_id, _, t_idx in splits if s_id == f_id)
                oof_prob[f_test_idx] = fold_probs
                oof_fold[f_test_idx] = f_id

    for fold_id, train_idx, test_idx in splits:
        if fold_id in completed_folds:
            print(f"\n--- Skipping Fold {fold_id}/{N_SPLITS - 1} (already completed & saved) ---")
            continue

        fold_start = time.perf_counter()
        print(f"\n--- Fold {fold_id}/{N_SPLITS - 1} started (train={len(train_idx)}, test={len(test_idx)}) ---")
        set_seeds(RANDOM_SEED + fold_id)

        mean, scale = fit_scaler_chunked(X_specs, train_idx, n_mels=n_mels)
        steps_per_epoch = int(np.ceil(len(train_idx) / BATCH_SIZE))
        predict_steps = int(np.ceil(len(test_idx) / BATCH_SIZE))

        train_ds = make_dataset(
            X_specs,
            train_idx,
            y_true,
            mean,
            scale,
            n_frames=n_frames,
            n_mels=n_mels,
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=RANDOM_SEED + fold_id,
            repeat=True,
        )
        test_ds = make_dataset(
            X_specs,
            test_idx,
            None,
            mean,
            scale,
            n_frames=n_frames,
            n_mels=n_mels,
            batch_size=BATCH_SIZE,
            shuffle=False,
            seed=RANDOM_SEED + fold_id,
            repeat=False,
        )

        progress_cb = tf.keras.callbacks.LambdaCallback(
            on_epoch_end=lambda epoch, logs: (
                print(
                    f"  Fold {fold_id} | Epoch {epoch + 1}/{EPOCHS} "
                    f"| loss={logs.get('loss', 0.0):.4f} | acc={logs.get('accuracy', 0.0):.4f} "
                    f"| elapsed={time.perf_counter() - fold_start:.1f}s"
                )
                if ((epoch + 1) % LOG_EVERY_EPOCHS == 0 or (epoch + 1) == EPOCHS)
                else None
            )
        )

        model = build_inception_mv4((n_frames, n_mels, 1))
        model.fit(
            train_ds,
            epochs=EPOCHS,
            steps_per_epoch=steps_per_epoch,
            callbacks=[progress_cb],
            verbose=0,
        )

        y_prob_test = model.predict(
            test_ds,
            steps=predict_steps,
            verbose=0,
        )[: len(test_idx)].reshape(-1)
        y_pred_test = (y_prob_test >= DECISION_THRESHOLD).astype(int)
        y_test = y_true[test_idx]

        oof_prob[test_idx] = y_prob_test
        oof_fold[test_idx] = fold_id
        np.save(ckpt_dir / f"oof_fold_{fold_id}.npy", y_prob_test)

        fold_acc = accuracy_score(y_test, y_pred_test)
        fold_prec = precision_score(y_test, y_pred_test, zero_division=0)
        fold_rec = recall_score(y_test, y_pred_test, zero_division=0)
        fold_f1 = f1_score(y_test, y_pred_test, zero_division=0)
        fold_roc = roc_auc_score(y_test, y_prob_test)
        fold_pr = average_precision_score(y_test, y_prob_test)

        fold_records.append(
            {
                "model_name": MODEL_NAME,
                "fold": fold_id,
                "accuracy": fold_acc,
                "precision": fold_prec,
                "recall": fold_rec,
                "f1": fold_f1,
                "roc_auc": fold_roc,
                "pr_auc": fold_pr,
            }
        )
        pd.DataFrame(fold_records).to_csv(partial_metrics_path, index=False)

        fold_time = time.perf_counter() - fold_start
        print(
            f"--- Fold {fold_id} finished in {fold_time:.1f}s "
            f"| acc={fold_acc:.4f} | f1={fold_f1:.4f} | roc_auc={fold_roc:.4f} ---"
        )

        del model, train_ds, test_ds
        gc.collect()
        tf.keras.backend.clear_session()

    del X_specs
    gc.collect()

    oof_pred = (oof_prob >= DECISION_THRESHOLD).astype(int)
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

    metrics_df = pd.DataFrame(fold_records)
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    summary_df = pd.DataFrame(
        [
            {"model_name": MODEL_NAME, "fold": "mean", **metrics_df[metric_cols].mean(axis=0).to_dict()},
            {"model_name": MODEL_NAME, "fold": "std", **metrics_df[metric_cols].std(axis=0, ddof=1).to_dict()},
        ]
    )
    full_metrics_df = pd.concat([metrics_df, summary_df], ignore_index=True)
    metrics_path = output_dir / "fold_metrics.csv"
    full_metrics_df.to_csv(metrics_path, index=False)

    print(f"Saved OOF predictions to: {oof_path}")
    print(f"Saved fold metrics to:    {metrics_path}")
    print(f"Spectrogram shape:        ({n_samples}, {n_frames}, {n_mels})")
    print("\nFold Metrics Summary:")
    print(full_metrics_df.to_string(index=False))

    return full_metrics_df


def main() -> None:
    run_inception_mv4_training()


if __name__ == "__main__":
    main()