"""
Stage 5 - Task 6: YAMNet Classifier
File: stage_05_classification/05_train_yamnet.py

Uses YAMNet embeddings as audio representations, then trains a supervised
binary classifier on those embeddings inside each existing fold.

Important: the Stage 5 PDF specifies YAMNet representations + a classifier,
but does NOT prescribe the classifier-head algorithm. This implementation
uses LogisticRegression as the supervised head; change only if the team
has a separately agreed classifier-head specification.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

N_SPLITS = 5
RANDOM_SEED = 42
POSITIVE_LABEL = "DD"
DECISION_THRESHOLD = 0.5
MODEL_NAME = "yamnet"
YAMNET_SAMPLE_RATE = 16000
YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        if (parent / "data" / "interim" / "segments_10s").is_dir():
            return parent
        if (parent / "data" / "processed" / "features" / "features_merged.parquet").exists():
            return parent
    return here.parent.parent


def _binary_labels(series):
    normalized = series.astype(str).str.strip().str.upper()
    mapping = {"DD": 1, "NDD": 0, "1": 1, "0": 0}
    unknown = sorted(set(normalized.unique()) - set(mapping))
    if unknown:
        raise ValueError(f"Unknown label values: {unknown}. Expected DD/NDD or 1/0.")
    return normalized.map(mapping).astype(np.int8).to_numpy()


def _check_group_split(frame):
    required = {"segment_path", "source_file_path", "group_id", "fold", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"features_merged.parquet is missing required columns: {sorted(missing)}")
    folds = sorted(pd.to_numeric(frame["fold"], errors="raise").astype(int).unique().tolist())
    if folds != list(range(N_SPLITS)):
        raise ValueError(f"Expected fold values 0..4; found {folds}")
    if frame["group_id"].isna().any():
        raise ValueError("group_id contains missing values.")
    if (frame.groupby("group_id")["fold"].nunique() != 1).any():
        raise ValueError("A group_id appears in multiple folds; refusing to train.")
    for fold in range(N_SPLITS):
        train_groups = set(frame.loc[frame["fold"] != fold, "group_id"].astype(str))
        test_groups = set(frame.loc[frame["fold"] == fold, "group_id"].astype(str))
        if train_groups & test_groups:
            raise ValueError(f"Data leakage detected in fold {fold}.")


def _resolve_audio_path(root, value):
    raw = Path(str(value))
    candidates = [raw] if raw.is_absolute() else [root / raw, root / "data" / "interim" / "segments_10s" / raw]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"Audio segment not found for segment_path={value!r}. "
        "Expected the path to resolve under PROJECT_ROOT or data/interim/segments_10s."
    )


def _load_yamnet():
    try:
        import tensorflow as tf
        import tensorflow_hub as hub
    except ImportError as exc:
        raise ImportError(
            "YAMNet dependencies are missing. Install tensorflow and tensorflow-hub "
            "in the project environment before running Task 6."
        ) from exc
    model = hub.load(YAMNET_HANDLE)
    return tf, model


def _audio_to_embedding(audio_path, tf, yamnet_model):
    waveform, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    # YAMNet expects mono 16 kHz audio.
    mono = waveform.mean(axis=1)
    if sample_rate != YAMNET_SAMPLE_RATE:
        from math import gcd
        divisor = gcd(int(sample_rate), YAMNET_SAMPLE_RATE)
        mono = resample_poly(
            mono,
            YAMNET_SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32)
    scores, embeddings, spectrogram = yamnet_model(tf.convert_to_tensor(mono, dtype=tf.float32))
    # One fixed-length vector per 10-second segment: mean frame embedding.
    return np.mean(embeddings.numpy(), axis=0).astype(np.float32)


def _metrics(y_true, y_prob, fold_value):
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(np.int8)
    result = {
        "model_name": MODEL_NAME,
        "fold": fold_value,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": np.nan,
        "pr_auc": np.nan,
    }
    if len(np.unique(y_true)) == 2:
        result["roc_auc"] = roc_auc_score(y_true, y_prob)
        result["pr_auc"] = average_precision_score(y_true, y_prob)
    return result


def run_yamnet_training(project_root=None):
    root = Path(project_root).resolve() if project_root else _find_project_root()
    feature_path = root / "data" / "processed" / "features" / "features_merged.parquet"
    segments_dir = root / "data" / "interim" / "segments_10s"
    if not feature_path.exists():
        raise FileNotFoundError(f"Reference feature table not found: {feature_path}")
    if not segments_dir.is_dir():
        raise FileNotFoundError(f"Audio segments directory not found: {segments_dir}")

    frame = pd.read_parquet(feature_path)
    _check_group_split(frame)
    if len(frame) != 64397:
        warnings.warn(f"PDF specifies 64,397 rows; found {len(frame):,}. Continuing after required-column checks.")

    # Cache embeddings by segment_path so each audio segment is processed once.
    tf, yamnet_model = _load_yamnet()
    embedding_cache = {}
    embeddings = []
    for i, segment in enumerate(frame["segment_path"].astype(str), start=1):
        if segment not in embedding_cache:
            audio_path = _resolve_audio_path(root, segment)
            embedding_cache[segment] = _audio_to_embedding(audio_path, tf, yamnet_model)
        embeddings.append(embedding_cache[segment])
        if i % 500 == 0 or i == len(frame):
            print(f"YAMNet embeddings: {i:,}/{len(frame):,}")

    X = np.vstack(embeddings).astype(np.float32)
    y = _binary_labels(frame["label"])
    output_dir = root / "outputs" / "stage_05" / MODEL_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    oof = pd.DataFrame({
        "segment_path": frame["segment_path"].astype(str),
        "source_file_path": frame["source_file_path"].astype(str),
        "group_id": frame["group_id"].astype(str),
        "fold": pd.to_numeric(frame["fold"], errors="raise").astype(int),
        "y_true": y,
        "y_prob": np.nan,
        "y_pred": -1,
        "model_name": MODEL_NAME,
    })

    fold_rows = []
    fold_values = frame["fold"].astype(int).to_numpy()
    for fold in range(N_SPLITS):
        train_idx = np.flatnonzero(fold_values != fold)
        test_idx = np.flatnonzero(fold_values == fold)
        # Scaling is fitted only on the training fold to prevent leakage.
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                solver="liblinear",
            ),
        )
        classifier.fit(X[train_idx], y[train_idx])
        probabilities = classifier.predict_proba(X[test_idx])[:, 1]
        oof.loc[test_idx, "y_prob"] = probabilities
        oof.loc[test_idx, "y_pred"] = (probabilities >= DECISION_THRESHOLD).astype(np.int8)
        fold_rows.append(_metrics(y[test_idx], probabilities, fold))
        print(
            f"Fold {fold}: Accuracy={fold_rows[-1]['accuracy']:.4f}, "
            f"Precision={fold_rows[-1]['precision']:.4f}, "
            f"Recall={fold_rows[-1]['recall']:.4f}, F1={fold_rows[-1]['f1']:.4f}, "
            f"ROC-AUC={fold_rows[-1]['roc_auc']:.4f}, PR-AUC={fold_rows[-1]['pr_auc']:.4f}"
        )

    if oof["y_prob"].isna().any() or (oof["y_pred"] < 0).any():
        raise RuntimeError("OOF generation incomplete.")

    metrics = pd.DataFrame(fold_rows)
    metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
    mean_row = {"model_name": MODEL_NAME, "fold": "mean"}
    std_row = {"model_name": MODEL_NAME, "fold": "std"}
    for col in metric_cols:
        mean_row[col] = metrics[col].mean()
        std_row[col] = metrics[col].std(ddof=1)
    metrics = pd.concat([metrics, pd.DataFrame([mean_row, std_row])], ignore_index=True)

    oof.to_parquet(output_dir / "oof_predictions.parquet", index=False)
    metrics.to_csv(output_dir / "fold_metrics.csv", index=False)
    print(f"\nSaved: {output_dir / 'oof_predictions.parquet'}")
    print(f"Saved: {output_dir / 'fold_metrics.csv'}")
    print("\nMetrics summary:")
    print(metrics.to_string(index=False))
    return oof, metrics


if __name__ == "__main__":
    run_yamnet_training()
