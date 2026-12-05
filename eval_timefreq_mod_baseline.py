from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

parquet_path = Path("data/processed/features/features_timefreq_mod.parquet")
df = pd.read_parquet(parquet_path)

tf_cols = [c for c in df.columns if c.startswith("tf_")]
md_cols = [c for c in df.columns if c.startswith("md_")]
both_cols = tf_cols + md_cols

y = (df["label"] == "DD").astype(int).to_numpy()
folds = df["fold"].to_numpy()
unique_folds = sorted(np.unique(folds))


def evaluate_feature_set(name: str, cols: list[str]) -> dict[str, float]:
    if not cols:
        raise ValueError(f"No columns found for feature set '{name}'.")

    X = df[cols].to_numpy(dtype=np.float32)
    fold_metrics = []
    oof_probs = np.zeros(len(df), dtype=np.float64)
    oof_preds = np.zeros(len(df), dtype=int)

    for f in unique_folds:
        train_idx = folds != f
        val_idx = folds == f

        clf = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )
        clf.fit(X[train_idx], y[train_idx])

        probs = clf.predict_proba(X[val_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)

        oof_probs[val_idx] = probs
        oof_preds[val_idx] = preds

        fold_metrics.append({
            "fold": int(f),
            "accuracy": accuracy_score(y[val_idx], preds),
            "precision": precision_score(y[val_idx], preds, zero_division=0),
            "recall": recall_score(y[val_idx], preds, zero_division=0),
            "f1": f1_score(y[val_idx], preds, zero_division=0),
            "roc_auc": roc_auc_score(y[val_idx], probs),
        })

    res_df = pd.DataFrame(fold_metrics)

    print(f"\n==================== {name} ({len(cols)} cols) ====================")
    print("--- Per-Fold Results ---")
    print(res_df.round(4).to_string(index=False))

    print("\n--- Mean ± Std Across 5 Folds ---")
    for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        print(f"{m:10s}: {res_df[m].mean():.4f} ± {res_df[m].std():.4f}")

    oof_acc = accuracy_score(y, oof_preds)
    oof_prec = precision_score(y, oof_preds, zero_division=0)
    oof_rec = recall_score(y, oof_preds, zero_division=0)
    oof_f1 = f1_score(y, oof_preds, zero_division=0)
    oof_auc = roc_auc_score(y, oof_probs)

    print("\n--- Overall Out-of-Fold (OOF) Metrics ---")
    print(f"Accuracy : {oof_acc:.4f}")
    print(f"Precision: {oof_prec:.4f}")
    print(f"Recall   : {oof_rec:.4f}")
    print(f"F1-Score : {oof_f1:.4f}")
    print(f"ROC-AUC  : {oof_auc:.4f}")

    return {
        "feature_set": name,
        "num_cols": len(cols),
        "oof_accuracy": oof_acc,
        "oof_precision": oof_prec,
        "oof_recall": oof_rec,
        "oof_f1": oof_f1,
        "oof_roc_auc": oof_auc,
    }


summary_rows = [
    evaluate_feature_set("tf_* only", tf_cols),
    evaluate_feature_set("md_* only", md_cols),
    evaluate_feature_set("tf_* + md_* combined", both_cols),
]

print("\n==================== Summary Comparison (OOF) ====================")
summary_df = pd.DataFrame(summary_rows)
print(summary_df.round(4).to_string(index=False))