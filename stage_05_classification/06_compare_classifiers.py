from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

MODELS = ["random_forest", "xgboost", "svm", "inception_mv4", "yamnet"]
DECISION_THRESHOLD = 0.5
METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def get_project_root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "data").exists() and (candidate / "outputs").exists():
            return candidate
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "data").exists():
            return candidate
    raise FileNotFoundError("Could not locate project root containing 'data/' directory.")


def compute_overall_oof_metrics(oof_df: pd.DataFrame, model_name: str, threshold: float = DECISION_THRESHOLD) -> dict:
    y_true = oof_df["y_true"].astype(int).to_numpy()
    y_prob = np.clip(oof_df["y_prob"].astype(float).to_numpy(), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "model_name": model_name,
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def load_model_outputs(stage_out_dir: Path, model_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_dir = stage_out_dir / model_name
    metrics_path = model_dir / "fold_metrics.csv"
    oof_path = model_dir / "oof_predictions.parquet"

    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing fold_metrics.csv for '{model_name}': {metrics_path}")
    if not oof_path.exists():
        raise FileNotFoundError(f"Missing oof_predictions.parquet for '{model_name}': {oof_path}")

    metrics_df = pd.read_csv(metrics_path)
    oof_df = pd.read_parquet(oof_path)

    if "model_name" not in metrics_df.columns:
        metrics_df = metrics_df.copy()
        metrics_df["model_name"] = model_name

    return metrics_df, oof_df


def explain_model_strengths(row: pd.Series, df: pd.DataFrame, rank_num: int) -> list[str]:
    reasons = []
    name = str(row["model_name"])
    top_roc = float(df.iloc[0]["roc_auc"]) if "roc_auc" in df.columns and len(df) > 0 else np.nan

    def is_best(col: str, higher_better: bool = True) -> bool:
        if col not in df.columns or pd.isna(row.get(col)):
            return False
        series = df[col].dropna()
        if series.empty:
            return False
        target = series.max() if higher_better else series.min()
        return np.isclose(float(row[col]), float(target), atol=1e-6)

    def rank_in(col: str, higher_better: bool = True) -> int | None:
        if col not in df.columns or pd.isna(row.get(col)):
            return None
        ordered = df.sort_values(by=col, ascending=not higher_better).reset_index(drop=True)
        matches = ordered.index[ordered["model_name"] == name].tolist()
        return int(matches[0]) + 1 if matches else None

    roc_r = rank_in("roc_auc", True)
    f1_r = rank_in("f1", True)
    pr_r = rank_in("pr_auc", True)
    ll_r = rank_in("log_loss", False)
    std_col = "roc_auc_std" if "roc_auc_std" in df.columns else None
    std_r = rank_in(std_col, False) if std_col else None

    if is_best("roc_auc", True):
        reasons.append(f"Highest mean ROC-AUC ({row['roc_auc']:.4f}) across all models")
    elif roc_r is not None:
        gap = f" (gap vs #1: -{top_roc - float(row['roc_auc']):.4f})" if not np.isnan(top_roc) else ""
        reasons.append(f"Runner-up in mean ROC-AUC ({row['roc_auc']:.4f}), ranked #{roc_r}/{len(df)}{gap}")

    if is_best("f1", True):
        reasons.append(f"Highest mean F1-score ({row['f1']:.4f}), balancing precision and recall")
    elif f1_r is not None:
        reasons.append(
            f"Strong mean F1-score ({row['f1']:.4f}), ranked #{f1_r}/{len(df)} with balanced precision and recall"
        )

    if is_best("pr_auc", True):
        reasons.append(f"Best PR-AUC ({row['pr_auc']:.4f}) for positive-class ranking")
    elif pr_r is not None:
        reasons.append(f"Strong PR-AUC ({row['pr_auc']:.4f}), ranked #{pr_r}/{len(df)} for positive-class ranking")

    if is_best("log_loss", False):
        reasons.append(f"Lowest OOF log-loss ({row['log_loss']:.4f}), indicating well-calibrated probabilities")
    elif ll_r is not None:
        reasons.append(
            f"Competitive OOF log-loss ({row['log_loss']:.4f}), ranked #{ll_r}/{len(df)} in probability calibration"
        )

    if std_col and pd.notna(row.get(std_col)):
        if is_best(std_col, False):
            reasons.append(f"Most consistent across folds (lowest ROC-AUC std = {row[std_col]:.4f})")
        elif std_r is not None and std_r <= 2:
            reasons.append(f"Consistent across folds (ROC-AUC std = {row[std_col]:.4f}, ranked #{std_r}/{len(df)})")
        else:
            reasons.append(f"Moderate fold-to-fold spread (ROC-AUC std = {row[std_col]:.4f})")

    if rank_num == 1 and len(df) > 1:
        runner_up_roc = float(df.iloc[1].get("roc_auc", np.nan))
        if not np.isnan(runner_up_roc) and "roc_auc" in row:
            diff = float(row["roc_auc"]) - runner_up_roc
            reasons.append(f"Leads #2 model ({df.iloc[1]['model_name']}) by +{diff:.4f} in mean ROC-AUC")
    elif rank_num == 2 and len(df) > 2:
        third_roc = float(df.iloc[2].get("roc_auc", np.nan))
        if not np.isnan(third_roc) and "roc_auc" in row:
            lead_over_third = float(row["roc_auc"]) - third_roc
            reasons.append(f"Leads #3 model ({df.iloc[2]['model_name']}) by +{lead_over_third:.4f} in mean ROC-AUC")

    if not reasons:
        reasons.append(
            f"Overall balance across accuracy ({row.get('accuracy', float('nan')):.4f}), "
            f"precision ({row.get('precision', float('nan')):.4f}), and recall ({row.get('recall', float('nan')):.4f})"
        )

    return reasons


def format_table(df: pd.DataFrame, columns: list[str], float_digits: int = 4) -> str:
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.colheader_justify", "center")
    formatted = df[columns].copy()
    for col in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[col]):
            formatted[col] = formatted[col].map(lambda v: f"{v:.{float_digits}f}" if pd.notna(v) else "nan")
    return formatted.to_string(index=False)


def print_model_block(row: pd.Series, reasons: list[str], rank_num: int) -> None:
    m_name = str(row["model_name"])
    print(f"\n[Rank #{rank_num}] {m_name}")
    print(
        f"  Metrics -> "
        f"Acc: {row.get('accuracy', float('nan')):.4f} | "
        f"Prec: {row.get('precision', float('nan')):.4f} | "
        f"Rec: {row.get('recall', float('nan')):.4f} | "
        f"F1: {row.get('f1', float('nan')):.4f} | "
        f"ROC-AUC: {row.get('roc_auc', float('nan')):.4f} | "
        f"PR-AUC: {row.get('pr_auc', float('nan')):.4f} | "
        f"Log-Loss: {row.get('log_loss', float('nan')):.4f}"
    )
    print("  Reasons:")
    for reason in reasons:
        print(f"    * {reason}")


def run_comparison(project_root: Path | None = None) -> pd.DataFrame:
    root = project_root if project_root is not None else get_project_root()
    stage_out_dir = root / "outputs" / "stage_05"
    comp_dir = stage_out_dir / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("STAGE 05 CLASSIFIER COMPARISON")
    print("=" * 72)
    print(f"Project root       : {root}")
    print(f"Models compared    : {', '.join(MODELS)}")
    print(f"Decision threshold : {DECISION_THRESHOLD:.2f}")
    print("-" * 72)

    all_fold_rows = []
    mean_rows = []
    std_rows = []
    oof_metric_rows = []

    for model_name in MODELS:
        metrics_df, oof_df = load_model_outputs(stage_out_dir, model_name)

        fold_only = metrics_df[metrics_df["fold"].astype(str).isin(["0", "1", "2", "3", "4"])].copy()
        if fold_only.empty:
            fold_only = metrics_df[~metrics_df["fold"].astype(str).isin(["mean", "std"])].copy()

        available_metrics = [c for c in METRIC_COLS if c in fold_only.columns]
        fold_only["fold"] = fold_only["fold"].astype(int)
        all_fold_rows.append(fold_only[["model_name", "fold", *available_metrics]])

        mean_series = fold_only[available_metrics].mean(axis=0)
        std_series = fold_only[available_metrics].std(axis=0, ddof=1)

        mean_rows.append({"model_name": model_name, **mean_series.to_dict()})
        std_rows.append({"model_name": model_name, **std_series.to_dict()})

        oof_res = compute_overall_oof_metrics(oof_df, model_name, threshold=DECISION_THRESHOLD)
        oof_metric_rows.append(oof_res)

        print(
            f"[OK] {model_name:<14} | "
            f"Folds: {len(fold_only)} | "
            f"OOF Samples: {oof_res['n_samples']} | "
            f"ROC-AUC: {mean_series.get('roc_auc', float('nan')):.4f} | "
            f"F1: {mean_series.get('f1', float('nan')):.4f}"
        )

    all_folds_df = pd.concat(all_fold_rows, ignore_index=True)
    mean_df = pd.DataFrame(mean_rows)
    std_df = pd.DataFrame(std_rows)
    oof_metrics_df = pd.DataFrame(oof_metric_rows)

    comparison_df = mean_df.merge(
        oof_metrics_df[["model_name", "log_loss", "brier_score", "tn", "fp", "fn", "tp"]],
        on="model_name",
        how="left",
    )

    for col in [c for c in METRIC_COLS if c in std_df.columns]:
        std_map = std_df.set_index("model_name")[col].to_dict()
        comparison_df[f"{col}_std"] = comparison_df["model_name"].map(std_map)

    sort_col = "roc_auc" if "roc_auc" in comparison_df.columns else comparison_df.columns[1]
    comparison_df = comparison_df.sort_values(by=sort_col, ascending=False).reset_index(drop=True)
    comparison_df["rank_by_roc_auc"] = np.arange(1, len(comparison_df) + 1)

    all_models_explanations = {}
    for idx in range(len(comparison_df)):
        row = comparison_df.iloc[idx]
        m_name = str(row["model_name"])
        all_models_explanations[m_name] = explain_model_strengths(row, comparison_df, rank_num=idx + 1)

    top_n = min(2, len(comparison_df))
    top_2_models = [str(comparison_df.iloc[i]["model_name"]) for i in range(top_n)]
    top_models_explanations = {m: all_models_explanations[m] for m in top_2_models}

    all_folds_path = comp_dir / "all_folds_metrics.csv"
    comparison_path = comp_dir / "model_comparison.csv"
    oof_metrics_path = comp_dir / "overall_oof_metrics.csv"
    summary_json_path = comp_dir / "model_comparison_summary.json"

    all_folds_df.to_csv(all_folds_path, index=False)
    comparison_df.to_csv(comparison_path, index=False)
    oof_metrics_df.to_csv(oof_metrics_path, index=False)

    best_row = comparison_df.iloc[0]
    best_model = str(best_row["model_name"])

    summary_payload = {
        "best_model_by_roc_auc": best_model,
        "top_2_models": top_2_models,
        "top_2_reasons": top_models_explanations,
        "all_models_reasons": all_models_explanations,
        "decision_threshold": DECISION_THRESHOLD,
        "models_compared": MODELS,
        "ranking": comparison_df.to_dict(orient="records"),
    }
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("MODEL COMPARISON TABLE (SORTED BY MEAN ROC-AUC)")
    print("=" * 72)
    display_cols = [
        c
        for c in [
            "rank_by_roc_auc",
            "model_name",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "roc_auc",
            "pr_auc",
            "log_loss",
        ]
        if c in comparison_df.columns
    ]
    print(format_table(comparison_df, display_cols))

    print("\n" + "=" * 72)
    print(f"OVERALL OOF CONFUSION MATRIX COUNTS (THRESHOLD = {DECISION_THRESHOLD:.2f})")
    print("=" * 72)
    cm_cols = ["model_name", "tn", "fp", "fn", "tp", "brier_score"]
    print(format_table(comparison_df, cm_cols))

    print("\n" + "=" * 72)
    print("TOP 2 MODELS & REASONS")
    print("=" * 72)
    for idx in range(top_n):
        row = comparison_df.iloc[idx]
        m_name = str(row["model_name"])
        print_model_block(row, all_models_explanations[m_name], rank_num=idx + 1)

    if len(comparison_df) > top_n:
        print("\n" + "=" * 72)
        print("REMAINING MODELS BREAKDOWN & REASONS")
        print("=" * 72)
        for idx in range(top_n, len(comparison_df)):
            row = comparison_df.iloc[idx]
            m_name = str(row["model_name"])
            print_model_block(row, all_models_explanations[m_name], rank_num=idx + 1)

    return comparison_df


def main() -> None:
    run_comparison()


if __name__ == "__main__":
    main()