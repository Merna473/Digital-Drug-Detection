from pathlib import Path
import numpy as np
import pandas as pd

parquet_path = Path("data/processed/features/features_timefreq_mod.parquet")
df = pd.read_parquet(parquet_path)

id_cols = ["segment_path", "source_file_path", "fold", "group_id", "label"]
tf_cols = [c for c in df.columns if c.startswith("tf_")]
md_cols = [c for c in df.columns if c.startswith("md_")]
feat_cols = tf_cols + md_cols

print("=== 1. Shape & Columns ===")
print("Rows:", len(df), "| Total cols:", df.shape[1])
print("tf_* count:", len(tf_cols), "| md_* count:", len(md_cols))

print("\n=== 2. Missing / Non-Finite Values ===")
num_vals = df[feat_cols].to_numpy(dtype=np.float64)
print("Any NaN/Inf in features:", not np.isfinite(num_vals).all())
present_ids = [c for c in id_cols if c in df.columns]
print("Missing in IDs:", df[present_ids].isna().sum().to_dict())
print("Duplicate segment_path:", int(df["segment_path"].duplicated().sum()))

print("\n=== 3. Constant Columns ===")
zero_var_cols = [c for c in feat_cols if df[c].nunique(dropna=False) <= 1]
print("Constant columns count:", len(zero_var_cols))
if zero_var_cols:
    print("Sample constant cols:", zero_var_cols[:10])

print("\n=== 4. Value Ranges Summary ===")
sample_cols = [c for c in [
    "tf_stft_centroid_mid_mean",
    "tf_stft_bandwidth_mid_mean",
    "tf_stft_flux_mid_mean",
    "tf_morlet_energy_mid_mean",
    "tf_morlet_energy_side_mean",
    "md_env_mono_mean",
    "md_depth_cv_mono",
    "md_depth_minmax_mono",
    "md_crest_factor_mono",
    "md_depth_diff_lr",
    "md_periodicity_peak_corr",
    "md_periodicity_mean_pos",
    "md_periodicity_dominant_hz",
] if c in df.columns]

if sample_cols:
    summary = pd.DataFrame({
        "min": df[sample_cols].min(),
        "median": df[sample_cols].median(),
        "max": df[sample_cols].max(),
    })
    print(summary.round(4))

print("\n=== 5. Labels & Folds Distribution ===")
if "label" in df.columns:
    print("Label counts:\n", df["label"].value_counts(dropna=False))
if "fold" in df.columns:
    print("Fold counts:\n", df["fold"].value_counts(dropna=False).sort_index())

compare_cols = [c for c in sample_cols if c != "md_periodicity_dominant_hz"]
if "label" in df.columns and compare_cols:
    print("\n=== 6. DD vs NDD Comparison (Median) ===")
    med_by_label = df.groupby("label")[compare_cols].median().T
    if {"DD", "NDD"}.issubset(med_by_label.columns):
        med_by_label["abs_diff"] = (med_by_label["DD"] - med_by_label["NDD"]).abs()
        med_by_label = med_by_label.sort_values("abs_diff", ascending=False)
    print(med_by_label.round(4))

    print("\n=== 7. DD vs NDD Comparison (Mean) ===")
    mean_by_label = df.groupby("label")[compare_cols].mean().T
    if {"DD", "NDD"}.issubset(mean_by_label.columns):
        mean_by_label = mean_by_label.loc[med_by_label.index]
    print(mean_by_label.round(4))

if {"fold", "label"}.issubset(df.columns):
    fold_check_cols = [c for c in [
        "md_periodicity_peak_corr",
        "md_depth_cv_mono",
        "tf_morlet_energy_side_mean",
    ] if c in df.columns]
    if fold_check_cols:
        print("\n=== 8. Consistency Across Folds (Median per Fold & Label) ===")
        print(df.groupby(["fold", "label"])[fold_check_cols].median().round(4))