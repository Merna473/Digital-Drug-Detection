from pathlib import Path
import numpy as np
import pandas as pd

st_path = Path("data/processed/features/features_stereo_freq.parquet")
tf_path = Path("data/processed/features/features_timefreq_mod.parquet")

df_st = pd.read_parquet(st_path)
df_tf = pd.read_parquet(tf_path)

print("Stereo/Freq shape :", df_st.shape)
print("TimeFreq/Mod shape:", df_tf.shape)

assert len(df_st) == len(df_tf), "Row count mismatch!"
assert not df_st["segment_path"].isna().any(), "NaN in st segment_path!"
assert not df_tf["segment_path"].isna().any(), "NaN in tf segment_path!"
assert not df_st["segment_path"].duplicated().any(), "Duplicate segment_path in st!"
assert not df_tf["segment_path"].duplicated().any(), "Duplicate segment_path in tf!"

st_norm = df_st["segment_path"].astype(str).str.replace("\\", "/", regex=False).str.strip()
tf_norm = df_tf["segment_path"].astype(str).str.replace("\\", "/", regex=False).str.strip()

assert set(st_norm) == set(tf_norm), "segment_path sets do not match!"

st_indexed = df_st.assign(_key=st_norm).set_index("_key").loc[tf_norm]

for col in ["fold", "group_id", "label"]:
    if col in df_st.columns and col in df_tf.columns:
        mismatch = (st_indexed[col].astype(str).to_numpy() != df_tf[col].astype(str).to_numpy()).sum()
        print(f"Mismatch in '{col}': {mismatch}")
        assert mismatch == 0, f"Mismatch found in {col}!"

for name, d in [("stereo_freq", df_st), ("timefreq_mod", df_tf)]:
    num_cols = d.select_dtypes(include=[np.number]).columns
    bad = ~np.isfinite(d[num_cols].to_numpy(dtype=np.float64)).all()
    print(f"Non-finite numeric values in {name}: {bad}")
    assert not bad, f"NaN or Inf found in {name}!"

print("\n[OK] Both files are aligned and valid for merging.")