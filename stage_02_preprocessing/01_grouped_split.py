from pathlib import Path
import numpy as np
import pandas as pd

N_SPLITS = 5
RANDOM_SEED = 42
RATIO_TOLERANCE = 0.02
MAX_PASSES = 30
SWAP_SAMPLES_PER_PASS = 12000
MISSING_CLASS_PENALTY = 100.0


def resolve_project_root() -> Path:
  cwd = Path.cwd().resolve()
  for candidate in [cwd, cwd.parent, cwd.parent.parent]:
    if (candidate / "data" / "processed" / "dataset_manifest.csv").exists():
      return candidate
  raise FileNotFoundError(
      "Could not locate project root containing"
      " data/processed/dataset_manifest.csv"
  )


def _fold_cost(
    totals: np.ndarray,
    dd: np.ndarray,
    ndd: np.ndarray,
    target_total: float,
    target_dd: float,
    target_ndd: float,
    global_ratio: float,
) -> float:
  err_total = ((totals - target_total) / max(target_total, 1.0)) ** 2
  err_dd = ((dd - target_dd) / max(target_dd, 1.0)) ** 2
  err_ndd = ((ndd - target_ndd) / max(target_ndd, 1.0)) ** 2

  ratio = np.divide(
      dd, totals, out=np.zeros(len(totals), dtype=float), where=totals > 0
  )
  err_ratio = ((ratio - global_ratio) / max(global_ratio, 1e-6)) ** 2

  missing = int((dd <= 0).sum() + (ndd <= 0).sum())

  return float(
      1.0 * err_total.sum()
      + 1.5 * err_dd.sum()
      + 1.5 * err_ndd.sum()
      + 3.0 * err_ratio.sum()
      + MISSING_CLASS_PENALTY * missing
  )


def _pack_groups_into_folds(
    groups_df: pd.DataFrame,
    n_splits: int,
    rng: np.random.Generator,
    fold_totals: np.ndarray,
    fold_dd: np.ndarray,
    fold_ndd: np.ndarray,
    target_total: float,
    target_dd: float,
    target_ndd: float,
    group_to_fold: dict[str, int],
) -> None:
  if groups_df.empty:
    return

  global_ratio = target_dd / max(target_total, 1.0)

  def cost() -> float:
    return _fold_cost(
        fold_totals,
        fold_dd,
        fold_ndd,
        target_total,
        target_dd,
        target_ndd,
        global_ratio,
    )

  perm = rng.permutation(len(groups_df))
  ordered = (
      groups_df.iloc[perm]
      .sort_values(
          by=["total_files", "dd_count", "ndd_count"],
          ascending=False,
          kind="stable",
      )
      .reset_index(drop=True)
  )

  ids = ordered["group_id"].astype(str).tolist()
  tot = ordered["total_files"].astype(int).to_numpy()
  dd = ordered["dd_count"].astype(int).to_numpy()
  nd = ordered["ndd_count"].astype(int).to_numpy()
  n = len(ids)

  assign = np.full(n, -1, dtype=int)

  def add(i: int, f: int) -> None:
    fold_totals[f] += tot[i]
    fold_dd[f] += dd[i]
    fold_ndd[f] += nd[i]

  def remove(i: int, f: int) -> None:
    fold_totals[f] -= tot[i]
    fold_dd[f] -= dd[i]
    fold_ndd[f] -= nd[i]

  for i in range(n):
    best_fold, best_cost = 0, None
    for f in range(n_splits):
      add(i, f)
      c = cost()
      remove(i, f)
      if best_cost is None or c < best_cost:
        best_cost, best_fold = c, f
    assign[i] = best_fold
    add(i, best_fold)

  current = cost()
  for _ in range(MAX_PASSES):
    improved = False

    for i in rng.permutation(n):
      src = assign[i]
      for f in range(n_splits):
        if f == src:
          continue
        remove(i, src)
        add(i, f)
        c = cost()
        if c < current - 1e-12:
          current, assign[i], src, improved = c, f, f, True
        else:
          remove(i, f)
          add(i, src)

    if n > 1:
      pairs_i = rng.integers(0, n, size=SWAP_SAMPLES_PER_PASS)
      pairs_j = rng.integers(0, n, size=SWAP_SAMPLES_PER_PASS)
      for i, j in zip(pairs_i, pairs_j):
        fi, fj = assign[i], assign[j]
        if i == j or fi == fj:
          continue
        remove(i, fi)
        remove(j, fj)
        add(i, fj)
        add(j, fi)
        c = cost()
        if c < current - 1e-12:
          current, improved = c, True
          assign[i], assign[j] = fj, fi
        else:
          remove(i, fj)
          remove(j, fi)
          add(i, fi)
          add(j, fj)

    if not improved:
      break

  for g_id, f in zip(ids, assign):
    group_to_fold[g_id] = int(f)


def _assign_group_stratified_folds(
    df: pd.DataFrame, n_splits: int = N_SPLITS, random_seed: int = RANDOM_SEED
) -> pd.Series:
  rng = np.random.default_rng(random_seed)

  work_df = df.copy()
  work_df["group_id"] = work_df["group_id"].astype(str)

  group_stats = work_df.groupby("group_id", as_index=False).agg(
      total_files=("file_path", "count"),
      dd_count=("label", lambda s: int((s == "DD").sum())),
      ndd_count=("label", lambda s: int((s == "NDD").sum())),
  )

  fold_totals = np.zeros(n_splits, dtype=int)
  fold_dd = np.zeros(n_splits, dtype=int)
  fold_ndd = np.zeros(n_splits, dtype=int)
  group_to_fold: dict[str, int] = {}

  target_total = float(group_stats["total_files"].sum()) / n_splits
  target_dd = float(group_stats["dd_count"].sum()) / n_splits
  target_ndd = float(group_stats["ndd_count"].sum()) / n_splits

  _pack_groups_into_folds(
      groups_df=group_stats,
      n_splits=n_splits,
      rng=rng,
      fold_totals=fold_totals,
      fold_dd=fold_dd,
      fold_ndd=fold_ndd,
      target_total=target_total,
      target_dd=target_dd,
      target_ndd=target_ndd,
      group_to_fold=group_to_fold,
  )

  mapped = work_df["group_id"].map(group_to_fold)
  assert (
      not mapped.isna().any()
  ), "Some group_id values were not mapped to a fold."
  return mapped.astype(int)


def _verify_no_group_leakage(df: pd.DataFrame, n_splits: int = N_SPLITS) -> None:
  global_ratio = (df["label"] == "DD").mean()

  for fold_idx in range(n_splits):
    val_df = df[df["fold"] == fold_idx]
    assert len(val_df) > 0, f"Fold {fold_idx} is empty."
    assert (
        val_df["label"] == "DD"
    ).sum() > 0, f"Fold {fold_idx} has zero DD samples."
    assert (
        val_df["label"] == "NDD"
    ).sum() > 0, f"Fold {fold_idx} has zero NDD samples."

    val_groups = set(val_df["group_id"])
    train_groups = set(df.loc[df["fold"] != fold_idx, "group_id"])
    overlap = val_groups.intersection(train_groups)
    assert (
        len(overlap) == 0
    ), f"Group leakage detected in fold {fold_idx}: {overlap}"

    fold_ratio = (val_df["label"] == "DD").mean()
    if abs(fold_ratio - global_ratio) > RATIO_TOLERANCE:
      print(
          f"[WARN] Fold {fold_idx} DD ratio {fold_ratio:.1%} deviates from "
          f"global {global_ratio:.1%} by more than {RATIO_TOLERANCE:.0%}."
      )


def run_grouped_split(
    manifest_path: Path | None = None,
    output_path: Path | None = None,
    n_splits: int = N_SPLITS,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
  print("\n============================================================")
  print("  STAGE 2 - STEP 1: 5-FOLD GROUP STRATIFIED SPLIT")
  print("============================================================\n")

  project_root = resolve_project_root()
  processed_dir = project_root / "data" / "processed"

  in_path = (
      Path(manifest_path)
      if manifest_path
      else processed_dir / "dataset_manifest.csv"
  )
  out_path = (
      Path(output_path)
      if output_path
      else processed_dir / "folds_manifest.csv"
  )

  print(f"[INFO] Project root detected : {project_root}")
  print(f"[INFO] Reading input manifest: {in_path}\n")

  df = pd.read_csv(in_path)
  clean_df = df[
      (df["is_duplicate"] == False)
      & (df["status"] == "accepted")
      & (df["channels"] == 2)
  ].copy()

  print(
      f"[INFO] Filtered clean stereo rows : {len(clean_df):,}  |  "
      f"Unique groups: {clean_df['group_id'].nunique():,}"
  )
  print(
      f"[INFO] Label counts in clean set : "
      f"DD={(clean_df['label'] == 'DD').sum():,}  |  "
      f"NDD={(clean_df['label'] == 'NDD').sum():,}\n"
  )

  print(f"[INFO] Assigning {n_splits} folds (seed={random_seed})...")
  clean_df["fold"] = _assign_group_stratified_folds(
      clean_df, n_splits=n_splits, random_seed=random_seed
  )

  print("[INFO] Checking group leakage and fold balance...")
  _verify_no_group_leakage(clean_df, n_splits=n_splits)
  print("[OK]   Zero group leakage and both classes present in every fold.\n")

  out_path.parent.mkdir(parents=True, exist_ok=True)
  clean_df.to_csv(out_path, index=False)
  print(f"[OK]   Saved folds manifest to: {out_path}\n")

  global_dd_pct = (clean_df["label"] == "DD").mean() * 100.0
  print("------------------------------------------------------------")
  print(f"  FOLD BREAKDOWN SUMMARY  (global DD ratio = {global_dd_pct:.1f}%)")
  print("------------------------------------------------------------")
  for fold_idx in range(n_splits):
    sub = clean_df[clean_df["fold"] == fold_idx]
    files_n = len(sub)
    groups_n = int(sub["group_id"].nunique())
    dd_n = int((sub["label"] == "DD").sum())
    ndd_n = int((sub["label"] == "NDD").sum())
    pct = (files_n / max(len(clean_df), 1)) * 100.0
    dd_pct = (dd_n / max(files_n, 1)) * 100.0

    print(
        f"  Fold {fold_idx}  |  Files: {files_n:4d} ({pct:4.1f}%)  |  "
        f"Groups: {groups_n:3d}  |  DD: {dd_n:3d} ({dd_pct:4.1f}%)  |  "
        f"NDD: {ndd_n:3d}"
    )

  print("------------------------------------------------------------\n")
  print("[DONE] 01_grouped_split.py completed successfully.\n")

  return clean_df


if __name__ == "__main__":
  run_grouped_split()