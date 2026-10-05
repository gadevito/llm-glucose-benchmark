"""DiaTrend (Prioleau et al., Sci Data 2023) as an external test set for models built on Shanghai.

54 people with type 1 diabetes, CGM every 5 minutes. The data stay outside the repository (Synapse
conditions of use); only aggregate results are written to results/.

The 5-minute series is brought to the Shanghai task: duplicates (< 3 min apart) are dropped, and in
each run of regular 5-minute readings every third reading is kept, giving 15-minute readings; windows
are then built exactly as for Shanghai (8 readings -> 4 horizons, never across a gap). The evaluation
set is a fixed systematic sample of ``PER_SUBJECT`` windows per subject, so every subject weighs the
same; ``fold`` splits subjects in two halves for the in-dataset reference models.

    uv run python -m llmdia.diatrend --source ~/Personal/diabetes/diabetes_datasets/DiaTrend
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.experiment import PROCESSED
from llmdia.windows import contiguous_segments, make_windows

OUT = PROCESSED.parent / "diatrend"
PER_SUBJECT = 200
N_SUBJECTS = 54


def load_subject(source: Path, i: int) -> pd.DataFrame:
    c = pd.read_excel(source / f"Subject{i}.xlsx", sheet_name="CGM")
    c = pd.DataFrame({"timestamp": pd.to_datetime(c["date"]), "cgm": pd.to_numeric(c["mg/dl"], errors="coerce")})
    c = c.dropna().sort_values("timestamp", kind="stable")
    # Drop near-duplicate readings, keeping the first of any pair closer than 3 minutes.
    keep = np.r_[True, np.diff(c["timestamp"].to_numpy()) / np.timedelta64(1, "m") >= 3]
    c = c[keep].reset_index(drop=True)
    times, values = c["timestamp"].to_numpy(), c["cgm"].to_numpy(float)
    rows = np.concatenate([np.arange(a, b, 3) for a, b in contiguous_segments(times, values, 5.0, 1.5)])
    c = c.iloc[rows].reset_index(drop=True)
    c.insert(0, "subject_id", f"DT{i:02d}")
    c.insert(0, "recording_id", f"DT{i:02d}")
    return c


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True, help="folder with Subject1.xlsx ... Subject54.xlsx")
    args = p.parse_args()

    cgm = pd.concat(Parallel(n_jobs=8)(delayed(load_subject)(args.source.expanduser(), i)
                                       for i in range(1, N_SUBJECTS + 1)), ignore_index=True)
    windows = make_windows(cgm, lookback=8, horizon=4, interval_min=15.0, tolerance_min=2.0)

    # Fixed evaluation set: PER_SUBJECT windows evenly spread over each subject's windows.
    ordered = windows.sort_values(["subject_id", "t_last"])
    pick = ordered.groupby("subject_id", group_keys=False).apply(
        lambda g: g.iloc[np.unique(np.linspace(0, len(g) - 1, PER_SUBJECT).round().astype(int))])
    windows["split_external"] = np.where(windows.index.isin(pick.index), "test", "other")
    subjects = np.sort(windows["subject_id"].unique())
    fold = dict(zip(np.random.default_rng(0).permutation(subjects), np.arange(len(subjects)) % 2))
    windows["fold"] = windows["subject_id"].map(fold)

    OUT.mkdir(parents=True, exist_ok=True)
    cgm.to_parquet(OUT / "cgm.parquet")
    windows.to_parquet(OUT / "windows_L8_H4.parquet")
    test = windows[windows["split_external"] == "test"]
    print(f"{len(cgm):,} readings at 15 min, {len(windows):,} windows, {len(test):,} test windows "
          f"from {test['subject_id'].nunique()} subjects")
    print(f"test: currently hypo {test['currently_hypo'].mean():.2%}, hypo in next hour {test['hypo_any'].mean():.2%}, "
          f"onset {test.loc[~test['currently_hypo'], 'hypo_onset'].mean():.2%}")
    print(f"all windows: onset {windows.loc[~windows['currently_hypo'], 'hypo_onset'].mean():.2%}")


if __name__ == "__main__":
    main()
