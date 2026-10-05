"""Subject-level train/validation/test split.

All recordings (periods) of a subject go to the same split, so no person seen
in training (or used as a few-shot / RAG example) appears in evaluation.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from llmdia.windows import HYPO_L1

SPLITS = ("train", "val", "test")


def subject_strata(cgm: pd.DataFrame, clinical: pd.DataFrame) -> pd.DataFrame:
    """One row per subject with the stratum used for splitting.

    Strata: T1DM | T2DM without hypoglycaemia | T2DM low / high hypoglycaemia
    burden (fraction of readings < 70 mg/dL, split at the median among T2DM
    subjects with at least one event).
    """
    subj = cgm.groupby("subject_id")["cgm"].agg(hypo_fraction=lambda v: (v < HYPO_L1).mean())
    subj["diabetes_type"] = clinical.groupby("subject_id")["diabetes_type"].first()
    if clinical.groupby("subject_id")["diabetes_type"].nunique().max() > 1:
        raise ValueError("A subject has recordings with different diabetes types")

    t2_hypo = (subj["diabetes_type"] == "T2DM") & (subj["hypo_fraction"] > 0)
    median = subj.loc[t2_hypo, "hypo_fraction"].median()
    subj["stratum"] = "T2DM_none"
    subj.loc[t2_hypo & (subj["hypo_fraction"] <= median), "stratum"] = "T2DM_low"
    subj.loc[t2_hypo & (subj["hypo_fraction"] > median), "stratum"] = "T2DM_high"
    subj.loc[subj["diabetes_type"] == "T1DM", "stratum"] = "T1DM"
    return subj


def temporal_split(cgm: pd.DataFrame, windows: pd.DataFrame, horizon: int, test_size: float = 0.2,
                   val_size: float = 0.25, step_min: int = 15) -> pd.Series:
    """Within-subject chronological split, as in the TFT reference (Zhu et al., TBioCAS 2024).

    For each subject the readings are ordered in time: the last ``test_size`` is test and
    the last ``val_size`` of the remainder is validation. A window is assigned by the time
    of its targets (inputs may precede the boundary, since they are past readings); windows
    whose targets straddle a boundary are dropped (NA). Every subject is in every split.
    """
    def cutoffs(ts: pd.Series) -> pd.Series:
        ts = ts.sort_values().reset_index(drop=True)
        n_train_val = round(len(ts) * (1 - test_size))
        n_train = round(n_train_val * (1 - val_size))
        return pd.Series({"val_start": ts[n_train], "test_start": ts[n_train_val]})

    bounds = cgm.groupby("subject_id")["timestamp"].apply(cutoffs).unstack()
    first = windows["t_last"] + pd.Timedelta(minutes=step_min)
    last = windows["t_last"] + pd.Timedelta(minutes=step_min * horizon)
    b = bounds.loc[windows["subject_id"]].set_axis(windows.index)

    def region(t: pd.Series) -> pd.Series:
        r = pd.Series("train", index=t.index, dtype="string")
        r[t >= b["val_start"]] = "val"
        r[t >= b["test_start"]] = "test"
        return r

    start, end = region(first), region(last)
    return start.where(start == end).rename("split_temporal")


def split_subjects(strata: pd.DataFrame, val_size: float = 0.2, test_size: float = 0.2,
                   seed: int = 42) -> pd.Series:
    """Map subject_id -> 'train' | 'val' | 'test', stratified by ``strata['stratum']``."""
    ids, labels = strata.index.to_numpy(), strata["stratum"].to_numpy()
    rest, test = train_test_split(ids, test_size=test_size, stratify=labels, random_state=seed)
    rest_labels = strata.loc[rest, "stratum"].to_numpy()
    train, val = train_test_split(rest, test_size=val_size / (1 - test_size),
                                  stratify=rest_labels, random_state=seed)
    assignment = pd.Series(index=pd.Index(ids, name="subject_id"), dtype="string", name="split")
    assignment[train], assignment[val], assignment[test] = "train", "val", "test"
    return assignment
