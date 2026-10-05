"""Sliding-window extraction for multi-horizon CGM forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

HYPO_L1 = 70.0  # mg/dL, level 1 hypoglycaemia threshold (ADA)
HYPO_L2 = 54.0  # mg/dL, level 2


def contiguous_segments(times: np.ndarray, values: np.ndarray, interval_min: float,
                        tolerance_min: float) -> list[tuple[int, int]]:
    """Half-open [start, end) index ranges with regular sampling and no missing values."""
    gaps = np.diff(times) / np.timedelta64(1, "m")
    regular = np.abs(gaps - interval_min) <= tolerance_min
    segments, start = [], None
    for i, ok in enumerate(~np.isnan(values)):
        if not ok:
            if start is not None:
                segments.append((start, i))
            start = None
            continue
        if start is None:
            start = i
        elif not regular[i - 1]:
            segments.append((start, i))
            start = i
    if start is not None:
        segments.append((start, len(values)))
    return segments


def make_windows(cgm: pd.DataFrame, lookback: int = 8, horizon: int = 4,
                 interval_min: float = 15.0, tolerance_min: float = 2.0,
                 stride: int = 1) -> pd.DataFrame:
    """Build (lookback -> horizon) windows that lie entirely inside a contiguous segment.

    Columns: ``x_0 .. x_{lookback-1}`` (x_{lookback-1} is the most recent reading,
    taken at ``t_last``) and ``y_1 .. y_horizon`` (readings 1..horizon steps ahead).
    """
    size = lookback + horizon
    parts = []
    for (rec, subj), g in cgm.groupby(["recording_id", "subject_id"], sort=True):
        times = g["timestamp"].to_numpy()
        values = g["cgm"].to_numpy(dtype=float)
        for a, b in contiguous_segments(times, values, interval_min, tolerance_min):
            if b - a < size:
                continue
            starts = np.arange(a, b - size + 1, stride)
            block = np.lib.stride_tricks.sliding_window_view(values[a:b], size)[starts - a]
            df = pd.DataFrame(block, columns=[f"x_{i}" for i in range(lookback)]
                              + [f"y_{h}" for h in range(1, horizon + 1)])
            df.insert(0, "recording_id", rec)
            df.insert(1, "subject_id", subj)
            df.insert(2, "t_last", times[starts + lookback - 1])
            parts.append(df)
    windows = pd.concat(parts, ignore_index=True)
    return add_labels(windows, lookback, horizon)


def systematic_subsample(windows: pd.DataFrame, every: int = 4) -> pd.DataFrame:
    """Every ``every``-th window of each recording (by time), e.g. one per hour with every=4.

    Used as the fixed evaluation set for the (expensive) LLM runs. Being a systematic
    sample, it keeps the event prevalence of the full split unbiased.
    """
    ordered = windows.sort_values(["recording_id", "t_last"])
    keep = ordered.groupby("recording_id").cumcount() % every == 0
    return ordered[keep].sort_index()


def add_labels(windows: pd.DataFrame, lookback: int, horizon: int) -> pd.DataFrame:
    """Event labels over the forecast horizon.

    ``currently_hypo`` marks windows whose last reading is already < 70 mg/dL:
    for the *onset* task these must be excluded, otherwise the "prediction"
    is just persistence of an ongoing event.
    """
    y = windows[[f"y_{h}" for h in range(1, horizon + 1)]].to_numpy()
    last = windows[f"x_{lookback - 1}"].to_numpy()
    windows["currently_hypo"] = last < HYPO_L1
    windows["hypo_any"] = (y < HYPO_L1).any(axis=1)
    windows["hypo_l2_any"] = (y < HYPO_L2).any(axis=1)
    windows["hypo_onset"] = windows["hypo_any"] & ~windows["currently_hypo"]
    return windows
