"""Ridge and GBM with 24 h of history, the like-for-like comparison for the 24 h foundation models/LLM.

Extra features (relative to the last reading): hourly readings from 3 h to 23 h before the last one,
and yesterday's readings around the same time of day (24 h before, and the 4 readings after it, i.e.
what happened next yesterday). Missing when the contiguous history is shorter (median-imputed).

    uv run python -m llmdia.run_history
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from llmdia.baselines import TabularRegressor
from llmdia.experiment import (
    PROCESSED,
    PROJECT_ROOT,
    load_windows,
    protocol_sets,
    score_method,
    write_results,
)
from llmdia.foundation import history

HOURLY_LAGS = range(12, 96, 4)  # readings back: 3 h ... 23 h
YESTERDAY = range(96, 91, -1)  # 24 h back and the next 4 readings of yesterday (23 h 45 ... 23 h back)


def history_features(cgm: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    hist = history(cgm, windows, 97)
    rows = np.full((len(windows), len(HOURLY_LAGS) + len(YESTERDAY) + 1), np.nan)
    for i, h in enumerate(hist):
        last = h[-1]
        for j, lag in enumerate(list(HOURLY_LAGS) + list(YESTERDAY)):
            if len(h) > lag:
                rows[i, j] = h[-1 - lag] - last
        rows[i, -1] = float(len(h) > 96)
    cols = [f"h24_lag{lag}" for lag in HOURLY_LAGS] + [f"h24_yday{lag}" for lag in YESTERDAY] + ["h24_available"]
    return pd.DataFrame(rows, index=windows.index, columns=cols)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    windows = load_windows()
    sets = protocol_sets(windows, "subject")
    train = sets.pop("train")
    needed = pd.concat([train, *sets.values()])
    needed = needed[~needed.index.duplicated()]
    feats = history_features(pd.read_parquet(PROCESSED / "cgm.parquet"), needed)
    print(f"24 h of history available for {feats['h24_available'].mean():.1%} of windows", flush=True)
    out = PROJECT_ROOT / "results" / "baselines_24h" / "subject"
    results, tft = [], {}
    for kind in ("ridge", "gbm"):
        f = TabularRegressor(kind, events=feats).fit(train)
        name = f"{kind}_24h"
        res, tft[name] = score_method(name, sets, {s: f.predict(w) for s, w in sets.items()},
                                      out / "predictions", args.n_boot)
        results.append(res)
    write_results(pd.concat(results, ignore_index=True), tft, out)


if __name__ == "__main__":
    main()
