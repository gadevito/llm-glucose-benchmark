"""Ridge and GBM with the logged meals, insulin and oral drugs of the last 4 h as numeric features.

The like-for-like control for the LLM ``events`` prompt: same events, same window of time.

    uv run python -m llmdia.run_events --protocol subject
"""

from __future__ import annotations

import argparse

import pandas as pd

from llmdia.baselines import TabularRegressor
from llmdia.events import event_features, event_table
from llmdia.experiment import (
    PROCESSED,
    PROJECT_ROOT,
    load_windows,
    protocol_sets,
    score_method,
    write_results,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", choices=["subject", "temporal"], default="subject")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    windows = load_windows()
    feats = event_features(event_table(pd.read_parquet(PROCESSED / "cgm.parquet")), windows)
    sets = protocol_sets(windows, args.protocol)
    train = sets.pop("train")
    out_dir = PROJECT_ROOT / "results" / "baselines_events" / args.protocol
    results, tft = [], {}
    for kind in ("ridge", "gbm"):
        f = TabularRegressor(kind, events=feats).fit(train)
        res, tft[f.name] = score_method(f.name, sets, {s: f.predict(w) for s, w in sets.items()},
                                        out_dir / "predictions", args.n_boot)
        results.append(res)
        print("done", f.name)
    write_results(pd.concat(results, ignore_index=True), tft, out_dir)


if __name__ == "__main__":
    main()
