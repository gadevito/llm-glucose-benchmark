"""Zero-shot evaluation of time-series foundation models under both protocols.

    uv sync --extra tsfm
    uv run python -m llmdia.run_foundation --contexts 8 96

Predictions are computed once on the union of the test windows of both protocols,
then scored per protocol with the same code as the baselines.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from llmdia.experiment import (
    PROCESSED,
    PROJECT_ROOT,
    load_windows,
    protocol_sets,
    score_method,
    write_results,
)
from llmdia.foundation import MODELS, FoundationForecaster


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--contexts", nargs="+", type=int, default=[8, 96],
                   help="history length in readings (8 = same 2 h input as the other methods)")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    windows = load_windows()
    cgm = pd.read_parquet(PROCESSED / "cgm.parquet")
    sets = {proto: {k: v for k, v in protocol_sets(windows, proto).items() if k in ("test", "test_llm")}
            for proto in ("subject", "temporal")}
    needed = windows.loc[sorted(set().union(*(s["test"].index for s in sets.values())))]
    print(f"Forecasting {len(needed)} windows")

    results = {proto: [] for proto in sets}
    tft_style = {proto: {} for proto in sets}
    for key in args.models:
        for ctx in args.contexts:
            f = FoundationForecaster(key, cgm, context=ctx)
            pred = pd.DataFrame(f.predict(needed), index=needed.index)
            print(f"{f.name}: done")
            for proto, eval_sets in sets.items():
                preds = {s: pred.loc[w.index].to_numpy(np.float64) for s, w in eval_sets.items()}
                out_dir = PROJECT_ROOT / "results" / "foundation" / proto
                res, tft_style[proto][f.name] = score_method(f.name, eval_sets, preds,
                                                             out_dir / "predictions", args.n_boot)
                results[proto].append(res)

    for proto in sets:
        print(f"\n===== protocol: {proto}")
        write_results(pd.concat(results[proto], ignore_index=True), tft_style[proto],
                      PROJECT_ROOT / "results" / "foundation" / proto)


if __name__ == "__main__":
    main()
