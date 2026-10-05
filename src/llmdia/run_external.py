"""External validation on DiaTrend: models built on Shanghai, applied without retraining.

Shanghai-trained baselines (persistence, damped trend, Ridge, GBM, k-NN) and time-series foundation
models (2 h and 24 h of history) on the DiaTrend test windows; plus the in-dataset reference: Ridge
and GBM trained on DiaTrend itself, two-fold by subject (each test window is predicted by the model
trained on the other half of the subjects), i.e. what is lost by moving across datasets.

    uv run python -m llmdia.run_external
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from llmdia.baselines import DampedTrend, KNNAnalog, Persistence, TabularRegressor
from llmdia.experiment import (
    DATASETS,
    PROJECT_ROOT,
    load_windows,
    protocol_sets,
    score_method,
    write_results,
)

OUT = PROJECT_ROOT / "results" / "external" / "diatrend"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--foundation", nargs="*", default=["timesfm25", "chronos2"],
                   help="foundation models to run (needs the tsfm extra); none to skip")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    shanghai_train = protocol_sets(load_windows(), "subject")["train"]
    dt = load_windows(DATASETS["diatrend"] / "windows_L8_H4.parquet")
    test = protocol_sets(dt, "external")["test"]
    sets = {"test": test}
    results, tft = [], {}

    def score(name: str, pred: np.ndarray) -> None:
        res, tft[name] = score_method(name, sets, {"test": pred}, OUT / "predictions", args.n_boot)
        results.append(res)
        print("done", name)

    for f in (Persistence(), DampedTrend(k=3), TabularRegressor("ridge"), TabularRegressor("gbm"), KNNAnalog(50)):
        f.fit(shanghai_train)
        score(f"shanghai_{f.name}", f.predict(test))

    for kind in ("ridge", "gbm"):  # in-dataset reference, two-fold by subject
        pred = np.zeros((len(test), 4))
        for k in (0, 1):
            train = dt[(dt["fold"] != k) & (dt["split_external"] != "test")]
            mask = (test["fold"] == k).to_numpy()
            pred[mask] = TabularRegressor(kind).fit(train).predict(test[mask])
        score(f"diatrend_{kind}_2fold", pred)

    if args.foundation:
        from llmdia.foundation import FoundationForecaster

        cgm = pd.read_parquet(DATASETS["diatrend"] / "cgm.parquet")
        for key in args.foundation:
            for ctx in (8, 96):
                score(f"{key}_ctx{ctx}", FoundationForecaster(key, cgm, context=ctx).predict(test))

    write_results(pd.concat(results, ignore_index=True), tft, OUT)


if __name__ == "__main__":
    main()
