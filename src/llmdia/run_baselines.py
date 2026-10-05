"""Fit the baselines on the train windows and evaluate them on val/test.

    uv run python -m llmdia.run_baselines --protocol subject
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from llmdia.baselines import DampedTrend, Persistence, TabularRegressor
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
    p.add_argument("--windows", type=Path, default=None)
    p.add_argument("--protocol", choices=["subject", "temporal"], default="subject",
                   help="subject: unseen subjects (primary); temporal: later data of the same subjects (TFT)")
    p.add_argument("--out-dir", type=Path, default=None, help="default: results/baselines/<protocol>")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    out_dir = args.out_dir or PROJECT_ROOT / "results" / "baselines" / args.protocol
    sets = protocol_sets(load_windows(args.windows), args.protocol)
    train = sets.pop("train")
    clinical = pd.read_parquet(PROCESSED / "clinical.parquet")

    forecasters = [
        Persistence(),
        DampedTrend(k=3, phi=1.0),
        DampedTrend(k=3),
        TabularRegressor("ridge"),
        TabularRegressor("ridge", clinical=clinical),
        TabularRegressor("gbm"),
        TabularRegressor("gbm", clinical=clinical),
    ]

    results, tft_style = [], {}
    for f in forecasters:
        f.fit(train)
        extra = f" (phi={f.phi_:.2f})" if hasattr(f, "phi_") else ""
        print(f"fitted {f.name}{extra}")
        preds = {split: f.predict(w) for split, w in sets.items()}
        res, tft_style[f.name] = score_method(f.name, sets, preds, out_dir / "predictions", args.n_boot)
        results.append(res)
    write_results(pd.concat(results, ignore_index=True), tft_style, out_dir)


if __name__ == "__main__":
    main()
