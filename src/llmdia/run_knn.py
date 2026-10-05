"""k-NN analog forecasts: the no-LLM control for the few-shot prompts, and a tuned analog baseline.

k = 5 matches the few-shot prompts (same retrieved examples). The tuned k is chosen on the validation
subjects (RMSE at 60 min); both are evaluated on val, test and the LLM test set.

    uv run python -m llmdia.run_knn --protocol subject
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from llmdia.baselines import KNNAnalog
from llmdia.experiment import PROJECT_ROOT, load_windows, protocol_sets, score_method, write_results

K_FEW_SHOT = 5
K_GRID = (5, 10, 20, 50, 100, 200, 500)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", choices=["subject", "temporal"], default="subject")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    sets = protocol_sets(load_windows(), args.protocol)
    train = sets.pop("train")
    val_rmse = {}
    for k in K_GRID:
        pred = KNNAnalog(k).fit(train).predict(sets["val"])
        val_rmse[k] = float(np.sqrt(np.mean((pred[:, -1] - sets["val"]["y_4"].to_numpy()) ** 2)))
        print(f"k={k:4d}  val RMSE 60 {val_rmse[k]:.2f}")
    best = min(val_rmse, key=val_rmse.get)
    print(f"tuned k = {best}")

    out_dir = PROJECT_ROOT / "results" / "baselines_knn" / args.protocol
    results, tft = [], {}
    for k in sorted({K_FEW_SHOT, best}):
        f = KNNAnalog(k).fit(train)
        res, tft[f.name] = score_method(f.name, sets, {s: f.predict(w) for s, w in sets.items()},
                                        out_dir / "predictions", args.n_boot)
        results.append(res)
    pd.Series(val_rmse, name="val_rmse_60").rename_axis("k").to_csv(out_dir / "k_selection.csv")
    write_results(pd.concat(results, ignore_index=True), tft, out_dir)


if __name__ == "__main__":
    main()
