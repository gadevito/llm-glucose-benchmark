"""What changes between the Shanghai test windows and DiaTrend, and how each transferred model reacts.

Descriptive only. For the hourly Shanghai test sample (subject protocol) and the DiaTrend test windows:
glucose level and variability at the last reading, share of readings below 70 and above 180 mg/dL,
the recent 30-min change and the actual 60-min change. For the models built on Shanghai and applied to
DiaTrend without retraining: bias and RMSE at 60 min by current glucose level, and the trend gain
(``llmdia.errors``) against the trend gain of the truth in each cohort.

    uv run python -m llmdia.shift
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llmdia.compare import METHODS, RESULTS, load_pred
from llmdia.experiment import DATASETS, load_windows, protocol_sets
from llmdia.external_analysis import METHODS as DIATREND
from llmdia.trend_calibration import gain

SHANGHAI = dict(METHODS) | {"GRU": "neural/subject/predictions/gru_test_llm.parquet"}
COMPARED = ["Persistence", "Ridge", "GBM", "k-NN (k=50)", "GRU", "Qwen3.8-27B"]
LEVELS = [0, 70, 180, 250, np.inf]


def describe(w: pd.DataFrame) -> dict[str, float]:
    now = w["x_7"].to_numpy(float)
    return {"subjects": w["subject_id"].nunique(), "windows": len(w), "mean_glucose": now.mean(),
            "sd_glucose": now.std(), "below_70_pct": 100 * np.mean(now < 70), "above_180_pct": 100 * np.mean(now > 180),
            "mean_abs_30min_change": np.abs(now - w["x_5"].to_numpy(float)).mean(),
            "sd_60min_change": (w["y_4"].to_numpy(float) - now).std(), "trend_gain_actual": gain(w, None)}


def by_level(w: pd.DataFrame, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    level = pd.cut(w["x_7"], LEVELS, right=False, labels=["<70", "70-179", "180-249", ">=250"])
    rows = []
    for m, p in preds.items():
        err = pd.Series(p[:, -1] - w["y_4"].to_numpy(float), index=w.index)
        for lev, e in err.groupby(level.to_numpy(), observed=True):
            rows.append({"method": m, "level": lev, "share_pct": 100 * len(e) / len(w), "bias_60": e.mean(),
                         "rmse_60": np.sqrt(np.mean(e**2))})
        rows.append({"method": m, "level": "all", "share_pct": 100.0, "bias_60": err.mean(),
                     "rmse_60": np.sqrt(np.mean(err**2)), "trend_gain": gain(w, p)})
    return pd.DataFrame(rows)


def main() -> None:
    sh = protocol_sets(load_windows(), "subject")["test_llm"]
    dt = protocol_sets(load_windows(DATASETS["diatrend"] / "windows_L8_H4.parquet"), "external")["test"]
    cohorts = pd.DataFrame({"Shanghai test": describe(sh), "DiaTrend": describe(dt)})
    tables = []
    for name, w, paths in (("Shanghai test", sh, SHANGHAI), ("DiaTrend", dt, DIATREND)):
        preds = {m: (load_pred(paths[m], w.index) if name == "Shanghai test"
                     else pd.read_parquet(paths[m]).loc[w.index].filter(like="pred_").to_numpy(float)) for m in COMPARED}
        tables.append(by_level(w, preds).assign(cohort=name))
    table = pd.concat(tables, ignore_index=True)
    out = RESULTS / "external" / "diatrend"
    cohorts.round(3).to_csv(out / "shift_cohorts.csv")
    table.round(3).to_csv(out / "shift_by_level.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(cohorts.round(2).to_string())
        print(table.pivot_table(index=["cohort", "level"], columns="method", values="bias_60", sort=False).round(1))
        print(table.pivot_table(index=["cohort", "level"], columns="method", values="rmse_60", sort=False).round(1))
        print(table[table["level"] == "all"][["cohort", "method", "trend_gain"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
