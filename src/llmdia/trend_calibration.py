"""How much of the gap to the numerical models is left once the forecast change is recalibrated?

The trend gain (``llmdia.errors``) describes how much of the recent 30-min trend a method carries into its
60-min forecast. Two analyses on the hourly test sample of the subject protocol:

1. Trend gain with subject-bootstrap 95% intervals, for the methods of the error analysis and the truth.
2. Linear recalibration of the forecast change: on the hourly validation sample, the actual 60-min change
   is regressed on the forecast 60-min change (intercept and slope), and the fit is applied unchanged to
   the test windows. The same is offered to every method with validation forecasts (LLMs and comparators),
   and the paired RMSE differences before and after recalibration show how much of the gap remains.

Results in results/error_analysis/trend_gain_ci.csv and recalibration.csv.

    uv run python -m llmdia.trend_calibration
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.compare import METHODS, RESULTS, load_pred, paired_table, stats
from llmdia.errors import SELECTED
from llmdia.experiment import load_windows, protocol_sets

LLM = "llm/subject/{0}_val_llm/predictions/{0}_val_llm_val_llm.parquet"
VAL = {  # method -> validation forecasts (hourly validation sample)
    "Persistence": "baselines/subject/predictions/persistence_val.parquet",
    "Ridge": "baselines/subject/predictions/ridge_val.parquet",
    "GBM": "baselines/subject/predictions/gbm_val.parquet",
    "GRU": "neural/subject/predictions/gru_val_llm.parquet",
    "Qwen3.8-27B": LLM.format("qwen-qwen3.8-27b_cgm_ctx8_direct_nothink"),
    "Qwen3.5-0.8B FT 5k": LLM.format("qwen3.5-0.8b-ft5k_cgm_ctx8_direct_nothink"),
    "Qwen3.5-0.8B FT 20k": LLM.format("qwen3.5-0.8b-ft20k_cgm_ctx8_direct_nothink"),
    "Qwen3.5-2B FT 5k": LLM.format("qwen3.5-2b-ft5k_cgm_ctx8_direct_nothink"),
}
TEST = dict(METHODS) | {"GRU": "neural/subject/predictions/gru_test_llm.parquet"}


def gain(w: pd.DataFrame, pred: np.ndarray | None) -> float:
    now = w["x_7"].to_numpy(float)
    trend = 2 * (now - w["x_5"].to_numpy(float))
    change = (w["y_4"].to_numpy(float) if pred is None else pred[:, -1]) - now
    return float(np.polyfit(trend, change, 1)[0])


def gain_ci(w: pd.DataFrame, preds: dict[str, np.ndarray | None], n_boot: int, seed: int) -> pd.DataFrame:
    subjects = w["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    rng = np.random.default_rng(seed)
    draws = [np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))]) for _ in range(n_boot)]
    rows = []
    for m, p in preds.items():
        boot = [gain(w.iloc[i], None if p is None else p[i]) for i in draws]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append({"method": m, "trend_gain": gain(w, p), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def recalibrate(val: pd.DataFrame, pred_val: np.ndarray, test: pd.DataFrame, pred_test: np.ndarray) -> np.ndarray:
    """Test forecasts with the 60-min change replaced by a + b * forecast change (a, b fitted on validation)."""
    now_v, now_t = val["x_7"].to_numpy(float), test["x_7"].to_numpy(float)
    change_v = pred_val[:, -1] - now_v
    actual_v = val["y_4"].to_numpy(float) - now_v
    if change_v.std() > 0:
        b, a = np.polyfit(change_v, actual_v, 1)
    else:  # persistence: only the mean change can be learnt
        b, a = 0.0, float(actual_v.mean())
    out = pred_test.copy()
    out[:, -1] = now_t + a + b * (pred_test[:, -1] - now_t)
    return out


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    sets = protocol_sets(load_windows(), "subject")
    test, val = sets["test_llm"], sets["val_llm"]
    out = RESULTS / "error_analysis"

    # 1. Trend gain with intervals.
    preds = {m: load_pred(TEST[m], test.index) for m in SELECTED} | {"(actual)": None}
    ci = gain_ci(test, preds, 2000, seed)
    ci.round(3).to_csv(out / "trend_gain_ci.csv", index=False)

    # 2. Recalibration of the forecast change on validation subjects.
    st_in = {m: load_pred(TEST[m], test.index) for m in VAL}
    st_in |= {f"{m} recal.": recalibrate(val, load_pred(VAL[m], val.index), test, st_in[m]) for m in VAL}
    y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    st = dict(zip(st_in, Parallel(n_jobs=-1)(
        delayed(stats)(p, y60, onset, at_risk, groups, n_boot, seed) for p in st_in.values())))
    llms = [m for m in VAL if m.startswith("Qwen")]
    pairs = [(f"{m} recal.", m) for m in VAL] + [(m, "Ridge") for m in llms] \
        + [(f"{m} recal.", "Ridge recal.") for m in llms] + [("GBM recal.", "Ridge recal."), ("GRU recal.", "Ridge recal.")]
    table = paired_table(st, pairs, n_boot)
    table = table[table["endpoint"] == "rmse_60"]
    table.round(4).to_csv(out / "recalibration.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("=== Trend gain (subject-bootstrap 95% CI) ===")
        print(ci.round(2).to_string(index=False))
        print("\n=== RMSE at 60 min before and after recalibration of the forecast change ===")
        print(table[["method", "reference", "method_value", "reference_value", "diff", "ci_low", "ci_high",
                     "p_holm"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
