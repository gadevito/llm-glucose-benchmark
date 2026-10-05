"""Error analysis by glycaemic situation on the LLM test set (subject protocol). Exploratory.

Strata are defined from what is known at prediction time (current glucose, recent trend,
time of day, diabetes type), so they do not select on the outcome; the actual 60-min change
is added as a descriptive stratum only. For each stratum and method: RMSE and bias at 60 min,
and the paired RMSE difference against persistence, with subject-bootstrap 95% CIs.

A second table describes how each method forecasts change ("forecast behaviour"):
how often the 60-min forecast is flat, and how much of the recent trend it extrapolates.

    uv run python -m llmdia.errors
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llmdia.compare import METHODS, RESULTS, load_pred
from llmdia.experiment import load_windows, protocol_sets

SELECTED = ["Persistence", "Ridge", "GBM", "TimesFM 2.5", "Qwen3.5-0.8B", "Qwen3.8-27B", "gpt-oss-120b",
            "GPT-6-astra", "Qwen3.5-0.8B FT 20k", "Qwen3.5-2B FT 5k"]


def strata(w: pd.DataFrame) -> dict[str, pd.Series]:
    """Stratum label of every window, per stratification."""
    now = w["x_7"]
    slope = (w["x_7"] - w["x_5"]) / 30  # mg/dL per min over the last 30 min, as CGM trend arrows
    hour = pd.to_datetime(w["t_last"]).dt.hour
    change = w["y_4"] - w["x_7"]
    return {
        "current glucose": pd.cut(now, [0, 70, 180, 250, np.inf], right=False,
                                  labels=["<70", "70-179", "180-249", ">=250"]),
        "trend (mg/dL/min)": pd.cut(slope, [-np.inf, -2, -1, 1, 2, np.inf], right=False,
                                    labels=["falling fast (<-2)", "falling (-2 to -1)", "stable (-1 to 1)",
                                            "rising (1 to 2)", "rising fast (>=2)"]),
        "time of day": pd.cut(hour, [0, 6, 12, 18, 24], right=False,
                              labels=["night 00-06", "morning 06-12", "afternoon 12-18", "evening 18-24"]),
        "diabetes type": w["subject_id"].astype(str).str[0].map({"1": "T1DM", "2": "T2DM"}),
        "actual 60-min change (descriptive)": pd.cut(change, [-np.inf, -50, -20, 20, 50, np.inf], right=False,
                                                     labels=["< -50", "-50 to -20", "-20 to 20", "20 to 50",
                                                             ">= 50"]),
    }


def stratum_table(w: pd.DataFrame, preds: dict[str, np.ndarray], n_boot: int, seed: int) -> pd.DataFrame:
    y = w["y_4"].to_numpy(float)
    subjects = w["subject_id"].to_numpy()
    keys = np.unique(subjects)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    rows = []
    for strat, labels in strata(w).items():
        for level in labels.cat.categories if hasattr(labels, "cat") else sorted(labels.unique()):
            mask = (labels == level).to_numpy()
            if mask.sum() == 0:
                continue
            # Per-subject sums in this stratum, so a bootstrap draw is a weighted sum over subjects.
            sub = pd.Categorical(subjects[mask], categories=keys)
            count = np.bincount(sub.codes, minlength=len(keys))
            weights = np.stack([np.bincount(d, minlength=len(keys)) for d in draws])  # (n_boot, n_subj)
            n_boot_win = weights @ count
            base_sse = np.bincount(sub.codes, (preds["Persistence"][mask, -1] - y[mask]) ** 2, len(keys))
            for m, pred in preds.items():
                err = pred[mask, -1] - y[mask]
                sse = np.bincount(sub.codes, err**2, len(keys))
                rmse_b = np.sqrt(weights @ sse / n_boot_win)
                diff_b = rmse_b - np.sqrt(weights @ base_sse / n_boot_win)
                rmse, base = np.sqrt(np.mean(err**2)), np.sqrt(base_sse.sum() / mask.sum())
                rows.append({
                    "stratification": strat, "stratum": level, "method": m,
                    "n_windows": int(mask.sum()), "n_subjects": int((count > 0).sum()),
                    "rmse_60": rmse, "rmse_ci_low": np.nanquantile(rmse_b, 0.025),
                    "rmse_ci_high": np.nanquantile(rmse_b, 0.975), "bias_60": err.mean(),
                    "diff_vs_persistence": rmse - base,
                    "diff_ci_low": np.nanquantile(diff_b, 0.025), "diff_ci_high": np.nanquantile(diff_b, 0.975),
                })
    return pd.DataFrame(rows)


def behaviour_table(w: pd.DataFrame, preds: dict[str, np.ndarray]) -> pd.DataFrame:
    """How each method forecasts the 60-min change relative to the recent trend and the truth."""
    now = w["x_7"].to_numpy(float)
    actual = w["y_4"].to_numpy(float) - now
    trend = 2 * (now - w["x_5"].to_numpy(float))  # recent 30-min change extrapolated to 60 min
    rows = []
    for m, pred in preds.items():
        change = pred[:, -1] - now
        rows.append({
            "method": m,
            "flat_share": np.mean(np.abs(change) < 1),
            "sd_forecast_change": change.std(),
            "corr_with_actual_change": np.corrcoef(change, actual)[0, 1] if change.std() > 0 else np.nan,
            # 0 = ignores the trend (persistence), 1 = extrapolates it linearly.
            "trend_gain": np.polyfit(trend, change, 1)[0],
            # Regression of the actual change on the forecast change: < 1 means over-reacting.
            "calibration_slope": np.polyfit(change, actual, 1)[0] if change.std() > 0 else np.nan,
        })
    rows.append({"method": "(actual)", "flat_share": np.mean(np.abs(actual) < 1), "sd_forecast_change": actual.std(),
                 "corr_with_actual_change": 1.0, "trend_gain": np.polyfit(trend, actual, 1)[0],
                 "calibration_slope": 1.0})
    return pd.DataFrame(rows)


def main(n_boot: int = 2000, seed: int = 0) -> None:
    np.seterr(invalid="ignore")  # small strata: some draws contain no window (NaN, skipped by nanquantile)
    w = protocol_sets(load_windows(), "subject")["test_llm"]
    preds = {m: load_pred(METHODS[m], w.index) for m in SELECTED}
    out_dir = RESULTS / "error_analysis"
    out_dir.mkdir(exist_ok=True)
    table = stratum_table(w, preds, n_boot, seed)
    table.round(3).to_csv(out_dir / "subject_strata.csv", index=False)
    behaviour = behaviour_table(w, preds)
    behaviour.round(3).to_csv(out_dir / "subject_behaviour.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        wide = table.pivot_table(index=["stratification", "stratum"], columns="method", values="rmse_60",
                                 sort=False)[SELECTED]
        n = table.drop_duplicates(["stratification", "stratum"]).set_index(["stratification", "stratum"])
        wide.insert(0, "subj", n["n_subjects"])
        wide.insert(0, "n", n["n_windows"])
        print("=== RMSE at 60 min by stratum ===")
        print(wide.round(1).to_string())
        bias = table.pivot_table(index=["stratification", "stratum"], columns="method", values="bias_60",
                                 sort=False)[SELECTED]
        print("\n=== Bias at 60 min (forecast - actual) by stratum ===")
        print(bias.round(1).to_string())
        print("\n=== Forecast behaviour ===")
        print(behaviour.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
