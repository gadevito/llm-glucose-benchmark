"""Sensitivity of the event-level hypoglycaemia results to the event definition and to where the alarm
threshold is chosen (hourly decisions on the LLM test sample, as in ``llmdia.event_metrics``).

- Event definition: one reading < 70 mg/dL (main analysis) or at least two consecutive readings.
- Threshold: the main analysis moves the alarm threshold on the test windows until there is one false
  alarm per day, a retrospective operating point. Here the threshold is also fixed on the validation
  subjects (hourly validation sample) and applied unchanged to the test subjects, which reports the
  sensitivity and the false alarms per day that a threshold set before deployment would give. Only the
  methods with validation predictions are included.

Counts of anticipable events and of test subjects with at least one event are reported for each
definition. With the validation threshold, the paired difference in sensitivity of each method against
Ridge is bootstrapped over test subjects (same draws for every method). A variant groups alarms with a
refractory period: after an alarm, the decisions of the following 60 minutes raise no alarm, so a run of
consecutive alarms counts once; its threshold is again chosen on the validation subjects for one false
alarm per day. Results in results/event_level/sensitivity.csv and sensitivity_paired.csv.

    uv run python -m llmdia.event_sensitivity
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llmdia.compare import RESULTS, holm
from llmdia.event_metrics import decisions, metrics, onsets, per_subject
from llmdia.experiment import PROCESSED, load_windows, protocol_sets
from llmdia.windows import HYPO_L1

LLM = "llm/subject/{0}/predictions/{0}_{1}.parquet"
METHODS = {  # label -> (test_llm predictions, validation predictions)
    "Persistence": ("baselines/subject/predictions/persistence_test_llm.parquet",
                    "baselines/subject/predictions/persistence_val.parquet"),
    "Linear extrapolation": ("baselines/subject/predictions/linear_trend_k3_phi1_test_llm.parquet",
                             "baselines/subject/predictions/linear_trend_k3_phi1_val.parquet"),
    "Damped trend": ("baselines/subject/predictions/damped_trend_k3_test_llm.parquet",
                     "baselines/subject/predictions/damped_trend_k3_val.parquet"),
    "Ridge": ("baselines/subject/predictions/ridge_test_llm.parquet", "baselines/subject/predictions/ridge_val.parquet"),
    "GBM": ("baselines/subject/predictions/gbm_test_llm.parquet", "baselines/subject/predictions/gbm_val.parquet"),
    "k-NN (k=50)": ("baselines_knn/subject/predictions/knn_k50_test_llm.parquet",
                    "baselines_knn/subject/predictions/knn_k50_val_llm.parquet"),
    "GRU": ("neural/subject/predictions/gru_test_llm.parquet", "neural/subject/predictions/gru_val_llm.parquet"),
    "Qwen3.8-27B": (LLM.format("qwen-qwen3.8-27b_cgm_ctx8_direct_nothink", "test_llm"),
                    LLM.format("qwen-qwen3.8-27b_cgm_ctx8_direct_nothink_val_llm", "val_llm")),
    "Qwen3.5-0.8B FT 5k": (LLM.format("qwen3.5-0.8b-ft5k_cgm_ctx8_direct_nothink", "test_llm"),
                           LLM.format("qwen3.5-0.8b-ft5k_cgm_ctx8_direct_nothink_val_llm", "val_llm")),
    "Qwen3.5-0.8B FT 20k": (LLM.format("qwen3.5-0.8b-ft20k_cgm_ctx8_direct_nothink", "test_llm"),
                            LLM.format("qwen3.5-0.8b-ft20k_cgm_ctx8_direct_nothink_val_llm", "val_llm")),
    "Qwen3.5-2B FT 5k": (LLM.format("qwen3.5-2b-ft5k_cgm_ctx8_direct_nothink", "test_llm"),
                         LLM.format("qwen3.5-2b-ft5k_cgm_ctx8_direct_nothink_val_llm", "val_llm")),
}


def load(path: str, index: pd.Index) -> np.ndarray:
    return pd.read_parquet(RESULTS / path).loc[index].filter(like="pred_").to_numpy(float)


def threshold(parts: list[dict[str, np.ndarray]], step_min: float, fa_per_day: float = 1.0) -> float:
    """Highest alarm threshold with at most ``fa_per_day`` false alarms per day (as in ``metrics``)."""
    neg = np.sort(np.concatenate([p["neg"] for p in parts]))
    k = int(np.floor(fa_per_day * sum(p["n"] for p in parts) * step_min / (60 * 24)))
    return neg[k] if k < len(neg) else np.inf


def at_threshold(parts: list[dict[str, np.ndarray]], step_min: float, c: float) -> tuple[float, float]:
    """(event sensitivity, false alarms per day) when alarming below ``c``."""
    neg = np.concatenate([p["neg"] for p in parts])
    low = np.concatenate([p["event_low"] for p in parts])
    days = sum(p["n"] for p in parts) * step_min / (60 * 24)
    return float(np.mean(low < c)) if len(low) else np.nan, float(np.sum(neg < c) / days)


REFRACTORY = np.timedelta64(60, "m")


def counts(d: pd.DataFrame, c: float, refractory: bool) -> pd.DataFrame:
    """Per subject: anticipable events, detected events, false alarms and decisions at threshold ``c``."""
    d = d.sort_values(["recording_id", "t_last"])
    alarm = (d["min_pred"] < c).to_numpy().copy()
    if refractory:
        t, rec = d["t_last"].to_numpy(), d["recording_id"].to_numpy()
        last_rec, last_t = None, None
        for i in range(len(d)):
            if rec[i] != last_rec:
                last_rec, last_t = rec[i], None
            if alarm[i] and last_t is not None and t[i] - last_t <= REFRACTORY:
                alarm[i] = False
            elif alarm[i]:
                last_t = t[i]
    d = d.assign(alarm=alarm)
    ev = d[d["event"] >= 0]
    return pd.DataFrame({
        "events": ev.groupby("subject_id")["event"].nunique(),
        "detected": ev[ev["alarm"]].groupby("subject_id")["event"].nunique(),
        "false_alarms": d[d["alarm"] & (d["event"] < 0)].groupby("subject_id").size(),
        "n": d.groupby("subject_id").size(),
    }).fillna(0)


def rates(c: pd.DataFrame, step_min: float = 60) -> tuple[float, float]:
    """(sensitivity, false alarms per day) pooled over the subjects of ``c``."""
    return c["detected"].sum() / c["events"].sum(), c["false_alarms"].sum() / (c["n"].sum() * step_min / 1440)


def refractory_threshold(d: pd.DataFrame, fa_per_day: float = 1.0) -> float:
    """Highest threshold with at most ``fa_per_day`` false alarms per day, with the refractory period."""
    grid = np.unique(np.round(d["min_pred"].to_numpy(), 1))
    lo, hi = 0, len(grid) - 1
    while lo < hi:  # false alarms grow with the threshold: binary search
        mid = (lo + hi + 1) // 2
        if rates(counts(d, grid[mid], True))[1] <= fa_per_day:
            lo = mid
        else:
            hi = mid - 1
    return float(grid[lo])


TABLE_ONLY = {"Linear extrapolation"}  # reported in the main table, outside the paired family against Ridge


def paired(test: pd.DataFrame, val: pd.DataFrame, ev_test: pd.DataFrame, ev_val: pd.DataFrame,
           n_boot: int, seed: int) -> pd.DataFrame:
    """Sensitivity at the validation threshold (with and without refractory period), paired against Ridge."""
    rows = []
    for refractory in (False, True):
        per = {}
        for m, (test_path, val_path) in METHODS.items():
            if not (RESULTS / val_path).exists() or m in TABLE_ONLY:
                continue
            dv = decisions(val, load(val_path, val.index), ev_val)
            if refractory:
                c = refractory_threshold(dv)
            else:
                c = threshold(list(per_subject(dv, ev_val).values()), 60)
            per[m] = counts(decisions(test, load(test_path, test.index), ev_test), c, refractory)
            per[m].attrs["threshold"] = c
        subjects = per["Ridge"].index.to_numpy()
        rng = np.random.default_rng(seed)
        draws = [rng.choice(subjects, len(subjects)) for _ in range(n_boot)]
        for m, c in per.items():
            sens, fa = rates(c)
            diff = np.array([rates(c.loc[s])[0] - rates(per["Ridge"].loc[s])[0] for s in draws])
            point = sens - rates(per["Ridge"])[0]
            p = min(1.0, 2 * min((np.sum(diff <= 0) + 1) / (n_boot + 1), (np.sum(diff >= 0) + 1) / (n_boot + 1)))
            rows.append({"refractory_60min": refractory, "method": m, "threshold": c.attrs["threshold"],
                         "sensitivity": sens, "false_alarms_per_day": fa, "diff_vs_ridge": point,
                         "ci_low": np.quantile(diff, 0.025), "ci_high": np.quantile(diff, 0.975),
                         "p": np.nan if m == "Ridge" else p})
    table = pd.DataFrame(rows)
    for r in (False, True):
        mask = (table["refractory_60min"] == r) & (table["method"] != "Ridge")
        table.loc[mask, "p_holm"] = holm(table.loc[mask, "p"].to_numpy())
    return table


def main(n_boot: int = 2000, seed: int = 0) -> None:
    sets = protocol_sets(load_windows(), "subject")
    test, val = sets["test_llm"], sets["val_llm"]
    cgm = pd.read_parquet(PROCESSED / "cgm.parquet")
    rows = []
    for min_readings in (1, 2):
        ev_test = onsets(cgm, sets["test"]["recording_id"].unique(), min_readings)
        ev_val = onsets(cgm, sets["val"]["recording_id"].unique(), min_readings)
        for m, (test_path, val_path) in METHODS.items():
            if not (RESULTS / val_path).exists():
                continue
            parts_val = per_subject(decisions(val, load(val_path, val.index), ev_val), ev_val)
            c = threshold(list(parts_val.values()), 60)
            parts = per_subject(decisions(test, load(test_path, test.index), ev_test), ev_test)
            keys = list(parts)
            point = metrics([parts[s] for s in keys], 60)
            sens, fa = at_threshold([parts[s] for s in keys], 60, c)
            rng = np.random.default_rng(seed)
            boot = np.array([at_threshold([parts[keys[i]] for i in rng.integers(0, len(keys), len(keys))], 60, c)
                             for _ in range(n_boot)])
            rows.append({"min_readings": min_readings, "method": m, "events": int(point["events"]),
                         "subjects_with_events": sum(len(parts[s]["event_low"]) > 0 for s in keys),
                         "test_subjects": len(keys), "days": sum(parts[s]["n"] for s in keys) / 24,
                         "event_sensitivity_at_70": point["event_sensitivity"],
                         "sens_at_1fa_day_test_threshold": point["sens_at_1fa_day"],
                         "val_threshold": c, "sens_at_val_threshold": sens,
                         "sens_ci_low": np.nanquantile(boot[:, 0], 0.025),
                         "sens_ci_high": np.nanquantile(boot[:, 0], 0.975),
                         "fa_per_day_at_val_threshold": fa})
    table = pd.DataFrame(rows)
    out = RESULTS / "event_level"
    out.mkdir(exist_ok=True)
    table.round(4).to_csv(out / "sensitivity.csv", index=False)
    pairs = paired(test, val, onsets(cgm, sets["test"]["recording_id"].unique()),
                   onsets(cgm, sets["val"]["recording_id"].unique()), n_boot, seed)
    pairs.round(4).to_csv(out / "sensitivity_paired.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(pairs.round(3).to_string(index=False))
        print(f"alarm when the minimum forecast is below the threshold (main threshold {HYPO_L1:.0f} mg/dL)")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
