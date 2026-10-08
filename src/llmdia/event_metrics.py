"""Event-level hypoglycaemia metrics: event sensitivity, false alarms per day, lead time.

    uv run python -m llmdia.event_metrics

Events come from the CGM series of the test recordings: an onset is the first reading < 70 mg/dL after
a reading >= 70 (with 15-min sampling one reading = the 15 min of the international consensus
definition). Decisions are taken at the windows' last readings, skipping those already < 70:

- alarm at decision time t when the minimum forecast is below the threshold (70 mg/dL by default);
- an event is detected if an alarm is raised at some t with the onset in (t, t + 60 min];
  lead time = onset - first such alarm;
- an alarm is false if no onset falls in (t, t + 60 min]; false alarms per day are counted over the
  days covered by decisions. False alarms in the hour after an event ends (recovery) are reported too.

"Sensitivity at 1 false alarm/day" moves the threshold until the false-alarm rate is 1 per day. With
the hourly LLM test set, decisions are hourly (lead-time resolution 1 h); the full test set gives
decisions every 15 min for the methods that have predictions on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from llmdia.windows import HYPO_L1

HORIZON = np.timedelta64(60, "m")


def onsets(cgm: pd.DataFrame, recordings, min_readings: int = 1) -> pd.DataFrame:
    """(recording_id, onset, end) for each hypoglycaemia event, from consecutive readings.

    ``min_readings`` = 2 keeps only episodes with at least two consecutive readings < 70 (at least 15 min
    observed below the threshold), a stricter reading of the consensus definition."""
    rows = []
    for rec, g in cgm[cgm["recording_id"].isin(recordings)].groupby("recording_id"):
        g = g.dropna(subset=["cgm"]).sort_values("timestamp")
        low, t = (g["cgm"].to_numpy() < HYPO_L1), g["timestamp"].to_numpy()
        for i in np.flatnonzero(low[1:] & ~low[:-1]) + 1:
            j = i
            while j + 1 < len(low) and low[j + 1]:
                j += 1
            if j - i + 1 < min_readings:
                continue
            end = t[j + 1] if j + 1 < len(t) else t[j]
            rows.append((rec, t[i], end))
    return pd.DataFrame(rows, columns=["recording_id", "onset", "end"])


def decisions(windows: pd.DataFrame, pred: np.ndarray, events: pd.DataFrame) -> pd.DataFrame:
    """One row per decision (not currently hypo): score, whether an onset follows within 60 min, which one."""
    keep = ~windows["currently_hypo"].to_numpy()
    d = windows.loc[keep, ["recording_id", "subject_id", "t_last"]].copy()
    d["min_pred"] = pred[keep].min(axis=1)
    d["event"], d["after_event"] = -1, False
    for rec, g in d.groupby("recording_id"):
        e = events[events["recording_id"] == rec]
        if e.empty:
            continue
        t = g["t_last"].to_numpy()[:, None]
        hit = (e["onset"].to_numpy()[None, :] > t) & (e["onset"].to_numpy()[None, :] <= t + HORIZON)
        first = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
        d.loc[g.index, "event"] = np.where(first >= 0, e.index.to_numpy()[np.maximum(first, 0)], -1)
        rec_after = (t >= e["end"].to_numpy()[None, :]) & (t < e["end"].to_numpy()[None, :] + HORIZON)
        d.loc[g.index, "after_event"] = rec_after.any(axis=1)
    return d


def per_subject(d: pd.DataFrame, events: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """Per subject: the min forecast of each non-event decision, and per anticipable event the lowest
    min forecast over its decisions (detected at threshold c iff below c) and the lead time at 70."""
    out = {}
    for s, g in d.groupby("subject_id"):
        ev = g["event"].to_numpy()
        lows, leads = [], []
        for k in np.unique(ev[ev >= 0]):
            e = g[ev == k]
            lows.append(e["min_pred"].min())
            alarms = e.loc[e["min_pred"] < HYPO_L1, "t_last"]
            leads.append((events.at[k, "onset"] - alarms.min()) / np.timedelta64(1, "m") if len(alarms) else np.nan)
        out[s] = {"neg": g.loc[ev < 0, "min_pred"].to_numpy(),
                  "neg_after": g.loc[(ev < 0) & g["after_event"].to_numpy(), "min_pred"].to_numpy(),
                  "event_low": np.array(lows), "lead": np.array(leads), "n": len(g)}
    return out


def metrics(parts: list[dict[str, np.ndarray]], step_min: float, fa_per_day: float = 1.0) -> dict[str, float]:
    neg = np.concatenate([p["neg"] for p in parts])
    neg_after = np.concatenate([p["neg_after"] for p in parts])
    low = np.concatenate([p["event_low"] for p in parts])
    lead = np.concatenate([p["lead"] for p in parts])
    days = sum(p["n"] for p in parts) * step_min / (60 * 24)
    k = int(np.floor(fa_per_day * days))
    srt = np.sort(neg)
    threshold = srt[k] if k < len(srt) else np.inf  # at most k false alarms below it
    return {"events": float(len(low)),
            "event_sensitivity": float(np.mean(low < HYPO_L1)) if len(low) else np.nan,
            "false_alarms_per_day": float(np.sum(neg < HYPO_L1) / days),
            "median_lead_min": float(np.nanmedian(lead)) if np.any(~np.isnan(lead)) else np.nan,
            "false_alarms_after_event_per_day": float(np.sum(neg_after < HYPO_L1) / days),
            "sens_at_1fa_day": float(np.mean(low < threshold)) if len(low) else np.nan}


def evaluate(windows: pd.DataFrame, pred: np.ndarray, events: pd.DataFrame, step_min: float,
             n_boot: int = 1000, seed: int = 0) -> dict[str, float]:
    """Point estimates and subject-bootstrap 95% CIs."""
    subj = per_subject(decisions(windows, pred, events), events)
    keys = list(subj)
    point = metrics([subj[s] for s in keys], step_min)
    rng = np.random.default_rng(seed)
    boots = pd.DataFrame([metrics([subj[keys[i]] for i in rng.integers(0, len(keys), len(keys))], step_min)
                          for _ in range(n_boot)])
    out = {}
    for key, v in point.items():
        out[key] = v
        if key != "events":
            out[f"{key}_ci_low"], out[f"{key}_ci_high"] = np.nanquantile(boots[key], [0.025, 0.975])
    return out


FULL_TEST = {  # methods with predictions on every test window (decisions every 15 min)
    "Persistence": "baselines/subject/predictions/persistence_test.parquet",
    "Damped trend": "baselines/subject/predictions/damped_trend_k3_test.parquet",
    "Ridge": "baselines/subject/predictions/ridge_test.parquet",
    "GBM": "baselines/subject/predictions/gbm_test.parquet",
    "k-NN (k=50)": "baselines_knn/subject/predictions/knn_k50_test.parquet",
    "TimesFM 2.5": "foundation/subject/predictions/timesfm25_ctx96_test.parquet",
    "GRU": "neural/subject/predictions/gru_test.parquet",
}
HOURLY = ["Persistence", "Damped trend", "Ridge", "GBM", "k-NN (k=50)", "TimesFM 2.5", "Qwen3.8-27B", "GPT-6-astra",
          "gpt-oss-120b", "Qwen3.5-0.8B", "Qwen3.5-0.8B FT 5k", "Qwen3.5-0.8B FT 20k", "Qwen3.5-2B FT 5k",
          # every zero-shot LLM and foundation model, so that the main table is complete
          "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Gemma 4 E2B", "Gemma 4 E4B", "Granite 4.2 3B", "Olmo-3 7B",
          "gpt-oss-20b", "Chronos-Bolt", "Chronos-2", "TimesFM 2.5 (2 h)"]


def main(n_boot: int = 2000) -> None:
    from llmdia.compare import METHODS, RESULTS, load_pred
    from llmdia.experiment import PROCESSED, load_windows, protocol_sets

    sets = protocol_sets(load_windows(), "subject")
    cgm = pd.read_parquet(PROCESSED / "cgm.parquet")
    events = onsets(cgm, sets["test"]["recording_id"].unique())
    rows = []
    hourly = dict(METHODS) | {"GRU": "neural/subject/predictions/gru_test_llm.parquet",
                              "TimesFM 2.5 (2 h)": "foundation/subject/predictions/timesfm25_ctx8_test_llm.parquet"}
    for m in HOURLY + ["GRU"]:
        if m == "GRU" and not (RESULTS / hourly[m]).exists():
            continue
        w = sets["test_llm"]
        rows.append({"decisions": "hourly (LLM test set)", "method": m,
                     **evaluate(w, load_pred(hourly[m], w.index), events, 60, n_boot)})
    for m, path in FULL_TEST.items():
        if not (RESULTS / path).exists():
            continue
        w = sets["test"]
        rows.append({"decisions": "every 15 min (full test)", "method": m,
                     **evaluate(w, load_pred(path, w.index), events, 15, n_boot)})
    table = pd.DataFrame(rows)
    out = RESULTS / "event_level"
    out.mkdir(exist_ok=True)
    table.round(4).to_csv(out / "subject.csv", index=False)
    cols = ["decisions", "method", "events", "event_sensitivity", "false_alarms_per_day", "median_lead_min",
            "sens_at_1fa_day", "sens_at_1fa_day_ci_low", "sens_at_1fa_day_ci_high", "false_alarms_after_event_per_day"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
