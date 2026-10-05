"""Meals, insulin and oral glucose-lowering drugs logged in the CGM files, as context for forecasting.

Only events logged at or before a window's last reading are used (what is known when the forecast is
made); events are attached to CGM rows, so their time is known at the 15-minute resolution of the
readings. The same events are given to the LLM as text (``event_lines``) and to Ridge/GBM as numbers
(``event_features``), so a gain of the LLM cannot come from seeing more information.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

LOOKBACK_MIN = 240  # 4 h of events before the last reading
LONG_ACTING = ("degludec", "detemir", "glargine", "glarigine")  # the rest are prandial/premixed
_DOSE = re.compile(r"([A-Za-z][A-Za-z0-9/ ]*?)\s*,?\s*(\d+(?:\.\d+)?)\s*IU", re.IGNORECASE)
_GRAMS = re.compile(r"(\d+(?:\.\d+)?)\s*g\b")


def _text(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip()
    return s.where(s.notna() & (s != "") & (s.str.lower() != "nan"))


def insulin_doses(text: str) -> list[tuple[str, float, bool]]:
    """(name, units, long-acting) for each dose in an ``insulin_sc`` entry."""
    return [(name.strip(), float(units), any(k in name.lower() for k in LONG_ACTING))
            for name, units in _DOSE.findall(text)]


def meal_grams(text: str) -> float:
    """Total grams listed in a meal entry (0 when the content was not recorded)."""
    return float(sum(float(g) for g in _GRAMS.findall(text)))


def event_table(cgm: pd.DataFrame) -> pd.DataFrame:
    """One row per logged event: recording_id, timestamp, kind, text, grams, units."""
    rows = []
    meal = _text(cgm["dietary_intake"])
    for i in meal.dropna().index:
        txt = str(meal[i])
        known = "not available" not in txt.lower()
        rows.append((cgm.at[i, "recording_id"], cgm.at[i, "timestamp"], "meal",
                     "; ".join(p.strip() for p in txt.splitlines() if p.strip()) if known else "content not recorded",
                     meal_grams(txt), 0.0))
    ins = _text(cgm["insulin_sc"])
    for i in ins.dropna().index:
        for name, units, long_acting in insulin_doses(str(ins[i])):
            rows.append((cgm.at[i, "recording_id"], cgm.at[i, "timestamp"],
                         "basal insulin" if long_acting else "insulin", f"{name}, {units:g} IU", 0.0, units))
    bolus = pd.to_numeric(cgm["csii_bolus"], errors="coerce")
    for i in bolus[bolus > 0].index:
        rows.append((cgm.at[i, "recording_id"], cgm.at[i, "timestamp"], "insulin",
                     f"pump bolus, {bolus[i]:g} IU", 0.0, float(bolus[i])))
    oral = _text(cgm["non_insulin_agents"])
    for i in oral.dropna().index:
        rows.append((cgm.at[i, "recording_id"], cgm.at[i, "timestamp"], "oral drug", str(oral[i]), 0.0, 0.0))
    return pd.DataFrame(rows, columns=["recording_id", "timestamp", "kind", "text", "grams", "units"]) \
        .sort_values(["recording_id", "timestamp"], kind="stable").reset_index(drop=True)


def recent(events: pd.DataFrame, windows: pd.DataFrame, lookback_min: int = LOOKBACK_MIN) -> list[pd.DataFrame]:
    """Per window, the events in (t_last - lookback, t_last]."""
    out: list[pd.DataFrame] = [events.iloc[:0]] * len(windows)
    pos = pd.Series(np.arange(len(windows)), index=windows.index)
    by_rec = dict(tuple(events.groupby("recording_id")))
    for rec, w in windows.groupby("recording_id"):
        e = by_rec.get(rec)
        if e is None:
            continue
        ts = e["timestamp"].to_numpy()
        t_last = w["t_last"].to_numpy()
        lo = np.searchsorted(ts, t_last - np.timedelta64(lookback_min, "m"), side="right")
        hi = np.searchsorted(ts, t_last, side="right")
        for i, a, b in zip(pos[w.index], lo, hi):
            out[i] = e.iloc[a:b]
    return out


def event_lines(recent_events: pd.DataFrame) -> list[str]:
    return [f"{t:%H:%M}  {k}: {txt}" for t, k, txt in
            zip(recent_events["timestamp"], recent_events["kind"], recent_events["text"])]


def event_features(events: pd.DataFrame, windows: pd.DataFrame, lookback_min: int = LOOKBACK_MIN) -> pd.DataFrame:
    """Numeric summary of the same events, for Ridge/GBM."""
    rows = []
    for e, t_last in zip(recent(events, windows, lookback_min), windows["t_last"]):
        age = (t_last - e["timestamp"]).dt.total_seconds().to_numpy() / 60
        meal, ins = (e["kind"] == "meal").to_numpy(), (e["kind"] == "insulin").to_numpy()
        rows.append({
            "meal_any": float(meal.any()),
            "meal_minutes_ago": float(age[meal].min()) if meal.any() else float(lookback_min),
            "meal_grams_last": float(e["grams"].to_numpy()[meal][age[meal].argmin()]) if meal.any() else 0.0,
            "meal_grams_4h": float(e["grams"].to_numpy()[meal].sum()),
            "insulin_units_4h": float(e["units"].to_numpy()[ins].sum()),
            "insulin_minutes_ago": float(age[ins].min()) if ins.any() else float(lookback_min),
            "basal_units_4h": float(e["units"].to_numpy()[(e["kind"] == "basal insulin").to_numpy()].sum()),
            "oral_any_4h": float((e["kind"] == "oral drug").any()),
        })
    return pd.DataFrame(rows, index=windows.index)
