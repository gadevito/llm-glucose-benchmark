"""Prompt construction and response parsing for LLM glucose forecasting.

The model sees the same CGM history as every other method (with clock times) and,
in the ``clinical`` variant, a short patient description. It must answer with the
four forecasts as JSON; hypoglycaemia alarms are derived from the forecasts with
the same rule used for all methods.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

HORIZONS_MIN = (15, 30, 45, 60)
VARIANTS = ("cgm", "clinical", "events")
ANSWERS = ("reason", "direct")

SYSTEM = (
    "You are an expert in diabetes care and continuous glucose monitoring (CGM). "
    "You forecast a patient's glucose from their recent CGM readings."
)

INSTRUCTIONS = (
    "Forecast the CGM glucose value (mg/dL) 15, 30, 45 and 60 minutes after the last reading.\n"
    "You may reason briefly, but the last line of your answer must be exactly one JSON object "
    'with numeric values and no units, for example: {"15": 120, "30": 118, "45": 115, "60": 112}'
)

# Same task without any written reasoning: faster, and avoids the arithmetic slips of small models.
INSTRUCTIONS_DIRECT = (
    "Forecast the CGM glucose value (mg/dL) 15, 30, 45 and 60 minutes after the last reading.\n"
    "Reply with only one JSON object with numeric values and no units, and nothing else, for example: "
    '{"15": 120, "30": 118, "45": 115, "60": 112}'
)


def hba1c_percent(mmol_mol: float) -> float:
    """IFCC (mmol/mol) to NGSP (%) units."""
    return mmol_mol / 10.929 + 2.15


def describe_patient(rec: pd.Series) -> str:
    parts = [
        f"{'Female' if rec['gender'] == 1 else 'Male'}, {rec['age']:.0f} years",
        (f"{'Type 1' if rec['diabetes_type'] == 'T1DM' else 'Type 2'} diabetes "
         f"for {rec['diabetes_duration_years']:g} years"),
    ]
    if pd.notna(rec.get("bmi")):
        parts.append(f"BMI {rec['bmi']:.1f} kg/m2")
    if pd.notna(rec.get("hba1c_mmol_mol")):
        parts.append(f"HbA1c {hba1c_percent(rec['hba1c_mmol_mol']):.1f}%")
    agents = rec.get("hypoglycemic_agents")
    if pd.notna(agents) and str(agents).strip().lower() not in ("", "none"):
        parts.append(f"glucose-lowering therapy: {agents}")
    return "; ".join(parts) + "."


def _readings(history: np.ndarray, t_last: pd.Timestamp, step_min: int) -> list[str]:
    n = len(history)
    times = [t_last - pd.Timedelta(minutes=step_min * (n - 1 - i)) for i in range(n)]
    return [f"CGM readings every {step_min} minutes (time, mg/dL), most recent last:"] \
        + [f"{t:%H:%M}  {v:.0f}" for t, v in zip(times, history)]


def forecast_json(values: np.ndarray) -> str:
    return json.dumps({str(h): round(float(v)) for h, v in zip(HORIZONS_MIN, values)})


def build_prompt(history: np.ndarray, t_last: pd.Timestamp, variant: str = "cgm",
                 clinical: pd.Series | None = None, step_min: int = 15,
                 answer: str = "reason",
                 examples: list[tuple[np.ndarray, pd.Timestamp, np.ndarray]] = (),
                 events: list[str] | None = None,
                 example_label: str = "Example from another patient.") -> list[dict[str, str]]:
    """Chat messages for one window. ``history`` ends at ``t_last`` (most recent reading).

    ``examples`` (few-shot): (history, t_last, actual next values) of windows from other patients, shown
    as earlier turns with the true forecast as the answer; the last turn is the zero-shot prompt unchanged.
    ``events`` (``events`` variant): meals, insulin and drugs logged in the last 4 h, one line each.
    """
    if variant not in VARIANTS or answer not in ANSWERS:
        raise ValueError((variant, answer))
    if examples and variant != "cgm":
        raise ValueError("few-shot examples are only defined for the cgm variant")
    user = []
    if variant == "clinical":
        if clinical is None:
            raise ValueError("clinical variant needs the patient's clinical record")
        user.append(f"Patient: {describe_patient(clinical)}\n")
    user.extend(_readings(history, t_last, step_min))
    if variant == "events":
        if events is None:
            raise ValueError("events variant needs the logged events")
        user.append("")
        user.extend(["Meals, insulin and glucose-lowering drugs logged in the last 4 hours (time, event):"] + events
                    if events else ["No meals, insulin or glucose-lowering drugs logged in the last 4 hours."])
    user.append("")
    user.append(INSTRUCTIONS if answer == "reason" else INSTRUCTIONS_DIRECT)
    messages = [{"role": "system", "content": SYSTEM}]
    for h, t, future in examples:
        messages.append({"role": "user", "content": "\n".join([example_label]
                                                              + _readings(h, t, step_min))})
        messages.append({"role": "assistant", "content": forecast_json(future)})
    messages.append({"role": "user", "content": "\n".join(user)})
    return messages


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_JSON = re.compile(r"\{[^{}]*\}")


def parse_forecast(text: str) -> np.ndarray | None:
    """The last JSON object with the four horizons, or None if absent/invalid."""
    text = _THINK.sub("", text or "")
    for candidate in reversed(_JSON.findall(text)):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        try:
            values = np.array([float(obj[str(h)]) for h in HORIZONS_MIN])
        except (KeyError, TypeError, ValueError):
            continue
        if np.all(np.isfinite(values)) and np.all((values >= 10) & (values <= 600)):
            return values
    return None
