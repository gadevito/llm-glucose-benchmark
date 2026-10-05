import json

import numpy as np
import pandas as pd

from llmdia.llm.client import prompt_hash
from llmdia.llm.prompts import build_prompt, parse_forecast


def test_prompt_lists_readings_with_clock_times():
    msgs = build_prompt(np.array([100.0, 95, 90]), pd.Timestamp("2021-01-01 00:15"))
    user = msgs[1]["content"]
    assert "23:45  100\n00:00  95\n00:15  90" in user
    assert "Patient" not in user


def test_clinical_variant_describes_patient():
    rec = pd.Series({"gender": 1, "age": 60, "diabetes_type": "T2DM", "diabetes_duration_years": 5.0,
                     "bmi": 25.0, "hba1c_mmol_mol": 53.0, "hypoglycemic_agents": "metformin"})
    user = build_prompt(np.array([100.0] * 8), pd.Timestamp("2021-01-01"), "clinical", rec)[1]["content"]
    assert "Female, 60 years; Type 2 diabetes for 5 years" in user
    assert "HbA1c 7.0%" in user and "metformin" in user


def test_parse_takes_last_valid_json_and_ignores_thinking():
    text = '<think>{"15": 1, "30": 1, "45": 1, "60": 1}</think>\nfirst {"15": 90}\n{"15": 85, "30": 80, "45": 76, "60": 70.5}'
    np.testing.assert_array_equal(parse_forecast(text), [85, 80, 76, 70.5])


def test_parse_rejects_missing_or_implausible_values():
    assert parse_forecast("no json here") is None
    assert parse_forecast('{"15": 80, "30": 75, "45": 70}') is None
    assert parse_forecast('{"15": 80, "30": 75, "45": 70, "60": 9000}') is None


def test_prompt_hash_changes_with_content():
    a = build_prompt(np.array([100.0, 95]), pd.Timestamp("2021-01-01"))
    b = build_prompt(np.array([100.0, 96]), pd.Timestamp("2021-01-01"))
    assert prompt_hash(a) != prompt_hash(b) and prompt_hash(a) == prompt_hash(list(a))


def test_few_shot_examples_come_before_the_unchanged_query():
    query = build_prompt(np.array([100.0, 95]), pd.Timestamp("2021-01-01 08:00"), answer="direct")
    ex = [(np.array([120.0, 110]), pd.Timestamp("2021-01-02 12:00"), np.array([101.4, 95, 90, 84.6]))]
    msgs = build_prompt(np.array([100.0, 95]), pd.Timestamp("2021-01-01 08:00"), answer="direct", examples=ex)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "another patient" in msgs[1]["content"] and "11:45  120\n12:00  110" in msgs[1]["content"]
    assert json.loads(msgs[2]["content"]) == {"15": 101, "30": 95, "45": 90, "60": 85}
    assert msgs[-1] == query[-1] and prompt_hash(msgs) != prompt_hash(query)


def test_events_variant_lists_events_or_says_none():
    t = pd.Timestamp("2021-01-01 08:00")
    with_ev = build_prompt(np.array([100.0, 95]), t, "events", events=["07:30  meal: Rice 100 g"])[1]["content"]
    assert "logged in the last 4 hours (time, event):\n07:30  meal: Rice 100 g" in with_ev
    none = build_prompt(np.array([100.0, 95]), t, "events", events=[])[1]["content"]
    assert "No meals, insulin or glucose-lowering drugs logged" in none
