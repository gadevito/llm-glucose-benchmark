"""Does logged context (meals, insulin, oral drugs) help, and does the LLM use it better than Ridge/GBM?

Qwen3.8-27B with the events as text against itself without them, and Ridge/GBM with the same events
as numbers against themselves without; on all test windows and on the windows with a meal logged in
the 2 h before the last reading, where the text should matter most. Paired subject bootstrap, Holm
within each endpoint (RMSE only on the meal subset: too few onsets for AUPRC).

    uv run python -m llmdia.events_analysis
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.compare import METHODS, RESULTS, holm, load_pred, paired_table, stats
from llmdia.events import event_features, event_table
from llmdia.experiment import PROCESSED, load_windows, protocol_sets
from llmdia.robustness import paired_rmse

EVENT_METHODS = {
    "Qwen3.8-27B +events": "qwen-qwen3.8-27b_events_ctx8_direct_nothink",
    "Ridge +events": "baselines_events/subject/predictions/ridge_events_test_llm.parquet",
    "GBM +events": "baselines_events/subject/predictions/gbm_events_test_llm.parquet",
}
PAIRS = [("Qwen3.8-27B +events", "Qwen3.8-27B"), ("Ridge +events", "Ridge"), ("GBM +events", "GBM"),
         ("Qwen3.8-27B +events", "Persistence"), ("Qwen3.8-27B +events", "Ridge +events"),
         ("Qwen3.8-27B +events", "GBM +events")]


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    test = protocol_sets(load_windows(), "subject")["test_llm"]
    preds = {m: load_pred(METHODS[m], test.index) for m in ("Persistence", "Ridge", "GBM", "Qwen3.8-27B")}
    preds |= {m: load_pred(p, test.index) for m, p in EVENT_METHODS.items()}

    y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    names = list(preds)
    st = dict(zip(names, Parallel(n_jobs=-1)(
        delayed(stats)(preds[m], y60, onset, at_risk, groups, n_boot, seed) for m in names)))
    table = paired_table(st, PAIRS, n_boot)

    feats = event_features(event_table(pd.read_parquet(PROCESSED / "cgm.parquet")), test)
    meal = (feats["meal_minutes_ago"] <= 105).to_numpy()  # a meal logged within the 8 readings shown
    rows = [{"windows": "meal in last 2 h", "n": int(meal.sum()), "method": a, "reference": b,
             **paired_rmse(test[meal], preds[a][meal], preds[b][meal], n_boot, seed)} for a, b in PAIRS]
    meal_table = pd.DataFrame(rows)
    meal_table["p_holm"] = holm(meal_table["p"].to_numpy())

    out_dir = RESULTS / "events"
    out_dir.mkdir(exist_ok=True)
    table.round(4).to_csv(out_dir / "paired.csv", index=False)
    meal_table.round(4).to_csv(out_dir / "paired_meal_windows.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"=== All test_llm windows ({n_boot} subject-bootstrap draws), Holm within endpoint ===")
        print(table.round(3).to_string(index=False))
        print(f"\n=== Windows with a meal logged in the last 2 h: {meal.sum()} of {len(meal)}, RMSE at 60 min ===")
        print(meal_table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
