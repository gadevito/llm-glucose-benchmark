"""Few-shot analysis: zero-shot -> 5 retrieved examples -> fine-tuning, against the k-NN control.

The few-shot prompts show the 5 training windows nearest to each test window (``KNNAnalog``) with
their true next values. The k-NN forecast from the same 5 windows is the control without an LLM: a
few-shot LLM that only matches it adds nothing to the examples. A third condition shows the same
patient's own earlier windows (outcome already observed), with the matching own-history k-NN. Also reported: how often the LLM
copies one example's answer verbatim. Paired comparisons on the same subject-bootstrap draws as
``llmdia.compare``, Holm within each endpoint.

    uv run python -m llmdia.fewshot
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.baselines import own_history_knn
from llmdia.compare import LLM, METHODS, RESULTS, load_pred, paired_table, stats
from llmdia.experiment import load_windows, protocol_sets
from llmdia.llm.run import few_shot_examples

RUNS = {  # label -> run name
    "Qwen3.5-0.8B 5-shot": "qwen-qwen3.5-0.8b_cgm_ctx8_direct_nothink_shots5",
    "Qwen3.8-27B 5-shot": "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink_shots5",
    "Qwen3.8-27B 5 random shots": "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink_shots5-random",
    "Qwen3.8-27B 5 own shots": "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink_shots5-own",
}
REFERENCES = ("Persistence", "Ridge", "k-NN (k=5)", "k-NN (k=50)", "Qwen3.5-0.8B", "Qwen3.8-27B",
              "Qwen3.5-0.8B FT 5k", "Qwen3.5-0.8B FT 20k")


def copy_rate(pred: np.ndarray, examples: list[list]) -> tuple[float, np.ndarray]:
    """Share of windows whose forecast equals one example's answer, and counts by example position."""
    hits = np.array([[np.allclose(p, np.round(e[2]), atol=0.5) for e in ex] for p, ex in zip(pred, examples)])
    return float(hits.any(axis=1).mean()), hits.sum(axis=0)


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    windows = load_windows()
    test = protocol_sets(windows, "subject")["test_llm"]
    runs = {k: v for k, v in RUNS.items() if (LLM / v).exists()}
    preds = {m: load_pred(METHODS[m], test.index) for m in REFERENCES}
    preds |= {label: load_pred(run, test.index) for label, run in runs.items()}
    # Control for the own-history examples: the same patient's 5 earlier analogs, without an LLM.
    preds["own-history k-NN (k=5)"] = own_history_knn(windows, test, 5)

    examples = few_shot_examples(windows, test, argparse.Namespace(
        context=8, variant="cgm", protocol="subject", shots=5, shot_source="retrieved"))
    copies = {}
    for label in runs:
        if "random" not in label:
            rate, by_pos = copy_rate(preds[label], examples)
            copies[label] = {"copy_rate": rate, **{f"copied_example_{i + 1}": int(c) for i, c in enumerate(by_pos)}}

    y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    names = list(preds)
    st = dict(zip(names, Parallel(n_jobs=-1)(
        delayed(stats)(preds[m], y60, onset, at_risk, groups, n_boot, seed) for m in names)))
    pairs = []
    if "Qwen3.5-0.8B 5-shot" in runs:
        pairs += [("Qwen3.5-0.8B 5-shot", r) for r in ("Qwen3.5-0.8B", "Persistence", "k-NN (k=5)",
                                                       "Qwen3.5-0.8B FT 5k", "Qwen3.5-0.8B FT 20k")]
    if "Qwen3.8-27B 5-shot" in runs:
        pairs += [("Qwen3.8-27B 5-shot", r) for r in ("Qwen3.8-27B", "Persistence", "k-NN (k=5)", "k-NN (k=50)",
                                                      "Ridge", "Qwen3.5-0.8B FT 20k")]
    if "Qwen3.8-27B 5 random shots" in runs:
        pairs += [("Qwen3.8-27B 5 random shots", "Qwen3.8-27B"), ("Qwen3.8-27B 5-shot", "Qwen3.8-27B 5 random shots")]
    if "Qwen3.8-27B 5 own shots" in runs:
        pairs += [("Qwen3.8-27B 5 own shots", r) for r in ("Qwen3.8-27B", "own-history k-NN (k=5)", "Qwen3.8-27B 5-shot",
                                                           "Persistence", "Ridge")]
    pairs += [("k-NN (k=5)", "Persistence"), ("k-NN (k=50)", "Ridge"), ("own-history k-NN (k=5)", "Persistence")]
    table = paired_table(st, pairs, n_boot)

    out_dir = RESULTS / "fewshot"
    out_dir.mkdir(exist_ok=True)
    table.round(4).to_csv(out_dir / "paired.csv", index=False)
    pd.DataFrame(copies).T.rename_axis("method").to_csv(out_dir / "copies.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("=== Copies of an example's answer (example 5 = nearest, right before the query) ===")
        print(pd.DataFrame(copies).T.round(3).to_string())
        print(f"\n=== Paired comparisons ({n_boot} subject-bootstrap draws), Holm within endpoint ===")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
