"""Mean-bias correction of the fine-tuned LLMs, estimated on validation subjects.

The fine-tuned models under-forecast on average (about -8 mg/dL at 60 min on the test set).
For each model, the mean error per horizon is estimated on ``val_llm`` (validation subjects,
never used for testing) and subtracted from its test forecasts. Ridge trained on the same
windows gets the same treatment, so the comparison stays like for like. The paired
comparisons (same subject-bootstrap draws as ``llmdia.compare``) form their own family,
Holm-adjusted within each endpoint.

Needs the fine-tuned models' validation runs (``llmdia.llm.run --split val_llm``).

    uv run python -m llmdia.bias_correction
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.baselines import TabularRegressor
from llmdia.compare import LLM, METHODS, RESULTS, load_pred, paired_table, stats
from llmdia.experiment import PROCESSED, load_windows, protocol_sets
from llmdia.metrics import subject_bootstrap

FINE_TUNED = {"Qwen3.5-0.8B FT 5k": "train_5000", "Qwen3.5-0.8B FT 20k": "train_20000",
              "Qwen3.5-2B FT 5k": "train_5000"}


def val_pred(run: str, index: pd.Index) -> np.ndarray:
    name = f"{run}_val_llm"
    return pd.read_parquet(LLM / name / "predictions" / f"{name}_val_llm.parquet") \
        .loc[index].filter(like="pred_").to_numpy(float)


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    windows = load_windows()
    sets = protocol_sets(windows, "subject")
    val, test = sets["val_llm"], sets["test_llm"]
    y_val = val[[f"y_{h}" for h in range(1, 5)]].to_numpy(float)
    ids = json.loads((PROCESSED.parent / "finetune" / "window_ids.json").read_text())

    preds, bias = {"Persistence": load_pred(METHODS["Persistence"], test.index)}, {}
    for m, subset in FINE_TUNED.items():
        bias[m] = (val_pred(METHODS[m], val.index) - y_val).mean(axis=0)
        preds[m] = load_pred(METHODS[m], test.index)
        preds[f"{m} +bias corr."] = preds[m] - bias[m]
    for subset in sorted(set(FINE_TUNED.values())):
        m = f"Ridge ({int(subset.split('_')[1]) // 1000}k)"
        ridge = TabularRegressor("ridge").fit(windows.loc[ids[subset]])
        preds[m] = ridge.predict(test)
        assert np.allclose(preds[m], load_pred(METHODS[m], test.index), atol=0.05), f"{m} differs from saved run"
        bias[m] = (ridge.predict(val) - y_val).mean(axis=0)
        preds[f"{m} +bias corr."] = preds[m] - bias[m]

    out_dir = RESULTS / "bias_correction"
    out_dir.mkdir(exist_ok=True)
    pd.DataFrame(bias, index=[f"bias_{15 * h}" for h in range(1, 5)]).T.round(2) \
        .rename_axis("method").to_csv(out_dir / "val_bias.csv")
    print("=== Mean bias on validation subjects (forecast - actual), subtracted from test forecasts ===")
    print(pd.DataFrame(bias, index=[f"{15 * h} min" for h in range(1, 5)]).T.round(2))

    # All metrics with subject-bootstrap CIs, as for every other method.
    rows = []
    for m, p in preds.items():
        r = subject_bootstrap(test, p, n_boot=1000)
        rows.append({"method": m, "bias_60": float((p[:, -1] - test["y_4"]).mean())}
                    | {f"{k}": r.loc[k, "value"] for k in ("rmse_15", "rmse_60", "clarke_A_60", "onset_sensitivity",
                                                           "onset_ppv", "onset_auprc", "onset_ppv_at_sens80")}
                    | {"rmse_60_ci": f"[{r.loc['rmse_60', 'ci_low']:.2f}, {r.loc['rmse_60', 'ci_high']:.2f}]"})
    summary = pd.DataFrame(rows)
    summary.round(3).to_csv(out_dir / "summary.csv", index=False)

    y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    names = list(preds)
    s = dict(zip(names, Parallel(n_jobs=-1)(
        delayed(stats)(preds[m], y60, onset, at_risk, groups, n_boot, seed) for m in names)))
    pairs = [(f"{m} +bias corr.", m) for m in FINE_TUNED] \
        + [(f"{m} +bias corr.", "Persistence") for m in FINE_TUNED] \
        + [(f"{m} +bias corr.", f"Ridge ({int(sub.split('_')[1]) // 1000}k) +bias corr.")
           for m, sub in FINE_TUNED.items()]
    table = paired_table(s, pairs, n_boot)
    table.round(4).to_csv(out_dir / "paired.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n=== Test set (test_llm) ===")
        print(summary.round(3).to_string(index=False))
        print(f"\n=== Paired comparisons ({n_boot} subject-bootstrap draws), Holm within endpoint ===")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
