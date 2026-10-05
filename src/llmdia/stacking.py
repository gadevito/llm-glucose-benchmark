"""Does an LLM carry information that a linear model lacks? Stacking test.

On the validation subjects (val_llm) we fit, per horizon, y - base = a + b * (other - base), where base
is Ridge (or GBM) and other is an LLM or another model; the fitted combination is applied to the test
set (test_llm) and compared, paired, with the base alone. If the LLM held information orthogonal to the
base, the combination would improve on it. GRU and GBM as the "other" model show what a gain from a
genuinely different model looks like. Holm within each endpoint.

    uv run python -m llmdia.stacking
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.compare import LLM, RESULTS, paired_table, stats
from llmdia.experiment import load_windows, protocol_sets

BASES = {"Ridge": "baselines/subject/predictions/ridge_{split}.parquet",
         "GBM": "baselines/subject/predictions/gbm_{split}.parquet"}
OTHERS = {
    "GRU": "neural/subject/predictions/gru_{split}.parquet",
    "GBM": "baselines/subject/predictions/gbm_{split}.parquet",
    "Qwen3.5-0.8B FT 20k": "qwen3.5-0.8b-ft20k_cgm_ctx8_direct_nothink",
    "Qwen3.5-0.8B FT 5k": "qwen3.5-0.8b-ft5k_cgm_ctx8_direct_nothink",
    "Qwen3.5-2B FT 5k": "qwen3.5-2b-ft5k_cgm_ctx8_direct_nothink",
    "Qwen3.8-27B": "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink",
}


def load(spec: str, split: str, index: pd.Index) -> np.ndarray | None:
    if spec.endswith(".parquet"):
        path = RESULTS / spec.format(split="val" if split == "val_llm" else split)
    else:
        run = spec if split == "test_llm" else f"{spec}_val_llm"
        path = LLM / run / "predictions" / f"{run}_{split}.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path).loc[index].filter(like="pred_").to_numpy(float)


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    sets = protocol_sets(load_windows(), "subject")
    val, test = sets["val_llm"], sets["test_llm"]
    y_val = val[[f"y_{h}" for h in range(1, 5)]].to_numpy(float)
    preds, pairs, coefs = {}, [], []
    for base, bspec in BASES.items():
        bv, bt = load(bspec, "val_llm", val.index), load(bspec, "test_llm", test.index)
        preds[base] = bt
        for other, ospec in OTHERS.items():
            if other == base:
                continue
            ov, ot = load(ospec, "val_llm", val.index), load(ospec, "test_llm", test.index)
            if ov is None or ot is None:
                print(f"skip {base} + {other}: missing validation or test predictions")
                continue
            stacked = np.empty_like(bt)
            for h in range(4):
                b, a = np.polyfit(ov[:, h] - bv[:, h], y_val[:, h] - bv[:, h], 1)
                stacked[:, h] = bt[:, h] + a + b * (ot[:, h] - bt[:, h])
                coefs.append({"base": base, "other": other, "horizon_min": 15 * (h + 1), "weight": b, "intercept": a})
            name = f"{base} + {other}"
            preds[name] = stacked
            pairs.append((name, base))

    y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    names = list(preds)
    st = dict(zip(names, Parallel(n_jobs=-1)(
        delayed(stats)(preds[m], y60, onset, at_risk, groups, n_boot, seed) for m in names)))
    table = paired_table(st, pairs, n_boot)
    out = RESULTS / "stacking"
    out.mkdir(exist_ok=True)
    table.round(4).to_csv(out / "paired.csv", index=False)
    coefs = pd.DataFrame(coefs)
    coefs.round(4).to_csv(out / "weights.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("=== Weight of the other model at 60 min (0 = adds nothing, 1 = replaces the base) ===")
        print(coefs[coefs.horizon_min == 60].round(3).to_string(index=False))
        print(f"\n=== Stacked vs base ({n_boot} subject-bootstrap draws), Holm within endpoint ===")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
