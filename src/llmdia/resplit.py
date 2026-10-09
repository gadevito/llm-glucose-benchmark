"""Alternative subject splits: how much do the trained baselines depend on which subjects train and test?

The main protocol uses one stratified subject split (seed 42). Here the same stratified procedure is
repeated with five other seeds; persistence, the damped trend, Ridge, GBM and the GRU are retrained on
each split and scored on its hourly test sample, as in the main analysis. Zero-shot Qwen3.8-27B does not
depend on the training subjects: its forecasts on the hourly samples of all subjects (test, validation and
training subjects of the main split) are scored on the test subjects of each split.
Seed 42 is included to check that the main results are reproduced.

Reported per split: pooled RMSE at 60 min (all test windows together, as in the main tables) and the mean
of per-subject RMSE (each subject weighted equally), and paired subject-bootstrap differences between the
methods. Results in results/resplit/.

    uv run --extra tsfm python -m llmdia.resplit
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.baselines import DampedTrend, Persistence, TabularRegressor
from llmdia.compare import RESULTS, paired_table, stats
from llmdia.experiment import PROCESSED, load_windows
from llmdia.neural import Ensemble, GRUForecaster
from llmdia.split import split_subjects, subject_strata
from llmdia.windows import systematic_subsample

SEEDS = (42, 1, 2, 3, 4, 5)
PAIRS = [("Ridge", "Persistence"), ("GBM", "Ridge"), ("GRU", "Ridge"), ("GRU", "GBM"),
         ("Qwen3.8-27B", "Persistence"), ("Qwen3.8-27B", "Ridge")]
LLM_RUN = "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink"


def zero_shot_27b() -> pd.DataFrame:
    """Qwen3.8-27B forecasts on the hourly samples of every subject."""
    parts = [RESULTS / "llm" / "subject" / f"{LLM_RUN}{s}" / "predictions" / f"{LLM_RUN}{s}{t}.parquet"
             for s, t in (("", "_test_llm"), ("_val_llm", "_val_llm"), ("_train_llm", "_train_llm"))]
    return pd.concat([pd.read_parquet(p).filter(like="pred_") for p in parts])


def per_subject_rmse(w: pd.DataFrame, pred: np.ndarray) -> float:
    err = pd.Series(pred[:, -1] - w["y_4"].to_numpy(float))
    return float(err.groupby(w["subject_id"].to_numpy()).apply(lambda e: np.sqrt(np.mean(e**2))).mean())


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    windows = load_windows()
    strata = subject_strata(pd.read_parquet(PROCESSED / "cgm.parquet"), pd.read_parquet(PROCESSED / "clinical.parquet"))
    llm = zero_shot_27b()
    out = RESULTS / "resplit"
    out.mkdir(exist_ok=True)
    rows, tables = [], []
    for s in SEEDS:
        split = windows["subject_id"].map(split_subjects(strata, seed=s))
        if s == 42 and not (split == windows["split"]).all():
            raise ValueError("seed 42 does not reproduce the main split")
        train, val, test = (windows[split == k] for k in ("train", "val", "test"))
        test = systematic_subsample(test, every=4)
        models = {"Persistence": Persistence().fit(train), "Damped trend": DampedTrend().fit(train),
                  "Ridge": TabularRegressor("ridge").fit(train), "GBM": TabularRegressor("gbm").fit(train),
                  "GRU": Ensemble([GRUForecaster(seed=k).fit(train, val) for k in (0, 1, 2)], "gru")}
        preds = {m: model.predict(test) for m, model in models.items()}
        preds["Qwen3.8-27B"] = llm.loc[test.index].to_numpy(float)
        y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
        at_risk = ~test["currently_hypo"].to_numpy(bool)
        subjects = test["subject_id"].to_numpy()
        groups = [np.flatnonzero(subjects == k) for k in np.unique(subjects)]
        st = dict(zip(preds, Parallel(n_jobs=-1)(
            delayed(stats)(p, y60, onset, at_risk, groups, n_boot, seed) for p in preds.values())))
        t = paired_table(st, PAIRS, n_boot)
        tables.append(t[t["endpoint"] == "rmse_60"].assign(split_seed=s))
        for m, p in preds.items():
            rows.append({"split_seed": s, "method": m, "test_subjects": len(groups), "test_windows": len(test),
                         "t1dm_test_subjects": int((strata.loc[np.unique(subjects), "diabetes_type"] == "T1DM").sum()),
                         "rmse_60_pooled": st[m][0, 0], "rmse_60_subject_mean": per_subject_rmse(test, p)})
        print(f"split seed {s} done", flush=True)
    summary, table = pd.DataFrame(rows), pd.concat(tables, ignore_index=True)
    summary.round(3).to_csv(out / "summary.csv", index=False)
    table.round(4).to_csv(out / "paired.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.pivot(index="method", columns="split_seed", values="rmse_60_pooled").round(1))
        print(summary.pivot(index="method", columns="split_seed", values="rmse_60_subject_mean").round(1))
        print(table[["split_seed", "method", "reference", "diff", "ci_low", "ci_high", "p_holm"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
