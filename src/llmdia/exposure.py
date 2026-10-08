"""Does having seen a patient help? Same test windows, training sets that differ only in that exposure.

The temporal protocol changes the training and the test windows at once, so the comparison of the two
protocols cannot separate easier test windows from the benefit of training on the evaluated patients.
Here the test windows are fixed: the temporal test windows (last 20% of each recording) of the 23
subjects held out by the subject protocol. Ridge and GBM are trained on the temporal training windows of

- ``others``: the 66 training subjects of the subject protocol only;
- ``others + own history``: the same plus the earlier readings of the 23 evaluated subjects;
- ``others + 23 other subjects``: the same plus the earlier readings of the 23 validation subjects,
  which adds as many subjects as the previous set without exposing the evaluated ones.

``own history`` minus ``23 other subjects`` is the effect of exposure at a matched amount of data.
Same subject bootstrap and Holm correction as ``llmdia.compare``; results in results/exposure/.

    uv run python -m llmdia.exposure
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.baselines import TabularRegressor
from llmdia.compare import RESULTS, paired_table, stats
from llmdia.experiment import load_windows
from llmdia.windows import systematic_subsample

TRAINING = ("others", "others + own history", "others + 23 other subjects")


def training_sets(windows: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    subjects = {s: set(windows.loc[windows["split"] == s, "subject_id"]) for s in ("train", "val", "test")}
    early = windows[windows["split_temporal"] == "train"]
    of = {s: early[early["subject_id"].isin(subjects[s])] for s in subjects}
    sets = {"others": of["train"],
            "others + own history": pd.concat([of["train"], of["test"]]),
            "others + 23 other subjects": pd.concat([of["train"], of["val"]])}
    test = windows[(windows["split_temporal"] == "test") & windows["subject_id"].isin(subjects["test"])]
    return sets, test


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    windows = load_windows()
    sets, test_full = training_sets(windows)
    out = RESULTS / "exposure"
    out.mkdir(exist_ok=True)
    rows, tables = [], []
    for kind in ("ridge", "gbm"):
        models = {name: TabularRegressor(kind).fit(train) for name, train in sets.items()}
        for sample, test in (("full", test_full), ("hourly", systematic_subsample(test_full, every=4))):
            preds = {name: m.predict(test) for name, m in models.items()}
            y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
            at_risk = ~test["currently_hypo"].to_numpy(bool)
            subjects = test["subject_id"].to_numpy()
            groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
            st = dict(zip(preds, Parallel(n_jobs=-1)(
                delayed(stats)(p, y60, onset, at_risk, groups, n_boot, seed) for p in preds.values())))
            pairs = [("others + own history", "others + 23 other subjects"), ("others + own history", "others"),
                     ("others + 23 other subjects", "others")]
            tables.append(paired_table(st, pairs, n_boot).assign(model=kind, test=sample))
            for name, train in sets.items():
                rows.append({"model": kind, "test": sample, "training": name, "train_windows": len(train),
                             "train_subjects": train["subject_id"].nunique(), "test_windows": len(test),
                             "test_subjects": len(groups), "rmse_60": st[name][0, 0]})
    summary, table = pd.DataFrame(rows), pd.concat(tables, ignore_index=True)
    summary.round(3).to_csv(out / "summary.csv", index=False)
    table.round(4).to_csv(out / "paired.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(summary.round(2).to_string(index=False))
        print(f"\n=== Paired differences ({n_boot} subject-bootstrap draws), Holm within endpoint ===")
        print(table[table["endpoint"] == "rmse_60"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
