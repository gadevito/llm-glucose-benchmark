"""GRU trained from scratch: Shanghai (subject and temporal protocols) and DiaTrend (Shanghai-trained,
plus in-dataset two-fold by subject). Mean of 3 seeds.

    uv run --extra tsfm python -m llmdia.run_neural
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from llmdia.experiment import (
    DATASETS,
    PROJECT_ROOT,
    load_windows,
    protocol_sets,
    score_method,
    write_results,
)
from llmdia.neural import Ensemble, GRUForecaster

SEEDS = (0, 1, 2)
DT_TRAIN_PER_FOLD = 150_000  # DiaTrend in-dataset reference: random training windows per fold


def fit_ensemble(train: pd.DataFrame, val: pd.DataFrame, log: dict, tag: str) -> Ensemble:
    members = []
    for s in SEEDS:
        m = GRUForecaster(seed=s).fit(train, val)
        log[f"{tag}_seed{s}"] = {"epochs": len(m.history_), "best_val_mse": float(min(m.history_)),
                                 "n_params": m.n_params_}
        print(tag, s, log[f"{tag}_seed{s}"], flush=True)
        members.append(m)
    return Ensemble(members, "gru")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    windows = load_windows()
    log: dict = {}

    for protocol in ("subject", "temporal"):
        sets = protocol_sets(windows, protocol)
        train = sets.pop("train")
        model = fit_ensemble(train, sets["val"], log, protocol)
        out = PROJECT_ROOT / "results" / "neural" / protocol
        res, tft = score_method("gru", sets, {s: model.predict(w) for s, w in sets.items()},
                                out / "predictions", args.n_boot)
        write_results(res, {"gru": tft}, out)
        if protocol == "subject":
            shanghai_model = model

    dt = load_windows(DATASETS["diatrend"] / "windows_L8_H4.parquet")
    test = protocol_sets(dt, "external")["test"]
    preds = {"shanghai_gru": shanghai_model.predict(test)}
    in_ds = np.zeros((len(test), 4))
    rng = np.random.default_rng(0)
    for k in (0, 1):
        pool = dt[(dt["fold"] != k) & (dt["split_external"] != "test")]
        pool = pool.iloc[rng.permutation(len(pool))[:DT_TRAIN_PER_FOLD]]
        subjects = np.sort(pool["subject_id"].unique())
        val_subjects = set(rng.permutation(subjects)[: max(2, len(subjects) // 5)])
        is_val = pool["subject_id"].isin(val_subjects)
        model = fit_ensemble(pool[~is_val], pool[is_val], log, f"diatrend_fold{k}")
        mask = (test["fold"] == k).to_numpy()
        in_ds[mask] = model.predict(test[mask])
    preds["diatrend_gru_2fold"] = in_ds

    out = PROJECT_ROOT / "results" / "external" / "diatrend"
    results, tft = [], {}
    for name, pred in preds.items():
        res, tft[name] = score_method(name, {"test": test}, {"test": pred}, out / "predictions", args.n_boot)
        results.append(res)
    write_results(pd.concat(results, ignore_index=True), tft, PROJECT_ROOT / "results" / "neural" / "diatrend")
    (PROJECT_ROOT / "results" / "neural" / "training_log.json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
