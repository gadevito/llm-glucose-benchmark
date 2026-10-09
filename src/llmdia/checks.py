"""Sensitivity checks requested in review (subject protocol). Results in results/checks/.

1. LLM test set vs full test set: same RMSE for the methods that have both.
2. Phase of the hourly subsample: RMSE over the 4 possible phases, and with a random phase per recording.
3. Unparseable answers per LLM run (they fall back to persistence).
4. Clarke zone A at 30 and 60 min.
5. Shape of the fine-tuned models' bias: by horizon and by glucose level (is a constant shift adequate?).
6. Percentile vs BCa intervals for the main paired differences (23 subject clusters).
7. 24 h history: the 24 h inputs never cross a gap, so some windows get less than 24 h. The 24 h
   comparisons are repeated on the windows whose contiguous history covers the full 24 h.

8. GBM early stopping: the main GBM stops on a random 10% of the training windows, which overlap with
   their neighbours; here it stops on the validation subjects instead, and both are scored on the test.

    uv run python -m llmdia.checks
    uv run python -m llmdia.checks history   # check 7 only
9. Diabetes type: RMSE at 60 min of the main methods separately for the T1DM and T2DM test subjects
   (descriptive; the T1DM test group has two subjects).

    uv run python -m llmdia.checks gbm       # check 8 only
    uv run python -m llmdia.checks type      # check 9 only
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from llmdia.compare import LLM, METHODS, RESULTS, load_pred, paired_table, stats
from llmdia.experiment import PROCESSED, load_windows, protocol_sets
from llmdia.foundation import history
from llmdia.metrics import clarke_zones

FULL = {"Persistence": "baselines/subject/predictions/persistence_test.parquet",
        "Ridge": "baselines/subject/predictions/ridge_test.parquet",
        "GBM": "baselines/subject/predictions/gbm_test.parquet",
        "TimesFM 2.5": "foundation/subject/predictions/timesfm25_ctx96_test.parquet"}
MAIN_PAIRS = [("Qwen3.8-27B", "Persistence"), ("GPT-6-astra", "Persistence"), ("Qwen3.8-27B", "Ridge"),
              ("Qwen3.5-0.8B FT 20k", "Ridge (20k)"), ("Qwen3.5-0.8B FT 5k", "Ridge (5k)"),
              ("Qwen3.5-0.8B FT 20k", "Persistence")]


def rmse60(w: pd.DataFrame, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((p[:, -1] - w["y_4"].to_numpy()) ** 2)))


def bca_diff(w: pd.DataFrame, a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Percentile and BCa 95% intervals of RMSE60(a) - RMSE60(b), resampling subjects."""
    from scipy.stats import norm

    y = w["y_4"].to_numpy()
    codes, keys = pd.factorize(w["subject_id"])
    n = np.bincount(codes)
    sa, sb = (np.bincount(codes, (p[:, -1] - y) ** 2) for p in (a, b))

    def stat(wt):
        return np.sqrt(wt @ sa / (wt @ n)) - np.sqrt(wt @ sb / (wt @ n))

    rng = np.random.default_rng(seed)
    wt = np.stack([np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys)) for _ in range(n_boot)])
    boot, theta = stat(wt), float(stat(np.ones(len(keys))))
    jack = np.array([stat(np.where(np.arange(len(keys)) == i, 0, 1)) for i in range(len(keys))])
    z0 = norm.ppf(np.mean(boot < theta))
    acc = np.sum((jack.mean() - jack) ** 3) / (6 * np.sum((jack.mean() - jack) ** 2) ** 1.5)
    q = [norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))) for z in norm.ppf([0.025, 0.975])]
    return {"diff": theta, "pct_low": np.quantile(boot, 0.025), "pct_high": np.quantile(boot, 0.975),
            "bca_low": np.quantile(boot, q[0]), "bca_high": np.quantile(boot, q[1])}


def main() -> None:
    sets = protocol_sets(load_windows(), "subject")
    test, sub = sets["test"], sets["test_llm"]
    out = RESULTS / "checks"
    out.mkdir(exist_ok=True)

    # 1-2. Subset vs full test, and phases of the systematic sample.
    ordered = test.sort_values(["recording_id", "t_last"])
    pos = ordered.groupby("recording_id").cumcount()
    rng = np.random.default_rng(0)
    rand_phase = ordered["recording_id"].map({r: rng.integers(4) for r in ordered["recording_id"].unique()})
    rows = []
    for m, path in FULL.items():
        p = load_pred(path, test.index)
        row = {"method": m, "full_test": rmse60(test, p), "llm_test_set": rmse60(sub, load_pred(METHODS[m], sub.index))}
        for phase in range(4):
            idx = ordered.index[(pos % 4 == phase).to_numpy()]
            row[f"phase_{phase}"] = rmse60(test.loc[idx], p[test.index.get_indexer(idx)])
        idx = ordered.index[(pos % 4 == rand_phase).to_numpy()]
        row["random_phase"] = rmse60(test.loc[idx], p[test.index.get_indexer(idx)])
        rows.append(row)
    subset = pd.DataFrame(rows).round(2)
    subset.to_csv(out / "subset_and_phase.csv", index=False)

    # 3. Unparseable answers.
    fails = []
    for d in sorted(LLM.glob("*")):
        info = d / "run_info.json"
        if info.exists() and "_pilot" not in d.name:
            r = json.loads(info.read_text())
            fails.append({"run": d.name, "windows": r.get("n_windows"), "unparseable": r.get("parse_failures"),
                          "rate": r.get("parse_failure_rate"), "truncated": r.get("truncated")})
    fails = pd.DataFrame(fails)
    fails.to_csv(out / "unparseable.csv", index=False)

    # 4. Clarke A at 30 and 60 min, 5. bias shape.
    clarke, bias = [], []
    for m in ("Persistence", "Ridge", "GBM", "TimesFM 2.5", "Qwen3.8-27B", "GPT-6-astra", "Qwen3.5-0.8B FT 20k",
              "Qwen3.5-2B FT 5k"):
        p = load_pred(METHODS[m], sub.index)
        clarke.append({"method": m, **{f"clarke_A_{15 * h}": float(np.mean(clarke_zones(sub[f"y_{h}"], p[:, h - 1]) == "A")) * 100
                                      for h in (2, 4)}})
    for m in ("Ridge (20k)", "Qwen3.5-0.8B FT 20k", "Qwen3.5-0.8B FT 5k", "Qwen3.5-2B FT 5k"):
        p = load_pred(METHODS[m], sub.index)
        err = p - sub[[f"y_{h}" for h in range(1, 5)]].to_numpy()
        level = pd.cut(sub["x_7"], [0, 70, 120, 180, 250, np.inf], right=False)
        row = {"method": m, **{f"bias_{15 * h}": float(err[:, h - 1].mean()) for h in range(1, 5)}}
        row |= {f"bias_60_last_{k}": float(v) for k, v in pd.Series(err[:, -1]).groupby(level.to_numpy(), observed=True).mean().items()}
        slope = np.polyfit(sub["y_4"].to_numpy(), err[:, -1], 1)[0]
        row["bias_60_slope_per_mgdl"] = float(slope)
        bias.append(row)
    pd.DataFrame(clarke).round(1).to_csv(out / "clarke.csv", index=False)
    bias = pd.DataFrame(bias)
    bias.round(3).to_csv(out / "bias_shape.csv", index=False)

    # 6. BCa vs percentile.
    bca = pd.DataFrame([{"method": a, "reference": b,
                         **bca_diff(sub, load_pred(METHODS[a], sub.index), load_pred(METHODS[b], sub.index))}
                        for a, b in MAIN_PAIRS]).round(3)
    bca.to_csv(out / "bca.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for title, t in (("Subset vs full test, phases (RMSE 60)", subset), ("Unparseable answers", fails),
                         ("Clarke A (%)", pd.DataFrame(clarke).round(1)), ("Bias shape (mg/dL)", bias.round(2)),
                         ("Percentile vs BCa intervals", bca)):
            print(f"=== {title} ===\n{t.to_string(index=False)}\n")


HISTORY = {"Qwen3.8-27B": METHODS["Qwen3.8-27B"], "Qwen3.8-27B 24 h": "qwen-qwen3.8-27b_cgm_ctx96_direct_nothink",
           "TimesFM 2.5 24 h": METHODS["TimesFM 2.5"], "Persistence": METHODS["Persistence"],
           "Ridge 24 h": "baselines_24h/subject/predictions/ridge_24h_test_llm.parquet",
           "GBM 24 h": "baselines_24h/subject/predictions/gbm_24h_test_llm.parquet"}
HISTORY_PAIRS = [("Qwen3.8-27B 24 h", "Qwen3.8-27B"), ("Qwen3.8-27B 24 h", "TimesFM 2.5 24 h"),
                 ("Qwen3.8-27B 24 h", "Ridge 24 h"), ("Qwen3.8-27B 24 h", "GBM 24 h")]


def history_check(n_boot: int = 10_000, seed: int = 0) -> None:
    sub = protocol_sets(load_windows(), "subject")["test_llm"]
    length = np.array([len(h) for h in history(pd.read_parquet(PROCESSED / "cgm.parquet"), sub, 96)])
    tables = []
    for label, keep in (("all windows", np.ones(len(sub), bool)), ("full 24 h only", length == 96)):
        w = sub[keep]
        subjects = w["subject_id"].to_numpy()
        groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
        y60, onset, at_risk = w["y_4"].to_numpy(float), w["hypo_onset"].to_numpy(bool), ~w["currently_hypo"].to_numpy(bool)
        st = {m: stats(load_pred(path, w.index), y60, onset, at_risk, groups, n_boot, seed) for m, path in HISTORY.items()}
        t = paired_table(st, HISTORY_PAIRS, n_boot)
        tables.append(t[t["endpoint"] == "rmse_60"].assign(windows=label, n=len(w)))
    table = pd.concat(tables, ignore_index=True)
    out = RESULTS / "checks"
    out.mkdir(exist_ok=True)
    table.round(4).to_csv(out / "history.csv", index=False)
    print(f"history length (readings): full 24 h {np.mean(length == 96):.1%}, < 12 h {np.mean(length < 48):.1%}, "
          f"min {length.min()}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(3).to_string(index=False))


def gbm_check(n_boot: int = 10_000, seed: int = 0) -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    from llmdia.baselines import _features, _x, _y

    sets = protocol_sets(load_windows(), "subject")
    train, val, sub = sets["train"], sets["val"], sets["test_llm"]
    f_train, f_val, f_test = (_features(w, None) for w in (train, val, sub))
    d_train, d_val = _y(train) - _x(train)[:, -1:], _y(val) - _x(val)[:, -1:]
    pred, iters = np.empty((len(sub), d_train.shape[1])), []
    for h in range(d_train.shape[1]):
        m = HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, early_stopping=True,
                                          random_state=0).fit(f_train, d_train[:, h], X_val=f_val, y_val=d_val[:, h])
        pred[:, h] = _x(sub)[:, -1] + m.predict(f_test)
        iters.append(m.n_iter_)
    subjects = sub["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    y60, onset, at_risk = sub["y_4"].to_numpy(float), sub["hypo_onset"].to_numpy(bool), ~sub["currently_hypo"].to_numpy(bool)
    st = {"GBM, validation subjects": stats(pred, y60, onset, at_risk, groups, n_boot, seed),
          "GBM": stats(load_pred(METHODS["GBM"], sub.index), y60, onset, at_risk, groups, n_boot, seed)}
    table = paired_table(st, [("GBM, validation subjects", "GBM")], n_boot).assign(iterations=str(iters))
    table.round(4).to_csv(RESULTS / "checks" / "gbm_early_stopping.csv", index=False)
    print(table.round(3).to_string(index=False))


TYPE_METHODS = ["Persistence", "Ridge", "GBM", "GRU", "TimesFM 2.5", "Qwen3.8-27B", "GPT-6-astra",
                "Qwen3.5-0.8B FT 20k"]


def type_check() -> None:
    sub = protocol_sets(load_windows(), "subject")["test_llm"]
    clinical = pd.read_parquet(PROCESSED / "clinical.parquet").groupby("subject_id")["diabetes_type"].first()
    kind = sub["subject_id"].map(clinical).to_numpy()
    paths = dict(METHODS) | {"GRU": "neural/subject/predictions/gru_test_llm.parquet"}
    rows = []
    for m in TYPE_METHODS:
        err = load_pred(paths[m], sub.index)[:, -1] - sub["y_4"].to_numpy(float)
        for k in np.unique(kind):
            mask = kind == k
            rows.append({"method": m, "diabetes_type": k, "subjects": sub.loc[mask, "subject_id"].nunique(),
                         "windows": int(mask.sum()), "rmse_60": float(np.sqrt(np.mean(err[mask] ** 2)))})
    table = pd.DataFrame(rows)
    table.round(3).to_csv(RESULTS / "checks" / "diabetes_type.csv", index=False)
    print(table.pivot(index="method", columns="diabetes_type", values="rmse_60").loc[TYPE_METHODS].round(1))
    print(table.drop_duplicates("diabetes_type")[["diabetes_type", "subjects", "windows"]].to_string(index=False))


if __name__ == "__main__":
    import sys
    {"history": history_check, "gbm": gbm_check, "type": type_check}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
