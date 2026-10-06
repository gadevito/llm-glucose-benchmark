"""Robustness of the main results.

Zero-shot: Qwen3.8-27B, the only zero-shot LLM that beats persistence, repeated twice (same server,
temperature 0) and given 24 h of history instead of 2 h, against persistence, TimesFM 2.5 (24 h),
Ridge and GBM.

Reasoning: Qwen3.8-27B with thinking on (same direct prompt) on a fixed 500-window subset of test_llm,
against its direct answers, persistence and Ridge on the same windows; answers cut at the token limit
fall back to persistence, and the completed windows are also compared on their own. RMSE only: the
subset holds too few hypoglycaemia onsets for AUPRC.

Fine-tuning: three seeds and an alternative learning rate (Qwen3.5-0.8B, 5k).

The learning rate is chosen on the validation subjects (val_llm RMSE at 60 min); the test results of
every variant are reported anyway. Each variant is compared with persistence and with Ridge trained on
the same 5k windows, before and after the validation-estimated bias correction (as in
``llmdia.bias_correction``), on the same subject-bootstrap draws; Holm within each endpoint.

    uv run python -m llmdia.robustness
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.baselines import TabularRegressor
from llmdia.bias_correction import val_pred
from llmdia.compare import LLM, METHODS, RESULTS, holm, load_pred, paired_table, stats
from llmdia.experiment import PROCESSED, load_windows, protocol_sets

VARIANTS = {  # label -> (run name, seed, learning rate)
    "seed 0, lr 2e-4": ("qwen3.5-0.8b-ft5k_cgm_ctx8_direct_nothink", 0, 2e-4),
    "seed 1, lr 2e-4": ("qwen3.5-0.8b-ft5k-s1_cgm_ctx8_direct_nothink", 1, 2e-4),
    "seed 2, lr 2e-4": ("qwen3.5-0.8b-ft5k-s2_cgm_ctx8_direct_nothink", 2, 2e-4),
    "seed 0, lr 1e-4": ("qwen3.5-0.8b-ft5k-lr1e-4_cgm_ctx8_direct_nothink", 0, 1e-4),
}


ZERO_SHOT = {  # label -> run name
    "Qwen3.8-27B rep 1": "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink_rep1",
    "Qwen3.8-27B rep 2": "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink_rep2",
    "Qwen3.8-27B 24 h": "qwen-qwen3.8-27b_cgm_ctx96_direct_nothink",
}


def zero_shot(n_boot: int, seed: int) -> None:
    test = protocol_sets(load_windows(), "subject")["test_llm"]
    preds = {m: load_pred(METHODS[m], test.index) for m in ("Persistence", "Ridge", "GBM", "TimesFM 2.5", "Qwen3.8-27B")}
    preds |= {label: load_pred(run, test.index) for label, run in ZERO_SHOT.items()}
    y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    names = list(preds)
    st = dict(zip(names, Parallel(n_jobs=-1)(
        delayed(stats)(preds[m], y60, onset, at_risk, groups, n_boot, seed) for m in names)))
    pairs = [("Qwen3.8-27B rep 1", "Qwen3.8-27B"), ("Qwen3.8-27B rep 2", "Qwen3.8-27B"),
             ("Qwen3.8-27B rep 1", "Persistence"), ("Qwen3.8-27B rep 2", "Persistence")] \
        + [("Qwen3.8-27B 24 h", ref) for ref in ("Qwen3.8-27B", "Persistence", "TimesFM 2.5", "Ridge", "GBM")]
    table = paired_table(st, pairs, n_boot)
    out_dir = RESULTS / "robustness"
    out_dir.mkdir(exist_ok=True)
    table.round(4).to_csv(out_dir / "zeroshot_paired.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"=== Qwen3.8-27B repetitions and 24 h history ({n_boot} subject-bootstrap draws), Holm ===")
        print(table.round(3).to_string(index=False))


CLINICAL = {  # label -> prediction file or run name
    "Qwen3.8-27B +clinical": "qwen-qwen3.8-27b_clinical_ctx8_direct_nothink",
    "Ridge +clinical": "baselines/subject/predictions/ridge_clinical_test_llm.parquet",
    "GBM +clinical": "baselines/subject/predictions/gbm_clinical_test_llm.parquet",
}


def clinical(n_boot: int, seed: int) -> None:
    """Clinical summary in the prompt for Qwen3.8-27B, and the same record as features for Ridge and GBM."""
    test = protocol_sets(load_windows(), "subject")["test_llm"]
    preds = {m: load_pred(METHODS[m], test.index) for m in ("Ridge", "GBM", "Qwen3.8-27B")}
    preds |= {label: load_pred(path, test.index) for label, path in CLINICAL.items()}
    y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    names = list(preds)
    st = dict(zip(names, Parallel(n_jobs=-1)(
        delayed(stats)(preds[m], y60, onset, at_risk, groups, n_boot, seed) for m in names)))
    pairs = [("Qwen3.8-27B +clinical", "Qwen3.8-27B"), ("Ridge +clinical", "Ridge"), ("GBM +clinical", "GBM"),
             ("Qwen3.8-27B +clinical", "GBM +clinical")]
    table = paired_table(st, pairs, n_boot)
    table.round(4).to_csv(RESULTS / "robustness" / "clinical_paired.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"=== Clinical summary ({n_boot} subject-bootstrap draws), Holm ===")
        print(table.round(3).to_string(index=False))


THINKING = "qwen-qwen3.8-27b_cgm_ctx8_direct_sub500"


def paired_rmse(w: pd.DataFrame, a: np.ndarray, b: np.ndarray, n_boot: int, seed: int) -> dict[str, float]:
    """RMSE at 60 min of a minus b on windows w, CI and two-sided p from a subject bootstrap."""
    y = w["y_4"].to_numpy(float)
    codes, keys = pd.factorize(w["subject_id"])
    n = np.bincount(codes)
    sa, sb = (np.bincount(codes, (p[:, -1] - y) ** 2) for p in (a, b))
    rng = np.random.default_rng(seed)
    wt = np.stack([np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys)) for _ in range(n_boot)])
    d = np.sqrt(wt @ sa / (wt @ n)) - np.sqrt(wt @ sb / (wt @ n))
    p = min(1.0, 2 * min((np.sum(d <= 0) + 1) / (n_boot + 1), (np.sum(d >= 0) + 1) / (n_boot + 1)))
    return {"method_value": np.sqrt(sa.sum() / n.sum()), "reference_value": np.sqrt(sb.sum() / n.sum()),
            "diff": np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum()),
            "ci_low": np.quantile(d, 0.025), "ci_high": np.quantile(d, 0.975), "p": p}


def reasoning(n_boot: int, seed: int) -> None:
    test = protocol_sets(load_windows(), "subject")["test_llm"]
    pred = pd.read_parquet(LLM / THINKING / "predictions" / f"{THINKING}_test_llm.parquet")
    w = test.loc[pred.index]
    cache = {}
    for line in (LLM.parent / "cache" / "qwen-qwen3.8-27b_cgm_ctx8_direct.jsonl").read_text().splitlines():
        r = json.loads(line)
        cache[r["window"]] = r
    done = np.array([cache[i].get("finish_reason") == "stop" for i in w.index])
    preds = {"thinking": pred.filter(like="pred_").to_numpy(float),
             "direct": load_pred(METHODS["Qwen3.8-27B"], w.index),
             "Persistence": load_pred(METHODS["Persistence"], w.index), "Ridge": load_pred(METHODS["Ridge"], w.index)}
    rows = []
    for subset, mask in (("all 500 (cut answers -> persistence)", np.ones(len(w), bool)),
                         ("completed answers only", done)):
        for a, b in (("thinking", "direct"), ("thinking", "Persistence"), ("direct", "Persistence"),
                     ("thinking", "Ridge")):
            rows.append({"windows": subset, "n": int(mask.sum()), "method": a, "reference": b,
                         **paired_rmse(w[mask], preds[a][mask], preds[b][mask], n_boot, seed)})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(table["p"].to_numpy())
    slope = ((w["x_7"] - w["x_5"]) / 30).abs().to_numpy()
    tokens = np.array([cache[i].get("completion_tokens") or 0 for i in w.index])
    info = {"windows": len(w), "subjects": int(w["subject_id"].nunique()), "cut_at_limit": int((~done).sum()),
            "cut_rate_trend_above_1": float((~done)[slope > 1].mean()),
            "cut_rate_trend_below_1": float((~done)[slope <= 1].mean()),
            "mean_completion_tokens": float(tokens.mean()), "median_completion_tokens": float(np.median(tokens)),
            "median_latency_s": float(np.median([cache[i].get("latency_s") for i in w.index]))}
    out_dir = RESULTS / "robustness"
    out_dir.mkdir(exist_ok=True)
    table.round(4).to_csv(out_dir / "reasoning_paired.csv", index=False)
    (out_dir / "reasoning_info.json").write_text(json.dumps(info, indent=2))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"=== Qwen3.8-27B with thinking on, RMSE at 60 min ({n_boot} subject-bootstrap draws), Holm ===")
        print(json.dumps(info, indent=2))
        print(table.round(3).to_string(index=False))


def finetune(n_boot: int, seed: int) -> None:
    windows = load_windows()
    sets = protocol_sets(windows, "subject")
    val, test = sets["val_llm"], sets["test_llm"]
    y_val = val[[f"y_{h}" for h in range(1, 5)]].to_numpy(float)
    y_test = test[[f"y_{h}" for h in range(1, 5)]].to_numpy(float)
    ids = json.loads((PROCESSED.parent / "finetune" / "window_ids.json").read_text())

    ridge = TabularRegressor("ridge").fit(windows.loc[ids["train_5000"]])
    ridge_test = ridge.predict(test)
    preds = {"Persistence": load_pred(METHODS["Persistence"], test.index), "Ridge (5k)": ridge_test,
             "Ridge (5k) +bias corr.": ridge_test - (ridge.predict(val) - y_val).mean(axis=0)}
    rows = []
    for label, (run, s, lr) in VARIANTS.items():
        pv = val_pred(run, val.index)
        bias = (pv - y_val).mean(axis=0)
        preds[label] = load_pred(run, test.index)
        preds[f"{label} +bias corr."] = preds[label] - bias
        rows.append({"variant": label, "seed": s, "lr": lr,
                     "val_rmse_60": float(np.sqrt(np.mean((pv[:, -1] - y_val[:, -1]) ** 2))),
                     "val_bias_60": float(bias[-1]),
                     "test_rmse_60": float(np.sqrt(np.mean((preds[label][:, -1] - y_test[:, -1]) ** 2))),
                     "test_rmse_60_corr": float(np.sqrt(np.mean((preds[f"{label} +bias corr."][:, -1]
                                                                 - y_test[:, -1]) ** 2)))})
    variants = pd.DataFrame(rows)

    y60, onset = y_test[:, -1], test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    names = list(preds)
    st = dict(zip(names, Parallel(n_jobs=-1)(
        delayed(stats)(preds[m], y60, onset, at_risk, groups, n_boot, seed) for m in names)))
    variants["test_onset_auprc"] = [st[v][0, 1] for v in VARIANTS]
    pairs = [(v, "Persistence") for v in VARIANTS] + [(v, "Ridge (5k)") for v in VARIANTS] \
        + [(f"{v} +bias corr.", "Ridge (5k) +bias corr.") for v in VARIANTS]
    table = paired_table(st, pairs, n_boot)

    out_dir = RESULTS / "robustness"
    out_dir.mkdir(exist_ok=True)
    variants.round({c: 3 for c in variants.columns if c != "lr"}).to_csv(out_dir / "finetune_variants.csv", index=False)
    table.round(4).to_csv(out_dir / "finetune_paired.csv", index=False)
    lr2 = variants[variants.lr == 2e-4]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("=== Qwen3.5-0.8B fine-tuned on 5k windows: variants ===")
        print(variants.round({c: 3 for c in variants.columns if c != "lr"}).to_string(index=False))
        print(f"\nlr 2e-4 over 3 seeds: test RMSE 60 {lr2.test_rmse_60.mean():.2f} ± {lr2.test_rmse_60.std():.2f} (SD), "
              f"corrected {lr2.test_rmse_60_corr.mean():.2f} ± {lr2.test_rmse_60_corr.std():.2f}; "
              f"val RMSE 60 {lr2.val_rmse_60.mean():.2f} vs lr 1e-4 {variants.val_rmse_60.iloc[-1]:.2f}")
        print(f"\n=== Paired comparisons ({n_boot} subject-bootstrap draws), Holm within endpoint ===")
        print(table.round(3).to_string(index=False))


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    zero_shot(n_boot, seed)
    print()
    reasoning(n_boot, seed)
    print()
    finetune(n_boot, seed)
    print()
    clinical(n_boot, seed)


if __name__ == "__main__":
    main()
