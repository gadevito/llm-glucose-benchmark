"""Paired comparisons between methods on the LLM test set, with multiple-comparison correction.

All methods are scored on the same bootstrap replicates (subjects resampled with replacement,
the same draws for every method), so each difference is paired. Two endpoints:
RMSE at 60 min (primary) and AUPRC for hypoglycaemia onset (secondary). The
comparisons form one family per endpoint; p-values are two-sided bootstrap
p-values, adjusted with Holm's step-down procedure within each family.

    uv run python -m llmdia.compare
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score

from llmdia.experiment import PROJECT_ROOT, load_windows, protocol_sets
from llmdia.windows import HYPO_L1

RESULTS = PROJECT_ROOT / "results"
LLM = RESULTS / "llm" / "subject"

# Short label -> prediction file on the subject-protocol LLM test set (test_llm).
METHODS = {
    # Classical baselines, trained on the full training set or on the fine-tuning subsets.
    "Persistence": "baselines/subject/predictions/persistence_test_llm.parquet",
    "Linear extrapolation": "baselines/subject/predictions/linear_trend_k3_phi1_test_llm.parquet",
    "Damped trend": "baselines/subject/predictions/damped_trend_k3_test_llm.parquet",
    "Ridge": "baselines/subject/predictions/ridge_test_llm.parquet",
    "GBM": "baselines/subject/predictions/gbm_test_llm.parquet",
    "Ridge (5k)": "baselines_subsets/subject/predictions/ridge_n5000_test_llm.parquet",
    "Ridge (20k)": "baselines_subsets/subject/predictions/ridge_n20000_test_llm.parquet",
    "GBM (20k)": "baselines_subsets/subject/predictions/gbm_n20000_test_llm.parquet",
    # k-NN analogs: k = 5 is the no-LLM control for the few-shot prompts; k = 50 tuned on validation.
    "k-NN (k=5)": "baselines_knn/subject/predictions/knn_k5_test_llm.parquet",
    "k-NN (k=50)": "baselines_knn/subject/predictions/knn_k50_test_llm.parquet",
    # Time-series foundation models, 24 h of context.
    "Chronos-Bolt": "foundation/subject/predictions/chronos_bolt_base_ctx96_test_llm.parquet",
    "Chronos-2": "foundation/subject/predictions/chronos2_ctx96_test_llm.parquet",
    "TimesFM 2.5": "foundation/subject/predictions/timesfm25_ctx96_test_llm.parquet",
    # Zero-shot LLMs, direct answer, 2 h of context.
    "Qwen3.5-0.8B": "qwen-qwen3.5-0.8b_cgm_ctx8_direct_nothink",
    "Qwen3.5-2B": "qwen-qwen3.5-2b_cgm_ctx8_direct_nothink",
    "Qwen3.5-4B": "qwen-qwen3.5-4b_cgm_ctx8_direct_nothink",
    "Qwen3.5-9B": "qwen-qwen3.5-9b_cgm_ctx8_direct_nothink",
    "Qwen3.8-27B": "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink",
    "Gemma 4 E2B": "google-gemma-4-e2b-it_cgm_ctx8_direct",
    "Gemma 4 E4B": "google-gemma-4-e4b-it_cgm_ctx8_direct",
    "Granite 4.2 3B": "ibm-granite-granite-4.2-3b_cgm_ctx8_direct_nothink",
    "Olmo-3 7B": "allenai-olmo-3-7b-instruct_cgm_ctx8_direct",
    "gpt-oss-20b": "openai-gpt-oss-20b_cgm_ctx8_direct_effort-low_retry4096",
    "gpt-oss-120b": "openai-gpt-oss-120b_cgm_ctx8_direct_effort-low",
    "GPT-6-astra": "gpt-6-astra_cgm_ctx8_direct_effort-low",
    # LoRA fine-tuned LLMs.
    "Qwen3.5-0.8B FT 5k": "qwen3.5-0.8b-ft5k_cgm_ctx8_direct_nothink",
    "Qwen3.5-0.8B FT 20k": "qwen3.5-0.8b-ft20k_cgm_ctx8_direct_nothink",
    "Qwen3.5-2B FT 5k": "qwen3.5-2b-ft5k_cgm_ctx8_direct_nothink",
}
ZERO_SHOT = ["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.8-27B", "Gemma 4 E2B",
             "Gemma 4 E4B", "Granite 4.2 3B", "Olmo-3 7B", "gpt-oss-20b", "gpt-oss-120b", "GPT-6-astra"]
FINE_TUNED = ["Qwen3.5-0.8B FT 5k", "Qwen3.5-0.8B FT 20k", "Qwen3.5-2B FT 5k"]

# Main family of comparisons: (method, reference). Difference = method - reference.
COMPARISONS = (
    # RQ1: does any LLM, zero-shot or fine-tuned, beat the trivial forecast?
    [(m, "Persistence") for m in ZERO_SHOT + FINE_TUNED]
    # RQ1: zero-shot LLMs against the cheap trained models and against the frontier model.
    + [("Qwen3.8-27B", "GPT-6-astra"), ("Qwen3.8-27B", "Ridge"), ("GPT-6-astra", "Ridge"),
       ("gpt-oss-120b", "gpt-oss-20b")]
    # RQ2: what fine-tuning buys, and whether it matches a classical model on the same data.
    + [("Qwen3.5-0.8B FT 5k", "Qwen3.5-0.8B"), ("Qwen3.5-0.8B FT 20k", "Qwen3.5-0.8B FT 5k"),
       ("Qwen3.5-2B FT 5k", "Qwen3.5-2B"), ("Qwen3.5-2B FT 5k", "Qwen3.5-0.8B FT 5k"),
       ("Qwen3.5-0.8B FT 5k", "Ridge (5k)"), ("Qwen3.5-2B FT 5k", "Ridge (5k)"),
       ("Qwen3.5-0.8B FT 20k", "Ridge (20k)"), ("Qwen3.5-0.8B FT 20k", "GBM (20k)"),
       ("Qwen3.5-0.8B FT 20k", "GBM")]
    # Context: time-series foundation models against the trained regressors.
    + [("TimesFM 2.5", "Persistence"), ("TimesFM 2.5", "Ridge"), ("GBM", "Ridge")]
)
ENDPOINTS = {"rmse_60": "lower", "onset_auprc": "higher"}


def load_pred(path: str, index: pd.Index) -> np.ndarray:
    file = RESULTS / path if path.endswith(".parquet") else LLM / path / "predictions" / f"{path}_test_llm.parquet"
    return pd.read_parquet(file).loc[index].filter(like="pred_").to_numpy(float)


def stats(pred: np.ndarray, y60: np.ndarray, onset: np.ndarray, at_risk: np.ndarray,
          groups: list[np.ndarray], n_boot: int, seed: int) -> np.ndarray:
    """(n_boot + 1, 2) array of [RMSE 60, onset AUPRC]; row 0 is the full test set.

    The draws depend only on ``seed``, so every method sees the same resampled subjects."""
    sq = (pred[:, -1] - y60) ** 2
    score = HYPO_L1 - pred.min(axis=1)
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n_boot + 1):
        idx = np.arange(len(y60)) if b == 0 else \
            np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        r = idx[at_risk[idx]]
        out.append((np.sqrt(sq[idx].mean()), average_precision_score(onset[r], score[r])))
    return np.array(out)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def paired_table(s: dict[str, np.ndarray], pairs: list[tuple[str, str]], n_boot: int) -> pd.DataFrame:
    """Paired differences (method - reference) per endpoint, bootstrap p-values, Holm within endpoint."""
    tables = []
    for j, (e, better) in enumerate(ENDPOINTS.items()):
        rows = []
        for m, ref in pairs:
            d = s[m][:, j] - s[ref][:, j]
            boot = d[1:]
            p = min(1.0, 2 * min((np.sum(boot <= 0) + 1) / (n_boot + 1), (np.sum(boot >= 0) + 1) / (n_boot + 1)))
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append({"endpoint": e, "method": m, "reference": ref, "method_value": s[m][0, j],
                         "reference_value": s[ref][0, j], "diff": d[0], "ci_low": lo, "ci_high": hi, "p": p})
        t = pd.DataFrame(rows)
        t["p_holm"] = holm(t["p"].to_numpy())
        sign = np.sign(t["diff"]) * (1 if better == "lower" else -1)
        t["verdict"] = np.where(t["p_holm"] >= 0.05, "n.s.", np.where(sign < 0, "better", "worse"))
        tables.append(t)
    return pd.concat(tables, ignore_index=True)


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    w = protocol_sets(load_windows(), "subject")["test_llm"]
    y60, onset = w["y_4"].to_numpy(float), w["hypo_onset"].to_numpy(bool)
    at_risk = ~w["currently_hypo"].to_numpy(bool)
    subjects = w["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]

    names = list(METHODS)
    res = Parallel(n_jobs=-1)(delayed(stats)(load_pred(METHODS[m], w.index), y60, onset, at_risk,
                                                    groups, n_boot, seed)
                              for m in names)
    s = dict(zip(names, res))

    out_dir = RESULTS / "comparisons"
    out_dir.mkdir(exist_ok=True)
    rows = []
    for m in names:
        row = {"method": m}
        for j, e in enumerate(ENDPOINTS):
            lo, hi = np.quantile(s[m][1:, j], [0.025, 0.975])
            row |= {e: s[m][0, j], f"{e}_ci_low": lo, f"{e}_ci_high": hi}
        rows.append(row)
    pd.DataFrame(rows).round(3).to_csv(out_dir / "subject_methods.csv", index=False)

    table = paired_table(s, COMPARISONS, n_boot)
    table.round({"method_value": 3, "reference_value": 3, "diff": 3, "ci_low": 3, "ci_high": 3,
                 "p": 4, "p_holm": 4}).to_csv(out_dir / "subject_paired.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_rows", 200):
        for e in ENDPOINTS:
            t = table[table.endpoint == e].drop(columns="endpoint")
            print(f"\n=== {e}: method - reference, subject bootstrap ({n_boot} paired draws), Holm ===")
            print(t.round({"method_value": 2, "reference_value": 2, "diff": 2, "ci_low": 2, "ci_high": 2,
                           "p": 4, "p_holm": 4}).to_string(index=False))


if __name__ == "__main__":
    main()
