"""External validation on DiaTrend: paired comparisons of the Shanghai-built methods.

All methods are applied to the same 10,800 DiaTrend test windows (200 per subject, 54 subjects)
without retraining; the fine-tuned LLM gets the bias correction estimated on the Shanghai validation
subjects. Ridge/GBM trained on DiaTrend itself (two-fold by subject) show what moving across
datasets costs. Same subject bootstrap and Holm correction as ``llmdia.compare``.

    uv run python -m llmdia.external_analysis
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from llmdia.compare import RESULTS, paired_table, stats
from llmdia.experiment import DATASETS, load_windows, protocol_sets

EXT = RESULTS / "external" / "diatrend" / "predictions"
LLM = RESULTS / "llm" / "diatrend"
METHODS = {
    "Persistence": EXT / "shanghai_persistence_test.parquet",
    "Damped trend": EXT / "shanghai_damped_trend_k3_test.parquet",
    "Ridge": EXT / "shanghai_ridge_test.parquet",
    "GBM": EXT / "shanghai_gbm_test.parquet",
    "k-NN (k=50)": EXT / "shanghai_knn_k50_test.parquet",
    "TimesFM 2.5 (24 h)": EXT / "timesfm25_ctx96_test.parquet",
    "Chronos-2 (24 h)": EXT / "chronos2_ctx96_test.parquet",
    "GRU": EXT / "shanghai_gru_test.parquet",
    "Ridge (DiaTrend)": EXT / "diatrend_ridge_2fold_test.parquet",
    "GRU (DiaTrend)": EXT / "diatrend_gru_2fold_test.parquet",
    "GBM (DiaTrend)": EXT / "diatrend_gbm_2fold_test.parquet",
    "Qwen3.5-0.8B FT 20k": LLM / "qwen3.5-0.8b-ft20k_cgm_ctx8_direct_nothink" / "predictions"
    / "qwen3.5-0.8b-ft20k_cgm_ctx8_direct_nothink_test_llm.parquet",
    "Qwen3.8-27B": LLM / "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink" / "predictions"
    / "qwen-qwen3.8-27b_cgm_ctx8_direct_nothink_test_llm.parquet",
}
PAIRS = [(m, "Persistence") for m in ("Damped trend", "Ridge", "GBM", "k-NN (k=50)", "GRU", "TimesFM 2.5 (24 h)",
                                      "Chronos-2 (24 h)", "Qwen3.5-0.8B FT 20k", "Qwen3.5-0.8B FT 20k +bias corr.",
                                      "Qwen3.8-27B", "Ridge (DiaTrend)", "GBM (DiaTrend)", "GRU (DiaTrend)")] \
    + [("Qwen3.8-27B", "GBM"), ("Qwen3.8-27B", "TimesFM 2.5 (24 h)"), ("Qwen3.5-0.8B FT 20k +bias corr.", "GBM"),
       ("Qwen3.8-27B", "Ridge"), ("Qwen3.8-27B", "k-NN (k=50)"), ("Qwen3.8-27B", "GRU"),
       ("Qwen3.5-0.8B FT 20k +bias corr.", "Ridge"),
       ("GBM", "GBM (DiaTrend)"), ("Ridge", "Ridge (DiaTrend)")]


def main(n_boot: int = 10_000, seed: int = 0) -> None:
    test = protocol_sets(load_windows(DATASETS["diatrend"] / "windows_L8_H4.parquet"), "external")["test"]
    preds = {m: pd.read_parquet(p).loc[test.index].filter(like="pred_").to_numpy(float)
             for m, p in METHODS.items() if p.exists()}
    bias = pd.read_csv(RESULTS / "bias_correction" / "val_bias.csv", index_col="method").loc["Qwen3.5-0.8B FT 20k"]
    if "Qwen3.5-0.8B FT 20k" in preds:
        preds["Qwen3.5-0.8B FT 20k +bias corr."] = preds["Qwen3.5-0.8B FT 20k"] - bias.to_numpy(float)

    y60, onset = test["y_4"].to_numpy(float), test["hypo_onset"].to_numpy(bool)
    at_risk = ~test["currently_hypo"].to_numpy(bool)
    subjects = test["subject_id"].to_numpy()
    groups = [np.flatnonzero(subjects == s) for s in np.unique(subjects)]
    names = list(preds)
    st = dict(zip(names, Parallel(n_jobs=-1)(
        delayed(stats)(preds[m], y60, onset, at_risk, groups, n_boot, seed) for m in names)))
    table = paired_table(st, [(a, b) for a, b in PAIRS if a in st and b in st], n_boot)
    summary = pd.DataFrame({m: {"rmse_60": st[m][0, 0], "rmse_60_ci_low": np.quantile(st[m][1:, 0], 0.025),
                                "rmse_60_ci_high": np.quantile(st[m][1:, 0], 0.975), "onset_auprc": st[m][0, 1]}
                            for m in names}).T.sort_values("rmse_60")
    # Skill relative to persistence: comparable across datasets, unlike absolute RMSE.
    summary["skill_vs_persistence"] = 1 - summary["rmse_60"] / summary.loc["Persistence", "rmse_60"]

    out = RESULTS / "external" / "diatrend"
    table.round(4).to_csv(out / "paired.csv", index=False)
    summary.round(3).rename_axis("method").to_csv(out / "methods.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(f"=== DiaTrend, {len(test)} windows, {len(groups)} subjects, onset prevalence "
              f"{onset[at_risk].mean():.2%} ===")
        print(summary.round(3).to_string())
        print(f"\n=== Paired comparisons ({n_boot} subject-bootstrap draws), Holm within endpoint ===")
        print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
