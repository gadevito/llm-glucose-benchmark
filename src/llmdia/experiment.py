"""Shared experiment plumbing: evaluation sets per protocol, scoring and result files.

Every method (baselines, time-series foundation models, LLMs) is scored through
``score_method`` and written with ``write_results``, so all numbers are comparable.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from llmdia.metrics import per_subject_summary, subject_bootstrap
from llmdia.windows import systematic_subsample

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT_ROOT / "data" / "processed"
PROTOCOLS = {"subject": "split", "temporal": "split_temporal", "external": "split_external"}
DATASETS = {"shanghai": PROCESSED, "diatrend": PROCESSED.parent / "diatrend"}

SUMMARY_COLUMNS = ["rmse_all", "rmse_15", "rmse_30", "rmse_60", "mae_60", "clarke_A_60",
                   "any_f1", "onset_sensitivity", "onset_ppv", "onset_f1", "onset_auprc", "onset_ppv_at_sens80"]


def load_windows(path: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet(path or PROCESSED / "windows_L8_H4.parquet")


def protocol_sets(windows: pd.DataFrame, protocol: str) -> dict[str, pd.DataFrame]:
    """train / val / test windows of a protocol, plus the hourly subsamples ``val_llm`` / ``test_llm``.

    ``external`` (DiaTrend): only a test set, already a fixed sample, used whole for every method."""
    split = windows[PROTOCOLS[protocol]]
    if protocol == "external":
        test = windows[split == "test"]
        return {"test": test, "test_llm": test}
    sets = {s: windows[split == s] for s in ("train", "val", "test")}
    sets["val_llm"] = systematic_subsample(sets["val"], every=4)
    sets["test_llm"] = systematic_subsample(sets["test"], every=4)
    return sets


def score_method(name: str, eval_sets: dict[str, pd.DataFrame], preds: dict[str, np.ndarray],
                 pred_dir: Path, n_boot: int) -> tuple[pd.DataFrame, dict[str, str] | None]:
    """Save predictions and return (metrics with subject-bootstrap CIs, TFT-style test summary)."""
    pred_dir.mkdir(parents=True, exist_ok=True)
    rows, tft_style = [], None
    for split, pred in preds.items():
        w = eval_sets[split]
        pd.DataFrame(pred, index=w.index, columns=[f"pred_{h}" for h in range(1, pred.shape[1] + 1)]) \
            .join(w[["recording_id", "subject_id", "t_last"]]) \
            .to_parquet(pred_dir / f"{name}_{split}.parquet")
        # TFT-convention summary on the full test set, or on the LLM subset when that is all a run has.
        if split == "test" or (split == "test_llm" and "test" not in preds):
            tft_style = {"split": split, **per_subject_summary(w, pred)}
        res = subject_bootstrap(w, pred, n_boot=n_boot)
        res.insert(0, "split", split)
        res.insert(0, "method", name)
        rows.append(res.rename_axis("metric").reset_index())
    return pd.concat(rows, ignore_index=True), tft_style


def write_results(results: pd.DataFrame, tft_style: dict[str, dict[str, str]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "metrics.csv", index=False)
    table = results.pivot_table(index=["split", "method"], columns="metric", values="value", sort=False)
    table = table.reindex(columns=SUMMARY_COLUMNS).round(3)  # metrics may be all-NaN on tiny samples
    table.to_csv(out_dir / "summary.csv")
    tft_table = pd.DataFrame.from_dict(tft_style, orient="index")
    tft_table.to_csv(out_dir / "test_per_subject_mean_sd.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table)
        print("\nTest, mean ± SD across subjects (TFT paper convention)")
        print(tft_table)
