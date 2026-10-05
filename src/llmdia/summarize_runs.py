"""Rebuild the TFT-convention summary (mean ± SD across subjects) from saved predictions.

Runs evaluated only on the LLM test subset used to get no per-subject summary; this
recomputes ``test_per_subject_mean_sd.csv`` for every run under ``results/llm`` from its
saved predictions, without calling any model. It also writes
``test_llm_per_subject_mean_sd.csv`` for the classical baselines and the GRU, so that they can be
compared with the LLMs on the same hourly test sample (their ``test_per_subject_mean_sd.csv``
refers to the full test set).

    uv run python -m llmdia.summarize_runs
"""

from __future__ import annotations

import pandas as pd

from llmdia.experiment import PROJECT_ROOT, load_windows, protocol_sets
from llmdia.metrics import per_subject_summary


def main() -> None:
    windows = load_windows()
    for protocol in ("subject", "temporal"):
        w = protocol_sets(windows, protocol)["test_llm"]
        for run_dir in sorted((PROJECT_ROOT / "results" / "llm" / protocol).glob("*")):
            pred_file = run_dir / "predictions" / f"{run_dir.name}_test_llm.parquet"
            if "_pilot" in run_dir.name or not pred_file.exists():
                continue
            pred = pd.read_parquet(pred_file)  # runs on a fixed subset (_subN) cover only part of test_llm
            pred = pred.loc[w.index.intersection(pred.index)]
            summary = {"split": "test_llm", **per_subject_summary(w.loc[pred.index], pred.filter(like="pred_").to_numpy())}
            pd.DataFrame.from_dict({run_dir.name: summary}, orient="index") \
                .to_csv(run_dir / "test_per_subject_mean_sd.csv")
            print(f"{protocol:8s} {run_dir.name:55s} 30 min {summary['rmse_30']:>11s}  60 min {summary['rmse_60']:>11s}")

        # Classical baselines and the GRU on the same hourly sample.
        for group in ("baselines", "neural"):
            out_dir = PROJECT_ROOT / "results" / group / protocol
            rows = {}
            for pred_file in sorted((out_dir / "predictions").glob("*_test_llm.parquet")):
                method = pred_file.name.removesuffix("_test_llm.parquet")
                pred = pd.read_parquet(pred_file)
                pred = pred.loc[w.index.intersection(pred.index)]
                rows[method] = per_subject_summary(w.loc[pred.index], pred.filter(like="pred_").to_numpy())
                print(f"{protocol:8s} {group + '/' + method:55s} 30 min {rows[method]['rmse_30']:>11s}  "
                      f"60 min {rows[method]['rmse_60']:>11s}")
            if rows:
                pd.DataFrame.from_dict(rows, orient="index").to_csv(out_dir / "test_llm_per_subject_mean_sd.csv")


if __name__ == "__main__":
    main()
