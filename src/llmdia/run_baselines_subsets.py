"""Baselines trained on exactly the windows used for LLM fine-tuning (learning-curve comparison).

    uv run python -m llmdia.run_baselines_subsets
"""

from __future__ import annotations

import json

import pandas as pd

from llmdia.baselines import TabularRegressor
from llmdia.experiment import (
    PROCESSED,
    PROJECT_ROOT,
    load_windows,
    protocol_sets,
    score_method,
    write_results,
)


def main() -> None:
    windows = load_windows()
    ids = json.loads((PROCESSED.parent / "finetune" / "window_ids.json").read_text())
    sets = {k: v for k, v in protocol_sets(windows, "subject").items() if k == "test_llm"}
    out_dir = PROJECT_ROOT / "results" / "baselines_subsets" / "subject"
    results, tft = [], {}
    for key in sorted((k for k in ids if k.startswith("train_")), key=lambda k: int(k.split("_")[1])):
        train = windows.loc[ids[key]]
        assert (train["split"] == "train").all()
        for kind in ("ridge", "gbm"):
            f = TabularRegressor(kind).fit(train)
            name = f"{kind}_{key.replace('train_', 'n')}"
            res, tft[name] = score_method(name, sets, {"test_llm": f.predict(sets["test_llm"])},
                                          out_dir / "predictions", n_boot=1000)
            results.append(res)
            print("done", name)
    write_results(pd.concat(results, ignore_index=True), tft, out_dir)


if __name__ == "__main__":
    main()
