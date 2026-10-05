"""Supervised fine-tuning data for LLM glucose forecasting.

Examples come only from train subjects (validation examples only from val subjects).
The prompt is exactly the zero-shot one (``build_prompt``, CGM-only, direct answer), so
a fine-tuned model is evaluated with the same run script; the target is the true
glucose at 15/30/45/60 min as JSON. Subsets are nested (1k ⊂ 5k ⊂ 20k) so the learning
curve varies only the amount of data; their window ids are saved so the gradient
boosting comparison can be trained on exactly the same windows.

    uv run python -m llmdia.llm.finetune_data --sizes 1000 5000 20000 --val 500
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from llmdia.experiment import PROJECT_ROOT, PROTOCOLS, load_windows
from llmdia.llm.prompts import HORIZONS_MIN, build_prompt

OUT = PROJECT_ROOT / "data" / "finetune"


def example(row: pd.Series, variant: str = "cgm") -> dict:
    history = row[[f"x_{i}" for i in range(8)]].to_numpy(float)
    messages = build_prompt(history, row["t_last"], variant, answer="direct")
    target = {str(h): round(float(row[f"y_{k}"])) for k, h in enumerate(HORIZONS_MIN, start=1)}
    return {"window": int(row.name), "subject_id": row["subject_id"],
            "prompt": messages, "completion": [{"role": "assistant", "content": json.dumps(target)}]}


def write_jsonl(path, rows: pd.DataFrame) -> None:
    with path.open("w") as f:
        for _, r in rows.iterrows():
            f.write(json.dumps(example(r)) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[1000, 5000, 20000])
    p.add_argument("--val", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--protocol", choices=list(PROTOCOLS), default="subject",
                   help="temporal: TFT protocol (earlier data of every subject), written to data/finetune_temporal")
    args = p.parse_args()

    windows = load_windows()
    split = windows[PROTOCOLS[args.protocol]]
    train, val = windows[split == "train"], windows[split == "val"]
    out = OUT if args.protocol == "subject" else OUT.with_name("finetune_temporal")
    order = np.random.default_rng(args.seed).permutation(train.index.to_numpy())
    out.mkdir(parents=True, exist_ok=True)
    ids = {}
    for n in sorted(args.sizes):
        sub = train.loc[order[:n]]
        write_jsonl(out / f"train_{n}.jsonl", sub)
        ids[f"train_{n}"] = [int(i) for i in order[:n]]
        print(f"train_{n}: {n} windows, {sub['subject_id'].nunique()} subjects, "
              f"hypo_any {sub['hypo_any'].mean():.3f}")
    v = val.sample(args.val, random_state=args.seed)
    write_jsonl(out / "val.jsonl", v)
    ids["val"] = [int(i) for i in v.index]
    (out / "window_ids.json").write_text(json.dumps(ids))
    print(f"val: {len(v)} windows, {v['subject_id'].nunique()} subjects")
    if args.protocol == "subject":
        assert not set(train["subject_id"]) & set(v["subject_id"]), "subject leak between train and val"


if __name__ == "__main__":
    main()
