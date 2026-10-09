"""Zero-shot LLM glucose forecasting on the fixed LLM test set.

    uv sync --extra llm
    uv run python -m llmdia.llm.run --model qwen3.5-4b-mlx --variant cgm
    uv run python -m llmdia.llm.run --model gpt-oss:20b --base-url http://localhost:11434/v1

Responses are cached in results/llm/cache/, so a run can be interrupted and resumed.
Unparseable answers are counted and replaced by persistence for scoring.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time

import numpy as np
import pandas as pd

from llmdia.baselines import KNNAnalog, own_history_neighbours
from llmdia.events import event_lines, event_table, recent
from llmdia.experiment import (
    DATASETS,
    PROCESSED,
    PROJECT_ROOT,
    load_windows,
    protocol_sets,
    score_method,
    write_results,
)
from llmdia.foundation import history
from llmdia.llm.client import ChatClient, ResponseCache, run_prompts
from llmdia.llm.prompts import ANSWERS, VARIANTS, build_prompt, parse_forecast
from llmdia.windows import systematic_subsample

LLM_RESULTS = PROJECT_ROOT / "results" / "llm"


def slug(model: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-")


def few_shot_examples(windows: pd.DataFrame, w: pd.DataFrame, args) -> list[list]:
    """Per window, ``args.shots`` training windows (history, t_last, true next values), nearest last."""
    if args.context != 8 or args.variant != "cgm":
        raise SystemExit("few-shot is defined for the 8-reading cgm prompt only")
    if args.shot_source == "own":  # the same patient's earlier windows, targets already observed
        ids = [row[::-1] for row in own_history_neighbours(windows, w, args.shots)]
        x, y = windows[[f"x_{j}" for j in range(8)]], windows[[f"y_{j}" for j in range(1, 5)]]
        return [[(x.loc[k].to_numpy(float), windows.at[k, "t_last"], y.loc[k].to_numpy(float)) for k in row]
                for row in ids]
    train = protocol_sets(windows, args.protocol)["train"]
    if args.shot_source == "retrieved":
        ids = KNNAnalog(k=args.shots).fit(train).neighbours(w)[:, ::-1]  # nearest example right before the query
    else:  # reproducible per window
        ids = np.stack([np.random.default_rng(int(i)).choice(train.index.to_numpy(), args.shots, replace=False)
                        for i in w.index])
    x = train[[f"x_{j}" for j in range(8)]]
    y = train[[f"y_{j}" for j in range(1, 5)]]
    return [[(x.loc[k].to_numpy(float), train.at[k, "t_last"], y.loc[k].to_numpy(float)) for k in row]
            for row in ids]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", default="http://localhost:1234/v1")
    p.add_argument("--variant", choices=VARIANTS, default="cgm")
    p.add_argument("--answer", choices=ANSWERS, default="reason",
                   help="reason: brief written reasoning, then JSON; direct: JSON only")
    p.add_argument("--context", type=int, default=8, help="readings of history (8 = 2 h)")
    p.add_argument("--protocol", choices=["subject", "temporal"], default="subject")
    p.add_argument("--dataset", choices=["shanghai", "diatrend"], default="shanghai",
                   help="diatrend: external test set (protocol 'external'), cgm prompt only")
    p.add_argument("--split", default="test_llm")
    p.add_argument("--limit", type=int, default=None, help="random subset of windows (pilot runs)")
    p.add_argument("--timeout", type=float, default=600, help="seconds per request (long reasoning needs more)")
    p.add_argument("--subset", type=int, default=None,
                   help="fixed random subset of windows for costly configurations (a result, not a pilot)")
    p.add_argument("--shots", type=int, default=0,
                   help="few-shot: k example windows from training subjects, with their true next values")
    p.add_argument("--shot-source", choices=["retrieved", "random", "own"], default="retrieved",
                   help="retrieved: k nearest training windows (as the k-NN baseline); random: k random ones; "
                        "own: k nearest earlier windows of the same patient whose outcome is already known")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--no-think", action="store_true",
                   help="disable reasoning (chat_template_kwargs enable_thinking=false; Qwen3/3.5)")
    p.add_argument("--rep", type=int, default=0,
                   help="repetition index: separate cache and seed, to measure run-to-run variability")
    p.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None, help="gpt-oss")
    p.add_argument("--openai-reasoning", action="store_true",
                   help="OpenAI reasoning model (e.g. gpt-6-astra): max_completion_tokens, default temperature")
    p.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens (cost report)")
    p.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens (cost report)")
    p.add_argument("--retry-max-tokens", type=int, default=None,
                   help="redo only the unparseable answers with this token limit (separate cache and run name)")
    args = p.parse_args()

    data_dir = DATASETS[args.dataset]
    if args.dataset == "diatrend":
        if args.variant != "cgm" or args.shots:
            raise SystemExit("DiaTrend: cgm prompt only (no clinical summary, no few-shot)")
        args.protocol = "external"
    windows = load_windows(data_dir / "windows_L8_H4.parquet")
    sets = protocol_sets(windows, args.protocol)
    if args.split == "train_llm":  # hourly sample of the training subjects, for alternative subject splits
        sets["train_llm"] = systematic_subsample(sets["train"], every=4)
    w = sets[args.split]
    if args.limit:
        w = w.sample(args.limit, random_state=0).sort_index()
    if args.subset:  # prefixes of one fixed permutation: a smaller subset is inside every larger one
        w = w.iloc[np.sort(np.random.default_rng(0).permutation(len(w))[:args.subset])]
    cgm = pd.read_parquet(data_dir / "cgm.parquet")
    clinical = pd.read_parquet(PROCESSED / "clinical.parquet").set_index("recording_id")

    hist = history(cgm, w, args.context)
    shots = few_shot_examples(windows, w, args) if args.shots else [()] * len(w)
    events = [event_lines(e) for e in recent(event_table(cgm), w)] if args.variant == "events" else [None] * len(w)
    jobs = [(int(i), build_prompt(h, t, args.variant, clinical.loc[r] if args.variant == "clinical" else None,
                                  answer=args.answer, examples=ex, events=ev,
                                  example_label="Earlier example from this patient." if args.shot_source == "own"
                                  else "Example from another patient."))
            for i, h, t, r, ex, ev in zip(w.index, hist, w["t_last"], w["recording_id"], shots, events)]

    extra_body, suffix = {}, "" if args.answer == "reason" else f"_{args.answer}"
    if args.no_think:
        extra_body["chat_template_kwargs"] = {"enable_thinking": False}
        suffix += "_nothink"
    if args.reasoning_effort:
        extra_body["reasoning_effort"] = args.reasoning_effort
        suffix += f"_effort-{args.reasoning_effort}"
    if args.shots:
        suffix += f"_shots{args.shots}" + ("" if args.shot_source == "retrieved" else f"-{args.shot_source}")
    if args.rep:
        suffix += f"_rep{args.rep}"
    name = f"{slug(args.model)}_{args.variant}_ctx{args.context}{suffix}"
    cache_dir = LLM_RESULTS / "cache" / ("diatrend" if args.dataset == "diatrend" else "")
    cache = ResponseCache(cache_dir / f"{name}.jsonl")
    client = ChatClient(args.model, args.base_url, temperature=args.temperature, max_tokens=args.max_tokens,
                        seed=args.rep, timeout=args.timeout, extra_body=extra_body,
                        openai_reasoning=args.openai_reasoning)

    start = time.time()

    def progress(i: int, n: int) -> None:
        if i % 25 == 0 or i == n:
            rate = i / (time.time() - start)
            print(f"\r{i}/{n} new responses, {rate:.2f}/s, ETA {(n - i) / rate / 60:.0f} min",
                  end="", file=sys.stderr, flush=True)

    responses = run_prompts(client, cache, jobs, workers=args.workers, progress=progress)
    print(file=sys.stderr)

    parsed = [parse_forecast(responses[int(i)].get("response", "")) for i in w.index]
    retried = 0
    if args.retry_max_tokens:
        # Keep the original answers; redo only the unparseable ones (mostly reasoning cut at the limit).
        redo = [job for job, v in zip(jobs, parsed) if v is None]
        retry_cache = ResponseCache(cache_dir / f"{name}_retry{args.retry_max_tokens}.jsonl")
        retry_client = ChatClient(args.model, args.base_url, temperature=args.temperature,
                                  max_tokens=args.retry_max_tokens, seed=args.rep, extra_body=extra_body,
                                  timeout=args.timeout, openai_reasoning=args.openai_reasoning)
        print(f"retrying {len(redo)} unparseable answers with max_tokens={args.retry_max_tokens}", file=sys.stderr)
        start = time.time()
        redone = run_prompts(retry_client, retry_cache, redo, workers=args.workers, progress=progress)
        print(file=sys.stderr)
        for k, i in enumerate(w.index):
            if parsed[k] is None and int(i) in redone:
                responses[int(i)] = redone[int(i)]
                parsed[k] = parse_forecast(redone[int(i)].get("response", ""))
        retried = len(redo)
        name += f"_retry{args.retry_max_tokens}"
    failed = np.array([v is None for v in parsed])
    last = w["x_7"].to_numpy(float)
    pred = np.stack([v if v is not None else np.repeat(last[k], 4) for k, v in enumerate(parsed)])

    # Runs on another split get their own directory, so they never overwrite the test results.
    run_name = name + ("" if args.split == "test_llm" else f"_{args.split}") + (f"_pilot{args.limit}" if args.limit else "") \
        + (f"_sub{args.subset}" if args.subset else "")
    out_dir = LLM_RESULTS / ("diatrend" if args.dataset == "diatrend" else args.protocol) / run_name
    res, tft = score_method(run_name, {args.split: w}, {args.split: pred}, out_dir / "predictions", args.n_boot)
    lat = [r.get("latency_s") for r in responses.values() if r.get("latency_s") is not None]
    toks = [r.get("completion_tokens") for r in responses.values() if r.get("completion_tokens")]
    info = {
        "model": args.model, "base_url": args.base_url, "variant": args.variant, "answer": args.answer, "context": args.context,
        "protocol": args.protocol, "split": args.split, "rep": args.rep, "n_windows": len(w), "limit": args.limit,
        "subset": args.subset,
        "temperature": args.temperature, "max_tokens": args.max_tokens, "extra_body": extra_body,
        "retry_max_tokens": args.retry_max_tokens, "retried": retried,
        "parse_failures": int(failed.sum()), "parse_failure_rate": float(failed.mean()),
        "errors": sum("error" in r for r in responses.values()),
        "truncated": sum(r.get("finish_reason") == "length" for r in responses.values()),
        "median_latency_s": float(np.median(lat)) if lat else None,
        "median_completion_tokens": float(np.median(toks)) if toks else None,
    }
    reasoning = [r.get("reasoning_tokens") for r in responses.values() if r.get("reasoning_tokens") is not None]
    if reasoning:
        info["median_reasoning_tokens"] = float(np.median(reasoning))
    if args.price_in is not None and args.price_out is not None:
        tin = sum(r.get("prompt_tokens") or 0 for r in responses.values())
        tout = sum(r.get("completion_tokens") or 0 for r in responses.values())
        cost = tin / 1e6 * args.price_in + tout / 1e6 * args.price_out
        info |= {"input_tokens": tin, "output_tokens": tout, "cost_usd": round(cost, 4),
                 "cost_per_window_usd": round(cost / len(responses), 6)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    write_results(res, {run_name: tft}, out_dir)


if __name__ == "__main__":
    main()
