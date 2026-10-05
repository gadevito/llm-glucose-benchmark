"""Run an OpenAI model on the LLM test set through the Batch API (50% cheaper).

The requests are exactly those of ``llmdia.llm.run`` (same prompt, same parameters); answers
are written into the same response cache, so scoring is then a normal ``llmdia.llm.run`` call
that finds every answer cached and calls nothing.

    uv run python -m llmdia.llm.openai_batch submit --model gpt-6-astra --max-cost-usd 20
    uv run python -m llmdia.llm.openai_batch status --model gpt-6-astra
    uv run python -m llmdia.llm.openai_batch collect --model gpt-6-astra
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from llmdia.experiment import PROCESSED, load_windows, protocol_sets
from llmdia.foundation import history
from llmdia.llm.client import ResponseCache, prompt_hash, read_api_key
from llmdia.llm.prompts import build_prompt
from llmdia.llm.run import LLM_RESULTS, slug

BATCH_PRICE_IN, BATCH_PRICE_OUT = 5.0, 25.0  # USD per 1M tokens, gpt-6-astra Batch (Oct 2026)
PILOT_OUTPUT_TOKENS = 49.6  # mean completion tokens per answer in the 20-window pilot


def jobs_for(args) -> tuple[str, list[tuple[int, list[dict]]]]:
    windows = load_windows()
    w = protocol_sets(windows, args.protocol)["test_llm"]
    cgm = pd.read_parquet(PROCESSED / "cgm.parquet")
    jobs = [(int(i), build_prompt(h, t, "cgm", None, answer="direct"))
            for i, h, t in zip(w.index, history(cgm, w, 8), w["t_last"])]
    name = f"{slug(args.model)}_cgm_ctx8_direct_effort-{args.reasoning_effort}"
    return name, jobs


def client():
    from openai import OpenAI

    key = read_api_key()
    if not key:
        sys.exit("No OpenAI API key: set OPENAI_API_KEY or write ~/.config/llmdia/openai_api_key")
    return OpenAI(api_key=key)


def submit(args) -> None:
    import tiktoken

    name, jobs = jobs_for(args)
    cache = ResponseCache(LLM_RESULTS / "cache" / f"{name}.jsonl")
    todo = [(i, m) for i, m in jobs if cache.get(i, prompt_hash(m)) is None]
    enc = tiktoken.get_encoding("o200k_base")
    tokens_in = sum(sum(len(enc.encode(x["content"])) + 4 for x in m) + 3 for _, m in todo)
    cost = tokens_in / 1e6 * BATCH_PRICE_IN + len(todo) * PILOT_OUTPUT_TOKENS / 1e6 * BATCH_PRICE_OUT
    print(f"{len(todo)} requests ({len(jobs) - len(todo)} already cached), ~{tokens_in:,} input tokens, "
          f"estimated cost ${cost:.2f} (cap ${args.max_cost_usd:.2f})")
    if cost > args.max_cost_usd:
        sys.exit("Estimated cost above the cap: nothing submitted.")
    if args.dry_run:
        return

    batch_dir = LLM_RESULTS / "batches"
    batch_dir.mkdir(parents=True, exist_ok=True)
    req_file = batch_dir / f"{name}_requests.jsonl"
    with req_file.open("w") as f:
        for i, m in todo:
            f.write(json.dumps({
                "custom_id": f"{i}:{prompt_hash(m)}", "method": "POST", "url": "/v1/chat/completions",
                "body": {"model": args.model, "messages": m, "reasoning_effort": args.reasoning_effort,
                         "max_completion_tokens": args.max_tokens, "seed": 0},
            }) + "\n")
    c = client()
    uploaded = c.files.create(file=req_file.open("rb"), purpose="batch")
    batch = c.batches.create(input_file_id=uploaded.id, endpoint="/v1/chat/completions",
                             completion_window="24h", metadata={"run": name})
    (batch_dir / f"{name}.json").write_text(json.dumps(
        {"batch_id": batch.id, "input_file_id": uploaded.id, "requests": len(todo),
         "estimated_cost_usd": round(cost, 2)}, indent=2))
    print(f"submitted batch {batch.id} ({len(todo)} requests)")


def batch_info(args) -> tuple[str, dict]:
    name, _ = jobs_for(args)
    return name, json.loads((LLM_RESULTS / "batches" / f"{name}.json").read_text())


def status(args) -> None:
    _, info = batch_info(args)
    b = client().batches.retrieve(info["batch_id"])
    print(f"{b.id}: {b.status}; completed {b.request_counts.completed}, failed {b.request_counts.failed}, "
          f"total {b.request_counts.total}")


def collect(args) -> None:
    name, info = batch_info(args)
    c = client()
    b = c.batches.retrieve(info["batch_id"])
    if b.status != "completed":
        sys.exit(f"batch is {b.status}, not completed yet")
    cache = ResponseCache(LLM_RESULTS / "cache" / f"{name}.jsonl")
    written = failed = 0
    for line in c.files.content(b.output_file_id).text.splitlines():
        rec = json.loads(line)
        window, h = rec["custom_id"].split(":")
        body = (rec.get("response") or {}).get("body") or {}
        if rec.get("error") or not body.get("choices"):
            failed += 1
            continue
        choice, usage = body["choices"][0], body.get("usage") or {}
        cache.put({"window": int(window), "prompt_hash": h, "model": args.model,
                   "response": choice["message"].get("content") or "",
                   "reasoning": None, "finish_reason": choice.get("finish_reason"),
                   "prompt_tokens": usage.get("prompt_tokens"),
                   "completion_tokens": usage.get("completion_tokens"),
                   "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   "latency_s": None, "batch_id": b.id})
        written += 1
    print(f"wrote {written} answers to the cache, {failed} failed requests")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["submit", "status", "collect"])
    p.add_argument("--model", required=True)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--protocol", choices=["subject", "temporal"], default="subject")
    p.add_argument("--max-cost-usd", type=float, default=20.0)
    p.add_argument("--dry-run", action="store_true", help="estimate the cost and stop")
    args = p.parse_args()
    {"submit": submit, "status": status, "collect": collect}[args.action](args)


if __name__ == "__main__":
    main()
