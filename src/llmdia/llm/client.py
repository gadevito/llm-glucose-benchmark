"""OpenAI-compatible chat client with an on-disk response cache.

Works with LM Studio (default, http://localhost:1234/v1), Ollama (http://localhost:11434/v1)
and the OpenAI API. Every response is appended to a JSONL cache keyed by window id and
prompt hash, so interrupted runs resume and re-scoring never calls the model again.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def prompt_hash(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()[:16]


API_KEY_FILE = Path.home() / ".config" / "llmdia" / "openai_api_key"


def read_api_key() -> str | None:
    """OPENAI_API_KEY, else the key file written by the user (never printed or logged)."""
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    if API_KEY_FILE.exists():
        return API_KEY_FILE.read_text().strip()
    return None


class ChatClient:
    def __init__(self, model: str, base_url: str = "http://localhost:1234/v1", api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 1024, seed: int = 0, timeout: float = 600,
                 extra_body: dict | None = None, openai_reasoning: bool = False):
        from openai import OpenAI

        self.model, self.temperature, self.max_tokens, self.seed = model, temperature, max_tokens, seed
        # OpenAI reasoning models take max_completion_tokens and only the default temperature.
        self.openai_reasoning = openai_reasoning
        # Server-specific options, e.g. {"chat_template_kwargs": {"enable_thinking": false}} for
        # Qwen3 on llama-server, or {"reasoning_effort": "low"} for gpt-oss.
        self.extra_body = extra_body or {}
        self.client = OpenAI(base_url=base_url, timeout=timeout,
                             api_key=api_key or read_api_key() or "not-needed")

    def chat(self, messages: list[dict[str, str]]) -> dict:
        start = time.perf_counter()
        if self.openai_reasoning:
            limits = {"max_completion_tokens": self.max_tokens}
        else:
            limits = {"max_tokens": self.max_tokens, "temperature": self.temperature}
        r = self.client.chat.completions.create(model=self.model, messages=messages, seed=self.seed,
                                                extra_body=self.extra_body or None, **limits)
        msg = r.choices[0].message
        details = getattr(r.usage, "completion_tokens_details", None)
        return {
            "response": msg.content or "",
            "reasoning": getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None),
            "finish_reason": r.choices[0].finish_reason,
            "prompt_tokens": getattr(r.usage, "prompt_tokens", None),
            "completion_tokens": getattr(r.usage, "completion_tokens", None),
            "reasoning_tokens": getattr(details, "reasoning_tokens", None),
            "latency_s": round(time.perf_counter() - start, 3),
        }


class ResponseCache:
    """Append-only JSONL: one line per (window id, prompt hash)."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.entries: dict[tuple[int, str], dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                e = json.loads(line)
                self.entries[(e["window"], e["prompt_hash"])] = e

    def get(self, window: int, h: str) -> dict | None:
        return self.entries.get((window, h))

    def put(self, entry: dict) -> None:
        with self._lock:
            self.entries[(entry["window"], entry["prompt_hash"])] = entry
            with self.path.open("a") as f:
                f.write(json.dumps(entry) + "\n")


def run_prompts(client: ChatClient, cache: ResponseCache,
                jobs: Iterable[tuple[int, list[dict[str, str]]]], workers: int = 1,
                progress: Callable[[int, int], None] | None = None) -> dict[int, dict]:
    """Responses for each (window id, messages) job, from cache when available."""
    jobs = list(jobs)
    out, todo = {}, []
    for window, messages in jobs:
        h = prompt_hash(messages)
        cached = cache.get(window, h)
        if cached is not None:
            out[window] = cached
        else:
            todo.append((window, h, messages))

    from openai import APIError

    def call(window: int, h: str, messages: list[dict[str, str]]) -> dict:
        for attempt in range(3):
            try:
                entry = {"window": window, "prompt_hash": h, "model": client.model, **client.chat(messages)}
                cache.put(entry)
                return entry
            except APIError as e:  # connection / server errors: retry, then record the failure
                if attempt == 2:
                    return {"window": window, "prompt_hash": h, "model": client.model,
                            "response": "", "error": repr(e)}
                time.sleep(2 * (attempt + 1))
        raise AssertionError("unreachable")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(call, *t) for t in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            entry = fut.result()
            out[entry["window"]] = entry
            if progress:
                progress(i, len(todo))
    return out
