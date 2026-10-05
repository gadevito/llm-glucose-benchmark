"""LoRA fine-tuning of a small LLM on the CGM forecasting examples (runs on the DGX Spark).

Standalone: needs only transformers, peft, trl, datasets (see spark/README.md). Follows NVIDIA's
DGX Spark "pytorch-fine-tune" playbook (same container, HF Transformers + PEFT + TRL, LoRA in bf16).
Prompts are rendered with the model's own chat template and thinking disabled, exactly
as at inference (vLLM with enable_thinking=false); the loss covers only the answer.
The adapter is merged into the base model and saved as a plain checkpoint that vLLM
serves like any other model.

    python train_lora.py --model Qwen/Qwen3.5-2B --train data/train_5000.jsonl \
        --val data/val.jsonl --out /models/ft/qwen3.5-2b-ft5k --epochs 2
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.metadata
import json
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer


def render(tok, rows: list[dict]) -> list[dict]:
    """Text prompt/completion pairs in the model's chat format, thinking disabled."""
    out = []
    for r in rows:
        prompt = tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        full = tok.apply_chat_template(r["prompt"] + r["completion"], tokenize=False,
                                       enable_thinking=False)
        answer = r["completion"][0]["content"]
        if full.startswith(prompt):
            completion = full[len(prompt):]
        else:  # templates that rewrite the assistant turn in history: answer + end of turn
            completion = answer + full[full.rindex(answer) + len(answer):]
        out.append({"prompt": prompt, "completion": completion})
    return out


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


class Throughput(TrainerCallback):
    """Prints training tokens per second, the number used to plan the runs."""

    def __init__(self, tokens_per_example: float):
        self.tpe, self.start = tokens_per_example, None

    def on_train_begin(self, args, state, control, **kw):
        self.start = time.time()

    def on_log(self, args, state, control, logs=None, **kw):
        if self.start and state.global_step:
            seen = state.global_step * args.per_device_train_batch_size * args.gradient_accumulation_steps
            print(f"[throughput] step {state.global_step}: {seen * self.tpe / (time.time() - self.start):,.0f} tokens/s")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max-steps", type=int, default=-1, help="smoke test: stop after N steps")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    versions = {}
    for m in ("torch", "transformers", "peft", "trl", "datasets", "flash-linear-attention"):
        try:
            versions[m] = importlib.metadata.version(m)
        except importlib.metadata.PackageNotFoundError:
            versions[m] = None
    print("versions:", versions)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:  # as in NVIDIA's DGX Spark LoRA playbook
        tok.pad_token = tok.eos_token
    train, val = render(tok, load(args.train)), render(tok, load(args.val))
    print("=== example as the model sees it ===\n" + train[0]["prompt"] + train[0]["completion"] + "\n===")
    tpe = sum(len(tok(r["prompt"] + r["completion"]).input_ids) for r in train[:200]) / min(200, len(train))
    print(f"{len(train)} train / {len(val)} val examples, ~{tpe:.0f} tokens each")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    options = {
        "output_dir": args.out + "_checkpoints", "num_train_epochs": args.epochs,
        "max_steps": args.max_steps, "per_device_train_batch_size": args.batch,
        "per_device_eval_batch_size": args.batch, "learning_rate": args.lr,
        "lr_scheduler_type": "cosine", "bf16": True, "logging_steps": 10, "eval_strategy": "steps",
        "eval_steps": 50, "save_strategy": "no", "completion_only_loss": True, "max_length": 512,
        "seed": args.seed, "report_to": "none",
    }
    fields = {f.name for f in dataclasses.fields(SFTConfig)}
    # Transformers 5 dropped warmup_ratio: warmup_steps < 1 is read as a fraction of the run.
    options["warmup_ratio" if "warmup_ratio" in fields else "warmup_steps"] = 0.05
    unknown = sorted(set(options) - fields)
    if unknown:
        raise SystemExit(f"SFTConfig does not accept {unknown}: check the trl/transformers versions")
    config = SFTConfig(**options)
    # "all-linear" rather than NVIDIA's q/k/v/o/gate/up/down list: Qwen3.5's hybrid (linear-attention)
    # layers use other projection names and would otherwise get no adapter.
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=config, train_dataset=Dataset.from_list(train),
                         eval_dataset=Dataset.from_list(val), processing_class=tok, peft_config=lora,
                         callbacks=[Throughput(tpe)])
    start = time.time()
    trainer.train()
    minutes = (time.time() - start) / 60
    metrics = trainer.evaluate()

    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    info = {"model": args.model, "train": args.train, "n_train": len(train), "epochs": args.epochs,
            "max_steps": args.max_steps, "lr": args.lr, "rank": args.rank, "batch": args.batch, "seed": args.seed,
            "train_minutes": round(minutes, 2), "eval_loss": metrics.get("eval_loss"),
            "tokens_per_example": round(tpe, 1), "versions": versions}
    Path(args.out, "finetune_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
