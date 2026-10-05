# Fine-tuning on the DGX Spark

LoRA fine-tuning with Hugging Face Transformers + PEFT + TRL in NVIDIA's PyTorch container
(`nvcr.io/nvidia/pytorch:25.11-py3`), following NVIDIA's DGX Spark playbook
[pytorch-fine-tune](https://github.com/NVIDIA/dgx-spark-playbooks/tree/main/nvidia/pytorch-fine-tune)
(same container, same `pip install`, LoRA in bf16). Differences: chat-format prompt/completion data with
loss on the answer only, LoRA on all linear layers (Qwen3.5's hybrid layers), no `torch.compile` in the
first test.
The adapter is merged into the model, which vLLM then serves like any other model.

Paths assume the models folder used by the vLLM container (`/home/user/llmdia/models`)
and a work folder `/home/user/llmdia/ft`.

## 1. Data (on the Mac)

```bash
uv run python -m llmdia.llm.finetune_data --sizes 1000 5000 20000 --val 500
scp -r data/finetune spark/train_lora.py user@spark-host:/home/user/llmdia/ft/
```

## 2. Training (on the Spark)

Smoke test (Qwen3.5-0.8B, 50 steps, a few minutes): checks the chat format printed at the start,
the loss going down and the tokens/s.

```bash
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /home/user/llmdia/models:/root/.cache/vllm -v /home/user/llmdia/ft:/ft \
  -e HF_HOME=/root/.cache/vllm -e HF_HUB_OFFLINE=1 nvcr.io/nvidia/pytorch:25.11-py3 \
  bash -c "pip install -q transformers==5.18.0 peft==0.21.2 trl==1.14.1 datasets==5.0.1 bitsandbytes flash-linear-attention \
    && pip uninstall -y -q torchao && python /ft/train_lora.py \
    --model Qwen/Qwen3.5-0.8B --train /ft/finetune/train_1000.jsonl --val /ft/finetune/val.jsonl \
    --out /root/.cache/vllm/ft/qwen3.5-0.8b-smoke --max-steps 50"
```

Full run: same command with `--model Qwen/Qwen3.5-2B --train /ft/finetune/train_5000.jsonl
--out /root/.cache/vllm/ft/qwen3.5-2b-ft5k --epochs 2` (no `--max-steps`).

`flash-linear-attention` gives Qwen3.5's linear-attention layers their GPU kernels: ~1.8x faster
(~2,400 vs ~1,340 tokens/s on Qwen3.5-0.8B, same loss); the first steps are slow while its kernels compile.
`causal_conv1d` would help further but must be compiled, so it is left out.

Versions are pinned to the ones of the first working run. `torchao` is removed because the container ships
0.14, which PEFT 0.21 refuses (it is only used for quantised training, not needed here).

If it fails with out-of-memory well below 128 GB, flush the buffer cache (DGX Spark unified memory,
from the NVIDIA playbook) and retry:

```bash
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
```

Watch the temperature in a second terminal:

```bash
nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu --format=csv -l 10
```

## 3. Evaluation

Serve the merged model with vLLM (one container at a time on port 8000):

```bash
docker run -d --name vllm-bench --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /home/user/llmdia/models:/root/.cache/vllm -e HF_HOME=/root/.cache/vllm -e HF_HUB_OFFLINE=1 \
  -p 8000:8000 vllm/vllm-openai:v0.28.0 /root/.cache/vllm/ft/qwen3.5-2b-ft5k \
  --served-model-name qwen3.5-2b-ft5k --host 0.0.0.0 --max-model-len 8192 --gpu-memory-utilization 0.8 \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

then, on the Mac, the usual run on the fixed test set:

```bash
uv run python -m llmdia.llm.run --model qwen3.5-2b-ft5k --base-url http://spark-host:8000/v1 \
  --workers 32 --no-think --answer direct
```
