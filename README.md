# RunPod Ollama CPP Benchmarks

This repo provisions RunPod GPU instances and benchmarks Ollama CPP in distributed mode.

## Prereqs
- Python 3.10+
- RunPod account + API key
- SSH key available locally (default: `~/.ssh/id_ed25519`)

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file (or export env vars) with:
```bash
RUNPOD_API_KEY=your_key_here
# Required for automatic pod creation:
RUNPOD_TEMPLATE_ID=runpod/pytorch:2.1.0-py3.10-cuda12.1.0-devel-ubuntu22.04
# Optional overrides:
# RUNPOD_GPU_TYPE_ID=GPU-xxxxxxxx
# RUNPOD_GPU_NAME="NVIDIA GeForce RTX 3090"
# RUNPOD_MODEL=llama3:70b-instruct-q8_0
```

## Run a single benchmark
```bash
python3 -m src.controller --gpus 1 --model llama3:70b-instruct-q8_0
```

The default model is `llama3:70b-instruct-q8_0` unless overridden by `RUNPOD_MODEL`.

## Dry run (no pod created)
```bash
python3 -m src.controller --gpus 1 --dry-run
```

## Manual mode (existing pod)
```bash
python3 -m src.controller --ssh-ip 1.2.3.4 --ssh-port 10022
```
Add `--skip-setup` to reuse an already-prepared pod.

## Parallel benchmarks (1/2/4 GPUs)
```bash
bash scripts/run_parallel_benchmarks.sh --gpus 1,2,4 --model llama3:8b-instruct-q8_0
```
You can also use env vars:
```bash
GPU_COUNTS=1,2 OLLAMA_MODEL_TAG=llama3:70b-instruct-q8_0 \
  bash scripts/run_parallel_benchmarks.sh
```

Outputs are saved under `results/` and logs under `log/`.
Result filenames include GPU model tags for easier comparison.

## Logs and progress
- Logs from `/var/log/ollama.log` are downloaded to `results/` by default; opt out with `--no-download-logs`.
- Stream remote logs during a run with `--follow-logs`.
- Print full pod details while waiting for RUNNING with `--pod-debug`.

## Metrics collected
- `ttft_ms`: prompt evaluation time from Ollama stats (milliseconds).
- `tps`: tokens per second from Ollama `eval_count` and `eval_duration`.
- `eval_count`: number of generated tokens reported by Ollama.
- `prompt_eval_count`: number of prompt tokens reported by Ollama.
- `avg_tps`, `avg_ttft`: averages over non-warmup runs.
- Hook metrics (if you attach hooks): `wall_clock_ms`, `ttft_wall_ms`, `http_status`.

## Tests
```bash
python3 -m unittest
```
