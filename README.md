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
# Optional overrides:
# RUNPOD_GPU_TYPE_ID=GPU-xxxxxxxx
# RUNPOD_GPU_NAME="NVIDIA GeForce RTX 3090"
```

## Run a single benchmark
```bash
python3 -m src.controller --gpus 1
```

## Dry run (no pod created)
```bash
python3 -m src.controller --gpus 1 --dry-run
```

## Manual mode (existing pod)
```bash
python3 -m src.controller --ssh-ip 1.2.3.4 --ssh-port 10022
```

## Parallel benchmarks (1/2/4 GPUs)
```bash
bash scripts/run_parallel_benchmarks.sh
```

Outputs are saved under `results/` and logs under `log/`.

## Tests
```bash
python3 -m unittest
```
