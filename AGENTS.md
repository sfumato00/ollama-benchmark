# Benchmark Ollama CPP Distributed performance

## Goal

Run LLM (8b, 70b, 120b, Q8 quantization) on Ollama Cpp using distributed mode.

- Deploy on a single Runpod Pod with 1 or multiple GPUs.
- Using consumer grade GPUs (Nvidia RTX).
- Measure performance metrics (e.g. token/sec, gpu utilization).
- Compare the performance to vs running on single GPU.
- When selecting the GPU, minimize the cost.
- Document the performance and costs.

## Context Maintenance

- Document in `AGENTS.md` every time a change is concluded.

## Progress Log

### 2026-01-12

- Initialized `GEMINI.md` with project context.
- Created `PLAN.md` with a 4-phase benchmarking strategy.
- Calculated high-level VRAM requirements for target models.
- **Phase 1 Complete**:
  - Created `setup_runpod.sh` for environment provisioning.
  - Created `benchmark.py` for standardized performance metrics.
  - Refined scope to 8b Q8 on Single vs Dual GPUs.
    - Created `controller.py` for IaC automation of the experiment lifecycle.
    - Created `README.md` with usage instructions.
    - **Bug Fix**: Updated `setup_runpod.sh` to use `nohup` for `ollama serve`, preventing it from dying when the setup SSH session closes.
    - Created `requirements.txt` for dependency management.
    - **Validation**: Created `test_controller.py` and verified the automation logic with mocked Runpod/SSH responses.
    - **Bug Fix**: Fixed `controller.py` to correctly extract `publicIp` from nested `runtime['ports']` metadata when top-level field is missing.
    - **Refactoring**: Modularized `benchmark.py` and `controller.py` to support systematic unit testing.
    - **Validation**: Created `test_benchmark.py` and `run_tests.sh`, establishing a full unit test suite for the project.
    - **E2E Testing**: Created `e2e_test.py` for full integration testing against live Runpod infrastructure (opt-in via `RUN_E2E=true`).
    - **Restructuring**: Reorganized project into `src`, `tests`, and `scripts` directories to follow Python best practices.
    - **Manual Strategy**: Created `MANUAL_GUIDE.md` and added `--ssh-ip`/`--ssh-port` support to `controller.py` for manual/hybrid pod orchestration.
    - **Stability**: Added timeout mechanism to pod polling in `controller.py` to prevent infinite loops on stuck pods.
    - **Bug Fix**: Resolve RunPod GPU type IDs via `runpod.get_gpus()` with an override env var to prevent invalid GPU selections.
    - **Bug Fix**: Stream SSH stdout/stderr while waiting for remote completion to avoid deadlocks on large outputs.
    - Added `--dry-run` to `controller.py` to resolve and print GPU selection without creating a pod.
    - Added unit tests for SSH connection retry/success paths in `controller.py`.
    - **Bug Fix**: Allow SSH agent/known keys fallback when the configured key path is missing.
    - Added `scripts/run_parallel_benchmarks.sh` to run GPU 1/2/4 benchmarks in parallel and log outputs.
    - Added `.gitignore` for local env, caches, logs, and results.
    - Added `README.md` with setup and run instructions.
  
