#!/bin/bash
set -euo pipefail

mkdir -p results log

run_benchmark() {
  local gpu_count="$1"
  local ts
  ts="$(date +%Y%m%d-%H%M%S)"
  local out_file="results/benchmark-${ts}-gpu${gpu_count}.txt"
  local log_file="log/benchmark-${ts}-gpu${gpu_count}.log"

  echo "Starting benchmark for ${gpu_count} GPU(s)..."
  python3 -m src.controller --gpus "${gpu_count}" >"${out_file}" 2>"${log_file}"
  echo "Completed benchmark for ${gpu_count} GPU(s). Output: ${out_file}"
}

run_benchmark 2 &
run_benchmark 4 &

wait
echo "All parallel benchmarks complete."
