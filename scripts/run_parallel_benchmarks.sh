#!/bin/bash
set -euo pipefail

mkdir -p results log

MODEL_TAG="${OLLAMA_MODEL_TAG:-llama3:70b-instruct-q8_0}"
GPU_COUNTS="${GPU_COUNTS:-1,2}"
FOLLOW_LOGS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL_TAG="${2:-}"
      shift 2
      ;;
    --gpus)
      GPU_COUNTS="${2:-}"
      shift 2
      ;;
    --follow-logs)
      FOLLOW_LOGS=1
      shift 1
      ;;
    *)
      echo "Usage: $0 [--model <ollama_model_tag>] [--gpus <comma_separated_counts>] [--follow-logs]"
      exit 1
      ;;
  esac
done

if [[ -z "${MODEL_TAG}" ]]; then
  echo "Error: model tag cannot be empty."
  exit 1
fi
if [[ -z "${GPU_COUNTS}" ]]; then
  echo "Error: GPU counts cannot be empty."
  exit 1
fi

sanitize() {
  echo "$1" | tr -cd '[:alnum:]-_'
}

run_benchmark() {
  local gpu_count="$1"
  local ts
  local safe_model
  ts="$(date +%Y%m%d-%H%M%S)"
  safe_model="$(sanitize "${MODEL_TAG}")"
  local out_file="results/benchmark-${ts}-gpu${gpu_count}-${safe_model}.txt"
  local log_file="log/benchmark-${ts}-gpu${gpu_count}-${safe_model}.log"

  echo "Starting benchmark for ${gpu_count} GPU(s) with model ${MODEL_TAG}..."
  local follow_args=()
  if [[ "${FOLLOW_LOGS}" -eq 1 ]]; then
    follow_args=(--follow-logs)
  fi
  python3 -m src.controller --gpus "${gpu_count}" --model "${MODEL_TAG}" "${follow_args[@]}" >"${out_file}" 2>"${log_file}"
  echo "Completed benchmark for ${gpu_count} GPU(s). Output: ${out_file}"
}

IFS=',' read -r -a gpu_list <<< "${GPU_COUNTS}"
for gpu_count in "${gpu_list[@]}"; do
  if [[ -z "${gpu_count}" ]]; then
    continue
  fi
  run_benchmark "${gpu_count}" &
done

wait
echo "All parallel benchmarks complete."
