import time
import json
import requests
import argparse
import sys
from typing import List, Dict, Any, Optional, TypedDict

# Configuration
OLLAMA_URL: str = "http://localhost:11434"

class RunResult(TypedDict):
    ttft_ms: float
    tps: float
    eval_count: int
    prompt_eval_count: int

class BenchmarkResult(TypedDict):
    avg_tps: float
    avg_ttft: float
    runs: List[RunResult]

def wait_for_service(url: str = OLLAMA_URL, timeout: int = 60) -> bool:
    print(f"Waiting for Ollama service at {url}...")
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            requests.get(url)
            print("Ollama is ready.")
            return True
        except requests.exceptions.ConnectionError:
            time.sleep(2)

    print("Ollama failed to start within timeout.")
    return False


def benchmark(model_name: str, prompt: str, num_runs: int = 3, url: str = OLLAMA_URL) -> Optional[BenchmarkResult]:
    generate_url = f"{url}/api/generate"
    data: Dict[str, Any] = {
        "model": model_name,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": 512,  # Fixed output length for consistency
            "temperature": 0.0,  # Deterministic
        },
    }

    print(f"--- Benchmarking {model_name} ---")
    print(f"Prompt length: {len(prompt)} chars")

    results: List[RunResult] = []

    for i in range(num_runs + 1):
        is_warmup = i == 0
        run_type = "WARMUP" if is_warmup else f"RUN {i}"
        print(f"[{run_type}] Starting...")

        start_time = time.time()
        first_token_time = None
        
        try:
            with requests.post(generate_url, json=data, stream=True) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line:
                        body = json.loads(line)
                        if not first_token_time:
                            first_token_time = time.time()

                        if body.get("done"):
                            # Ollama returns accurate stats in the final response
                            prompt_eval_duration_ns = body.get(
                                "prompt_eval_duration", 0
                            )
                            eval_count = body.get("eval_count", 0)
                            eval_duration_ns = body.get("eval_duration", 0)
                            prompt_eval_count = body.get("prompt_eval_count", 0)

                            # Convert to useful units
                            ttft_ms = (
                                (prompt_eval_duration_ns / 1_000_000)
                                if prompt_eval_duration_ns
                                else 0.0
                            )
                            tps = (
                                (eval_count / (eval_duration_ns / 1_000_000_000))
                                if eval_duration_ns
                                else 0.0
                            )

                            if not is_warmup:
                                result: RunResult = {
                                    "ttft_ms": float(ttft_ms),
                                    "tps": float(tps),
                                    "eval_count": int(eval_count),
                                    "prompt_eval_count": int(prompt_eval_count),
                                }
                                results.append(result)
                                print(
                                    f"  -> TTFT: {ttft_ms:.2f} ms | Speed: {tps:.2f} t/s"
                                )

        except Exception as e:
            print(f"Error: {e}")
            continue

    if results:
        avg_tps = sum(r["tps"] for r in results) / len(results)
        avg_ttft = sum(r["ttft_ms"] for r in results) / len(results)
        print(f"\n>>> FINAL RESULTS ({num_runs} runs) <<<")
        print(f"Avg Tokens/Sec: {avg_tps:.2f}")
        print(f"Avg TTFT:       {avg_ttft:.2f} ms")
        final_result: BenchmarkResult = {
            "avg_tps": avg_tps,
            "avg_ttft": avg_ttft,
            "runs": results
        }
        return final_result
    else:
        print("\nNo successful runs.")
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", type=str, default="llama3", help="Model name to benchmark"
    )
    args = parser.parse_args()

    # Create a dummy prompt of reasonable length
    dummy_prompt = "Explain the theory of relativity in simple terms. " * 250

    if not wait_for_service():
        sys.exit(1)

    benchmark(args.model, dummy_prompt)


if __name__ == "__main__":
    main()