# Project Context: Ollama CPP Distributed Benchmark (8b Q8 Focus)

## Project Overview
This workspace is dedicated to benchmarking the performance of **Llama 3 8b (Q8 quantization)** using Ollama Cpp in distributed mode on Runpod. The goal is to measure the impact of distributed inference (tensor parallelism) on a relatively small model by comparing a single consumer-grade GPU against a dual-GPU setup, ensuring both have ample VRAM for massive context.

## Directory Structure
- **AGENTS.md**: The central document outlining project goals, constraints, and progress tracking.
- **GEMINI.md**: This context file.
- **PLAN.md**: Detailed execution plan and checklist.

## Key Objectives
1.  **Model Focus**: Llama 3 8b (Q8).
2.  **Hardware Baseline**: Single RTX 3090/4090 (24GB VRAM).
3.  **Hardware Comparison**: Dual RTX 3090/4090 (48GB VRAM).
4.  **Benchmarking**: Measure TTFT (Time To First Token), Tokens/Sec, and Latency.
5.  **Analysis**: Quantify the "distribution penalty" (latency overhead) vs. any potential throughput gains for small models.

## Workflow & Conventions
- **Context Maintenance**: Update `AGENTS.md` at the conclusion of every change or milestone.
- **Environment**: Runpod (Linux/Docker).
- **Tools**: Ollama, `llama.cpp`, Python (Runpod SDK, Paramiko).
- **Automation**: `controller.py` handles the full lifecycle (Provision -> Benchmark -> Destroy).
