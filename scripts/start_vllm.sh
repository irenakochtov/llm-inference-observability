#!/usr/bin/env bash
#
# Local small chat-model vLLM server for development.

set -euo pipefail

MODEL="Qwen/Qwen2.5-0.5B-Instruct"

exec uv run python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.40 \
    --max-num-seqs 8 \
    --enforce-eager
