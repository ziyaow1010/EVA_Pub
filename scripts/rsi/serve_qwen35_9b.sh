#!/usr/bin/env bash
# Serve Qwen3.5-9B (OpenAI-compatible, vLLM) for the real-cell agent, with the settings of the coevo simulation runs:
# thinking off unless a request asks for it (the planner says so explicitly; the review after each RSI round asks for
# it), 32k context. --reasoning-parser keeps the reasoning out of the answer text.
#   MODEL=/path/to/Qwen3.5-9B PORT=8301 GPU=0 bash scripts/rsi/serve_qwen35_9b.sh
#   then, on the robot host: export SPAR_VLM_URL=http://<this host>:8301/v1
set -euo pipefail
MODEL=${MODEL:?set MODEL to the Qwen3.5-9B weights directory}
PORT=${PORT:-8301}
GPU=${GPU:-0}
UTIL=${UTIL:-0.85}
CUDA_VISIBLE_DEVICES=$GPU exec vllm serve "$MODEL" --served-model-name Qwen3.5-9B --host 0.0.0.0 --port "$PORT" \
  --max-model-len 32768 --gpu-memory-utilization "$UTIL" --max-num-seqs 16 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": 8}'
