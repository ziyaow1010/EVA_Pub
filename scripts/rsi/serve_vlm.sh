#!/usr/bin/env bash
# Serve an open VLM (OpenAI-compatible, vLLM) for the real-cell agent: the Qwen3.5-9B by default, or CaPtain-4B (any
# Qwen3.5-based model), with the settings of the coevo simulation runs: thinking off unless a request asks for it (the
# planner says so explicitly; the review after each RSI round asks for it), 32k context. --reasoning-parser keeps the
# reasoning out of the answer text.
#   MODEL=/path/to/Qwen3.5-9B PORT=8301 GPU=0 bash scripts/rsi/serve_vlm.sh
#   MODEL=/path/to/CaPtain-4B NAME=captain-4b PORT=8302 GPU=0 UTIL=0.35 bash scripts/rsi/serve_vlm.sh
#   ... bash scripts/rsi/serve_vlm.sh --quantization fp8      # further arguments go to vllm serve (e.g. on a Jetson)
# By default the server listens on 127.0.0.1 only: the robot host reaches it through an SSH tunnel,
#   ssh -N -L 8301:127.0.0.1:8301 -L 8302:127.0.0.1:8302 <user>@<gpu-host>
# and uses SPAR_VLM_URL=http://127.0.0.1:8301/v1 (CAPTAIN_URL=http://127.0.0.1:8302/v1). HOST=0.0.0.0 listens on the
# network instead; then set API_KEY here and SPAR_VLM_KEY to the same value on the robot host.
set -euo pipefail
MODEL=${MODEL:?set MODEL to the weights directory}
NAME=${NAME:-Qwen3.5-9B}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8301}
GPU=${GPU:-0}
UTIL=${UTIL:-0.85}
# flashinfer's sampler is compiled on first use and that build fails on some hosts (coevo 11-02); PyTorch's is fine
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
KEY=()
[ -n "${API_KEY:-}" ] && KEY=(--api-key "$API_KEY")
CUDA_VISIBLE_DEVICES=$GPU exec vllm serve "$MODEL" --served-model-name "$NAME" --host "$HOST" --port "$PORT" \
  --max-model-len 32768 --gpu-memory-utilization "$UTIL" --max-num-seqs 16 \
  --default-chat-template-kwargs '{"enable_thinking": false}' --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": 8}' "${KEY[@]}" "$@"
