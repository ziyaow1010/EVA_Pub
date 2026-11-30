#!/bin/bash
# Serve Qwen3.5-9B as SPAR's planner with vLLM (OpenAI-compatible API), with the server settings of our measured runs.
#
#   scripts/serve_qwen35_9b.sh [MODEL] [PORT]
#     MODEL  local weights directory or Hugging Face id (default Qwen/Qwen3.5-9B)
#     PORT   default 8000
#   then, where SPAR runs:  export SPAR_VLM_URL=http://127.0.0.1:<PORT>/v1
#
# Environment: VLLM (the vllm executable, default `vllm` on PATH), HOST (default 127.0.0.1), GPU_MEM (fraction of the
# GPU's memory for vLLM, default 0.47 as in our runs, which leaves room for the simulator on the same GPU; raise it
# on a dedicated GPU; the weights alone take about 19 GB), VLLM_EXTRA_ARGS (more vLLM flags).
#
# Why these flags:
#   --served-model-name Qwen3.5-9B   must equal agent.planner.model of configs/experiments/qwen35_9b_tier*.yaml
#   enable_thinking false            the planner expects one JSON answer without a reasoning phase
#   --max-model-len 16384            image + prompt + a reply of up to max_tokens (8192)
#   --limit-mm-per-prompt image 4    the numbered_selection add-on sends two images in one request
#   VLLM_USE_FLASHINFER_SAMPLER=0    the FlashInfer sampler compiles a CUDA kernel at start-up and needs nvcc
set -euo pipefail
MODEL=${1:-Qwen/Qwen3.5-9B}
PORT=${2:-8000}
exec env VLLM_USE_FLASHINFER_SAMPLER=0 "${VLLM:-vllm}" serve "$MODEL" --host "${HOST:-127.0.0.1}" --port "$PORT" \
  --served-model-name Qwen3.5-9B --max-model-len 16384 --gpu-memory-utilization "${GPU_MEM:-0.47}" \
  --max-num-seqs 16 --default-chat-template-kwargs '{"enable_thinking": false}' \
  --limit-mm-per-prompt '{"image": 4}' ${VLLM_EXTRA_ARGS:-}
