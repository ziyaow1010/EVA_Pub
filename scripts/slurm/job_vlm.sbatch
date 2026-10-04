#!/bin/bash
# SPAR job with a locally served open VLM (vLLM, OpenAI-compatible API) on one GPU.
#   sbatch [--job-name=..] scripts/slurm/job_vlm.sbatch '<command run inside the LIBERO env; uses $SPAR_VLM_URL>'
# Environment overrides: SPAR_ROOT (checkout to run; default: the main checkout), VLM_MODEL, VLM_EXTRA_ARGS (extra
# vLLM server flags), VLM_ENV, HF_HOME. One-time setup of the serving environment: scripts/slurm/setup_vlm_env.sbatch.
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --account=angliece
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/beacon-homes/ziyaow/robot_agent/outputs/slurm/%x_%j.out
ROOT=${SPAR_ROOT:-/beacon-homes/ziyaow/robot_agent}
VLM_ENV=${VLM_ENV:-/beacon-projects/rnallm/software/miniconda3/envs/spar_vlm}
VLM_MODEL=${VLM_MODEL:-Qwen/Qwen3-VL-8B-Thinking}
export HF_HOME=${HF_HOME:-/beacon-projects/rnallm/spar_models/hf}
PORT=$($VLM_ENV/bin/python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")
LOG=/beacon-homes/ziyaow/robot_agent/outputs/slurm/vllm_${SLURM_JOB_ID}.log
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1) port=$PORT model=$VLM_MODEL start=$(date -Is)"
# start the model server BEFORE loading the LIBERO environment (its library paths must not leak into vLLM)
# VLLM_USE_FLASHINFER_SAMPLER=0: the FlashInfer sampler compiles a CUDA kernel at start-up and needs nvcc, which the nodes lack
HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 VLLM_USE_FLASHINFER_SAMPLER=0 $VLM_ENV/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$VLM_MODEL" --host 127.0.0.1 --port $PORT --max-model-len ${VLM_MAX_LEN:-16384} \
  --limit-mm-per-prompt '{"image": 12}' --gpu-memory-utilization 0.90 ${VLM_EXTRA_ARGS:-} > $LOG 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 180); do
  if curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$PORT/health 2>/dev/null | grep -q 200; then echo "vllm ready after $((i*5))s"; break; fi
  if ! kill -0 $SERVER 2>/dev/null; then echo "VLLM SERVER DIED"; tail -30 $LOG; exit 2; fi
  sleep 5
done
curl -s http://127.0.0.1:$PORT/health -o /dev/null -w 'health=%{http_code}\n'
export SPAR_VLM_URL=http://127.0.0.1:$PORT/v1
cd $ROOT && source $ROOT/scripts/libero_env.sh
bash -c "$*" 2>&1 | grep --line-buffered -vE "MESA-EGL|pci id for fd|Warning\]|robosuite WARNING|gymnasium|Gym has been|^See the migration|EGLError|egl_context|binding_utils|OpenGL/error|Exception ignored|_errorClass|baseOperation|cArguments|_opaque|result = 0|^\)|^\s*\),?$|err = EGL"
echo "end=$(date -Is) status=${PIPESTATUS[0]}"
