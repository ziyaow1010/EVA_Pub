#!/bin/bash
# One-time setup of the local VLM serving environment (vLLM) and the Qwen3-VL weights.
#SBATCH --job-name=spar_vlmsetup
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --account=angliece
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/beacon-homes/ziyaow/robot_agent/outputs/slurm/%x_%j.out
set -uo pipefail
CONDA=/beacon-projects/rnallm/software/miniconda3/bin/conda
ENV=/beacon-projects/rnallm/software/miniconda3/envs/spar_vlm
export HF_HOME=/beacon-projects/rnallm/spar_models/hf
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR=/tmp/pip-cache-$USER
if [ ! -x $ENV/bin/python ]; then $CONDA create -y -q -p $ENV python=3.11 pip; fi
$ENV/bin/python -m pip install -q --upgrade pip
$ENV/bin/python -m pip install -q vllm
$ENV/bin/python -c "import vllm, torch, transformers; print('VERSIONS vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
$ENV/bin/python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('${MODEL:-Qwen/Qwen3-VL-8B-Thinking}')
print('MODEL_DIR', p)"
du -sh $HF_HOME 2>/dev/null | tail -1
echo SETUP_DONE
