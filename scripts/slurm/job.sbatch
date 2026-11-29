#!/bin/bash
# Generic SPAR job: sbatch [--job-name=..] scripts/slurm/job.sbatch <command inside the LIBERO env...>
# CPU-only (Mesa software rendering); the scavenger QOS does not use the normal job priority.
# Runs the code of the checkout in $SPAR_ROOT (default: the main checkout); logs always go to the main checkout.
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --account=angliece
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --output=/beacon-homes/ziyaow/robot_agent/outputs/slurm/%x_%j.out
ROOT=${SPAR_ROOT:-/beacon-homes/ziyaow/robot_agent}
# SPAR_ENV_SCRIPT=libero_plus_env.sh runs on the LIBERO-plus fork
cd $ROOT && source $ROOT/scripts/${SPAR_ENV_SCRIPT:-libero_env.sh}
mkdir -p /tmp/cc_$USER/agent_io
# robosuite always logs to /tmp/robosuite.log; a copy owned by another user on the node makes every episode fail
if [ -e /tmp/robosuite.log ] && [ ! -w /tmp/robosuite.log ]; then echo "host=$(hostname): /tmp/robosuite.log not writable, exiting"; exit 75; fi
echo "host=$(hostname) start=$(date -Is) cmd=$*"
bash -c "$*" 2>&1 | grep --line-buffered -vE "MESA-EGL|pci id for fd|Warning\]|robosuite WARNING|gymnasium|Gym has been|^See the migration|EGLError|egl_context|binding_utils|OpenGL/error|Exception ignored|_errorClass|baseOperation|cArguments|_opaque|result = 0|^\)|^\s*\),?$|err = EGL"
echo "end=$(date -Is) status=${PIPESTATUS[0]}"
