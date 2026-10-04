#!/bin/bash
# Generic SPAR job: sbatch [--job-name=..] scripts/slurm/job.sbatch <command inside the LIBERO env...>
# CPU-only (Mesa software rendering); the scavenger QOS does not use the normal job priority.
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --account=angliece
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --chdir=/beacon-homes/ziyaow/robot_agent
#SBATCH --output=/beacon-homes/ziyaow/robot_agent/outputs/slurm/%x_%j.out
source /beacon-homes/ziyaow/robot_agent/scripts/libero_env.sh
mkdir -p /tmp/cc_$USER/agent_io
echo "host=$(hostname) start=$(date -Is) cmd=$*"
bash -c "$*" 2>&1 | grep -vE "MESA-EGL|pci id for fd|Warning\]|robosuite WARNING|gymnasium|Gym has been|^See the migration|EGLError|egl_context|binding_utils|OpenGL/error|Exception ignored|_errorClass|baseOperation|cArguments|_opaque|result = 0|^\)|^\s*\),?$|err = EGL"
echo "end=$(date -Is) status=${PIPESTATUS[0]}"
