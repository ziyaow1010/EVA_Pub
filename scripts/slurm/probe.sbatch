#!/bin/bash
#SBATCH --job-name=spar_probe
#SBATCH --partition=scavenger
#SBATCH --qos=scavenger
#SBATCH --account=angliece
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --chdir=/beacon-homes/ziyaow/robot_agent
#SBATCH --output=/beacon-homes/ziyaow/robot_agent/outputs/slurm/probe_%j.out
source /beacon-homes/ziyaow/robot_agent/scripts/libero_env.sh
echo "host=$(hostname) py=$LIBERO_PY exists=$([ -x $LIBERO_PY ] && echo yes || echo no)"
timeout 500 $LIBERO_PY -m spar_bench.cli run --config configs/experiments/libero_object_annotations.yaml --task-id 0 --init-state 0 --out /beacon-homes/ziyaow/robot_agent/outputs/runs/slurm_probe 2>&1 | grep -vE "Warning|WARNING|gymnasium|Gym " | tail -25
