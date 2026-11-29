#!/bin/bash
# Run `spar eval` to completion on a rate-limited model account.
#   scripts/slurm/eval_chain.sh <out_dir> <shards> [spar eval args except --out/--shard...]
# Submits <shards> SLURM jobs, waits for them, and while episodes remain: after a session limit waits for the reset
# (spar eval writes <out>/_wait_until.json), then resubmits. Resumable; stops when nothing is left, or when two rounds
# in a row finish no episode. Progress goes to <out>/STATUS.txt. Never poll from the chat: run it in the background.
OUT=$1; K=$2; shift 2
ROOT=${SPAR_ROOT:-/beacon-homes/ziyaow/robot_agent}
mkdir -p $OUT
PY="$ROOT/scripts/${SPAR_ENV_SCRIPT:-libero_env.sh}"
status(){ (source $PY >/dev/null 2>&1; cd $ROOT && PYTHONPATH=$ROOT/src $LIBERO_PY -m spar_bench.cli eval --status --out $OUT "$@" 2>/dev/null | tail -1); }
log(){ echo "$(date -Is) $*" >> $OUT/STATUS.txt 2>/dev/null || echo "$(date -Is) $*" >&2; }
last=-1; stuck=0
while true; do
  left=$(status "$@")
  # the login node's automount of the output disk drops out now and then: wait for it instead of counting a round
  if ! [[ "$left" =~ ^[0-9]+$ ]]; then log "status unavailable (output disk?), retrying in 5 min"; sleep 300; continue; fi
  log "remaining=$left"
  [ "$left" = "0" ] && { log complete; break; }
  if [ "$left" = "$last" ]; then stuck=$((stuck+1)); else stuck=0; fi
  [ $stuck -ge 2 ] && { log "stuck: no progress in two rounds"; exit 3; }
  last=$left
  jobs=""
  for ((i=0;i<K;i++)); do
    jobs="$jobs $(SPAR_ROOT=$ROOT sbatch --parsable ${SPAR_SBATCH_ARGS:-} --job-name=eval_$(basename $OUT)_$i $ROOT/scripts/slurm/job.sbatch \
      "\$LIBERO_PY -m spar_bench.cli eval --out $OUT --shard $i/$K $*")"
  done
  for j in $jobs; do while [ -n "$(squeue -h -j $j 2>/dev/null)" ]; do sleep 60; done; done
  if [ -f $OUT/_wait_until.json ]; then
    t=$(python3 -c "import json;print(int(json.load(open('$OUT/_wait_until.json'))['resume_after_epoch']))" 2>/dev/null || echo 0)
    now=$(date +%s)
    if [ $t -gt $now ]; then log "session limit: waiting $((t-now))s for the reset"; sleep $((t-now)); fi
  fi
done
