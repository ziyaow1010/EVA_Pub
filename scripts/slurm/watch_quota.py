"""Watch a run directory for episodes whose planner call failed for infrastructure reasons (CLI usage limit,
timeout, non-JSON output). Those are not method failures: move them aside so `spar suite` re-runs them on resume.

    python3 scripts/slurm/watch_quota.py outputs/runs/heldout_object_v1          # report and quarantine
Exit code 3 if any infrastructure failure was found (callers cancel the remaining jobs).
"""
import glob
import json
import os
import shutil
import sys

run = sys.argv[1].rstrip("/")
bad = []
for f in glob.glob(os.path.join(run, "*", "episode.json")):
    try:
        r = json.load(open(f))
    except Exception:
        continue
    calls = r.get("usage", {}).get("calls") or [{}]
    errs = [c.get("error") for c in calls if c.get("error")]
    if r.get("plan", {}).get("status") == "error" or errs:
        bad.append((os.path.dirname(f), (errs or [r.get("plan", {}).get("rationale", "")])[0]))
if bad:
    q = run + "_infra_quarantine"
    os.makedirs(q, exist_ok=True)
    for d, e in bad:
        dst = os.path.join(q, os.path.basename(d))
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.move(d, dst)
        print(f"INFRA {os.path.basename(d)}: {str(e)[:200]}")
    sys.exit(3)
n = len(glob.glob(os.path.join(run, "*", "episode.json")))
print(f"ok {n} episodes, no planner infrastructure failures")
