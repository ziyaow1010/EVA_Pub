"""Run a manifest of episodes in a randomised (seeded) order.

python -m robot_agent.run_suite --manifest benchmarks/splits/dev_libero_object.json --out outputs/runs/dev
"""
from __future__ import annotations

import argparse
import json
import random
import time
import traceback
from pathlib import Path

from robot_agent.config import REPO_ROOT, load_experiment
from robot_agent.run_episode import run_episode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="outputs/runs/dev")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    mp = Path(a.manifest)
    man = json.loads((mp if mp.is_absolute() else REPO_ROOT / mp).read_text())
    cfg = load_experiment(man["config"])
    cfg["split"] = man["split"]
    eps = list(man["episodes"])
    random.Random(man.get("order_seed", 0)).shuffle(eps)
    eps = eps[: a.limit] if a.limit else eps
    cache = {}
    n_ok = 0
    for i, e in enumerate(eps):
        t = time.monotonic()
        try:
            rec = run_episode(cfg, e["task_id"], e["init_state"], e["seed"], a.out, env_cache=cache)
            n_ok += bool(rec["success"])
            print(f"[{i + 1}/{len(eps)}] {rec['episode_id']} success={rec['success']} "
                  f"failure={rec['failure_category']} wall={time.monotonic() - t:.1f}s", flush=True)
        except Exception as ex:  # infrastructure failures are logged, never silently counted as success
            out = Path(a.out) / f"infra_failure_{e['task_id']}_{e['init_state']}_{e['seed']}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"episode": e, "error": repr(ex), "traceback": traceback.format_exc(),
                                       "success": False, "failure_category": "infrastructure_failure",
                                       "method_id": cfg["method_id"]}, indent=2))
            print(f"[{i + 1}/{len(eps)}] INFRA FAILURE {e}: {ex!r}", flush=True)
    print(f"done: {n_ok}/{len(eps)} successes (official evaluator)")


if __name__ == "__main__":
    main()
