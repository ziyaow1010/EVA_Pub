"""Run a manifest of episodes in a seeded random order, with resume support.

A manifest is JSON: {"split": ..., "config": <experiment yaml>, "order_seed": 0,
                     "episodes": [{"task_id": t, "init_state": i, "seed": s}, ...]}
"""
from __future__ import annotations

import json
import logging
import random
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

from spar import SparConfig
from spar.config import REPO_ROOT
from spar.planning import make_planner
from spar_bench.runner import load_annotations, run_episode

log = logging.getLogger("spar_bench.suite")


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def run_suite(manifest: str, out: str, config: Optional[str] = None, limit: Optional[int] = None,
              resume: bool = True, task_ids=None) -> Dict[str, Any]:
    man = json.loads(_abs(manifest).read_text())
    cfg = SparConfig.from_yaml(config or man["config"])
    eps = [e for e in man["episodes"] if task_ids is None or e["task_id"] in set(task_ids)]
    # Seeded random order, grouped by task so one simulator serves consecutive episodes (bounded memory).
    rng = random.Random(man.get("order_seed", 0))
    rng.shuffle(eps)
    task_order = list(dict.fromkeys(e["task_id"] for e in eps))
    eps = [e for t in task_order for e in eps if e["task_id"] == t]
    eps = eps[:limit] if limit else eps
    out_dir = _abs(out)
    planner = make_planner(cfg.agent.planner)
    annotations = load_annotations(cfg)
    cache: Dict[Any, Any] = {}
    n_ok = n_done = 0
    for i, e in enumerate(eps):
        suite_name = cfg.benchmark.get("libero", {}).get("suite", "libero_object")
        ep_id = f"{suite_name}_t{e['task_id']:02d}_i{e['init_state']:03d}_s{e['seed']}"
        existing = out_dir / ep_id / "episode.json"
        if resume and existing.exists():
            rec = json.loads(existing.read_text())
            n_ok += bool(rec.get("success"))
            n_done += 1
            log.info("[%d/%d] %s already done (success=%s), skipping", i + 1, len(eps), ep_id, rec.get("success"))
            continue
        t = time.monotonic()
        try:
            rec = run_episode(cfg, e["task_id"], e["init_state"], e["seed"], str(out_dir), env_cache=cache,
                              planner=planner, annotations=annotations, split=man.get("split", "dev"))
            n_ok += bool(rec["success"])
            n_done += 1
            print(f"[{i + 1}/{len(eps)}] {rec['episode_id']} success={rec['success']} "
                  f"failure={rec['failure_category']} wall={time.monotonic() - t:.1f}s", flush=True)
        except Exception as ex:  # infrastructure failures are recorded, never counted as success
            f = out_dir / f"infra_failure_{e['task_id']}_{e['init_state']}_{e['seed']}.json"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps({"episode": e, "error": repr(ex), "traceback": traceback.format_exc(),
                                     "success": False, "failure_category": "infrastructure_failure",
                                     "method_id": cfg.method_id}, indent=2))
            print(f"[{i + 1}/{len(eps)}] INFRA FAILURE {e}: {ex!r}", flush=True)
    print(f"done: {n_ok}/{len(eps)} successes (official evaluator); {n_done} episodes completed", flush=True)
    return {"successes": n_ok, "episodes": len(eps), "completed": n_done}
