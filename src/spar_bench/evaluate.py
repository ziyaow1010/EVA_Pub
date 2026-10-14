"""Multi-suite evaluation driver: `spar eval`.

One command runs a list of LIBERO suites x tasks x initial states with the standard step budget of each suite, one
config for the method, and writes every episode to <out>/<suite>/<episode_id>/. It is built for long runs on a
rate-limited model account:

- resumable: an episode whose episode.json exists and is not an infrastructure failure is skipped;
- ordered initial-state-major (all suites and tasks for the first initial state, then the next), so a partial run
  is balanced across suites and can be extended later by adding initial states;
- a model call that failed for infrastructure reasons is never a method failure: the episode is moved to
  <out>/_infra/ and redone; a session limit ends the process with exit code 75 and writes <out>/_wait_until.json
  (epoch seconds) for the caller (scripts/slurm/eval_chain.sh) to wait for the reset and resubmit;
- shardable (`--shard i/k`) to run several jobs side by side.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from spar import SparConfig
from spar.config import resolve_path
from spar.planning import make_planner
from spar_bench.runner import episode_id, run_episode

log = logging.getLogger("spar_bench.eval")

# control steps after settling, as in the standard LIBERO evaluation
STANDARD_BUDGET = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
# LIBERO-PRO (Zhou et al., 2025) perturbed suites, named <suite>_<perturbation> as in its dataset: swap = initial
# positions, task = another goal in the same scene, lan = reworded instruction, object = appearance
PRO_PERTURBATIONS = ("swap", "task", "lan", "object")
PRO_DATA = "third_party/LIBERO-PRO-data"
# LIBERO-plus (Fei et al., 2025): <suite>_plus = the perturbed tasks its fork registers under <suite>; one trial per
# task (initial state 0). Needs its fork of the `libero` package: source scripts/libero_plus_env.sh.
PLUS_SUFFIX = "_plus"
EXIT_WAIT = 75  # EX_TEMPFAIL: stopped on a session limit, run again after _wait_until.json


def parse_ids(text: str) -> List[int]:
    """'0-9' -> 0..9, '3,5,8' -> [3, 5, 8], '0-2,7' -> [0, 1, 2, 7]."""
    ids: List[int] = []
    for part in str(text).split(","):
        a, _, b = part.strip().partition("-")
        ids += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return ids


def config_for_suite(base: str, suite: str) -> SparConfig:
    """The base experiment config with the suite and its standard step budget filled in."""
    base_suite, _, pert = suite.rpartition("_")
    pro = base_suite in STANDARD_BUDGET and pert in PRO_PERTURBATIONS
    plus = base_suite in STANDARD_BUDGET and "_" + pert == PLUS_SUFFIX
    if suite not in STANDARD_BUDGET and not pro and not plus:
        raise ValueError(f"unknown suite {suite!r}; choose from {sorted(STANDARD_BUDGET)}, or one of those with "
                         f"a LIBERO-PRO perturbation suffix {PRO_PERTURBATIONS} or {PLUS_SUFFIX!r} (LIBERO-plus)")
    p = resolve_path(base)
    d = yaml.safe_load(p.read_text()) or {}
    d["robot"] = yaml.safe_load(resolve_path(d.pop("robot_config")).read_text())
    d["skills"] = yaml.safe_load(resolve_path(d.pop("skills_config")).read_text())
    d["source_path"] = str(p)
    lib = d.setdefault("benchmark", {}).setdefault("libero", {})
    lib["suite"], lib["max_steps"] = suite, STANDARD_BUDGET[base_suite if pro or plus else suite]
    if plus:
        lib["variant"], lib["benchmark"] = "libero_plus", base_suite
    if pro:  # same step budget as the suite it perturbs
        lib["variant"] = "libero_pro"
        lib["bddl_dir"], lib["init_dir"] = f"{PRO_DATA}/bddl_files/{suite}", f"{PRO_DATA}/init_files/{suite}"
    return SparConfig.from_dict(d, where=f"{p} [{suite}]")


def suite_task_count(suite: str) -> int:
    """Tasks in a suite: 10, except LIBERO-plus (a few thousand perturbed tasks per suite, read from its fork)."""
    if not suite.endswith(PLUS_SUFFIX):
        return 10
    from libero.libero.benchmark import libero_task_map
    n = len(libero_task_map[suite[:-len(PLUS_SUFFIX)]])
    if n <= 10:
        raise RuntimeError("the imported `libero` is not the LIBERO-plus fork: source scripts/libero_plus_env.sh")
    return n


def episode_plan(suites: Sequence[str], tasks, init_states: Sequence[int]) -> List[Dict[str, Any]]:
    """Initial-state-major order; the seed equals the initial state (as in `spar run`). tasks: a list of ids used for
    every suite, None for every task of each suite, or a mapping suite -> ids (a subset file)."""
    if isinstance(tasks, dict):
        per = {s: list(tasks[s]) for s in suites}
    else:
        per = {s: (list(range(suite_task_count(s))) if tasks is None else tasks) for s in suites}
    return [{"suite": s, "task_id": t, "init_state": i, "seed": i} for i in init_states for s in suites for t in per[s]]


def session_wait_epoch(error: str, now: Optional[float] = None) -> Optional[float]:
    """Epoch seconds of the next reset named in a 'session limit · resets 10:40pm (America/New_York)' or a
    'weekly limit · resets Oct 13, 1pm (America/New_York)' message."""
    m = re.search(r"resets\s+(?:([A-Z][a-z]{2}\s+\d{1,2}),?\s+)?(\d{1,2})(?::(\d{2}))?\s*([ap]m)\s*\(([^)]+)\)",
                  error or "", re.I)
    if not m:
        return None
    day, hh, mm, ap, tz = m.group(1), int(m.group(2)), m.group(3) or "00", m.group(4).lower(), m.group(5)
    now = time.time() if now is None else now
    try:
        when = f"{day} {hh}:{mm}{ap}" if day else f"{hh}:{mm}{ap}"
        out = subprocess.run(["date", "-d", when, "+%s"], env={"TZ": tz, "PATH": "/usr/bin:/bin"},
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        t = float(out)
    except Exception:
        return None
    return t + 86400 if t <= now else t


def infra_error(rec: Dict[str, Any]) -> Optional[str]:
    """The first model-call error of an episode that ended as an infrastructure failure, else None."""
    if rec.get("failure_category") != "infrastructure_failure":
        return None
    errs = [c.get("error") for c in (rec.get("usage", {}).get("calls") or []) if c.get("error")]
    return errs[0] if errs else rec.get("failure_detail") or "infrastructure failure"


def _done(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text()).get("failure_category") != "infrastructure_failure"
    except Exception:
        return False


def remaining(plan: Sequence[Dict[str, Any]], out: Path) -> List[Dict[str, Any]]:
    return [e for e in plan if not _done(out / e["suite"] / episode_id(e["suite"], e["task_id"], e["init_state"],
                                                                         e["seed"]) / "episode.json")]


def run_eval(config: str, suites: Sequence[str], tasks, init_states: Sequence[int], out: str,
             shard: Tuple[int, int] = (0, 1), retries: int = 2, status_only: bool = False,
             episodes: Optional[List[Dict[str, Any]]] = None) -> int:
    out_dir = resolve_path(out)
    if not status_only:
        (out_dir / "_wait_until.json").unlink(missing_ok=True)
    plan = episodes if episodes is not None else episode_plan(suites, tasks, init_states)
    todo = remaining(plan, out_dir)
    if status_only:
        print(len(todo))
        return 0
    i0, k = shard
    # shards split the PLAN, not what is left: jobs that start at different times still get disjoint episodes
    mine = remaining([e for n, e in enumerate(plan) if n % k == i0], out_dir)
    log.info("%d episodes planned, %d remaining, %d in shard %d/%d", len(plan), len(todo), len(mine), i0, k)
    cfgs: Dict[str, SparConfig] = {}
    planner = None
    cache: Dict[Any, Any] = {}
    for n, e in enumerate(mine):
        suite = e["suite"]
        cfg = cfgs.setdefault(suite, config_for_suite(config, suite))
        planner = planner or make_planner(cfg.agent.planner)
        ep_id = episode_id(suite, e["task_id"], e["init_state"], e["seed"])
        for attempt in range(retries + 1):
            try:
                rec = run_episode(cfg, e["task_id"], e["init_state"], e["seed"], str(out_dir / suite),
                                  env_cache=cache, planner=planner, split=f"eval:{suite}")
            except Exception as ex:  # simulator or harness failure: record and move on
                log.exception("episode %s crashed", ep_id)
                (out_dir / "_infra").mkdir(parents=True, exist_ok=True)
                (out_dir / "_infra" / f"{ep_id}_crash_{int(time.time())}.json").write_text(
                    json.dumps({"episode": e, "error": repr(ex)}))
                break
            err = infra_error(rec)
            if err is None:
                ev = rec["evaluation"]
                print(f"[{n + 1}/{len(mine)}] {ep_id} success={rec['success']} final={ev.get('success_final_state')} "
                      f"claimed={rec.get('claimed_success')} calls={rec['usage'].get('agent_calls')} "
                      f"wall={rec['timing_s']['episode_total']:.0f}s", flush=True)
                break
            # the model call failed: set the attempt aside so that a resume redoes it
            (out_dir / "_infra").mkdir(parents=True, exist_ok=True)
            dst = out_dir / "_infra" / f"{ep_id}_{int(time.time())}"
            shutil.move(str(out_dir / suite / ep_id), str(dst))
            wake = session_wait_epoch(err)
            print(f"[{n + 1}/{len(mine)}] {ep_id} INFRA: {err[:120]}", flush=True)
            if wake is not None:
                (out_dir / "_wait_until.json").write_text(json.dumps({"resume_after_epoch": wake + 120, "error": err}))
                return EXIT_WAIT
            if attempt < retries:
                time.sleep(30)
    print(f"shard done; remaining overall: {len(remaining(plan, out_dir))}", flush=True)
    return 0
