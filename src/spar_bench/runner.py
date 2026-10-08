"""Run one benchmark episode: build the LIBERO env, run SparAgent, evaluate with LIBERO's own predicate.

This harness is the only place that holds both the method-facing robot and the evaluator port.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, Optional

from spar import SparAgent, SparConfig
from spar.config import resolve_path
from spar.planning import make_planner
from spar.trace import EpisodeRecorder, code_version

log = logging.getLogger("spar_bench")


def load_annotations(cfg: SparConfig) -> Dict[str, Any]:
    f = cfg.agent.targeting.annotations_file
    if cfg.agent.targeting.source != "annotations" or not f:
        return {}
    return json.loads(resolve_path(f).read_text())


def episode_id(suite: str, task_id: int, init_state: int, seed: int) -> str:
    return f"{suite}_t{task_id:02d}_i{init_state:03d}_s{seed}"


def run_episode(cfg: SparConfig, task_id: int, init_state: int, seed: int, out_root: str,
                env_cache: Optional[Dict[str, Any]] = None, planner=None,
                annotations: Optional[Dict[str, Any]] = None, split: str = "dev") -> Dict[str, Any]:
    from spar_bench.libero import LiberoTaskSpec, OracleLocator, make_libero_environment

    t0 = time.monotonic()
    lc = cfg.benchmark.get("libero", {})
    spec = LiberoTaskSpec(suite=lc.get("suite", "libero_object"), task_id=task_id, init_state_id=init_state,
                          camera=lc.get("camera", "agentview"), image_size=lc.get("image_size", 256),
                          settle_steps=lc.get("settle_steps", 10), bddl_dir=lc.get("bddl_dir"),
                          init_dir=lc.get("init_dir"), max_steps=lc.get("max_steps"), benchmark=lc.get("benchmark"))
    key = f"{spec.suite}:{task_id}"
    oracle_needed = cfg.agent.targeting.source == "oracle"
    cache_key = (key, oracle_needed)
    if env_cache is not None and cache_key in env_cache:
        sim, robot, evaluator, oracle = env_cache[cache_key]
        sim.spec = spec
    else:
        if env_cache is not None:  # keep at most one simulator alive: each LIBERO env holds ~1-2 GB
            for k in list(env_cache):
                try:
                    env_cache[k][0].env.close()
                except Exception as e:
                    log.warning("closing env %s failed: %r", k, e)
                del env_cache[k]
        sim, robot, evaluator, oracle = make_libero_environment(spec, with_oracle_segmentation=oracle_needed)
        if env_cache is not None:
            env_cache[cache_key] = (sim, robot, evaluator, oracle)
    sim.reset(seed)
    setup_s = time.monotonic() - t0

    ep_id = episode_id(spec.suite, task_id, init_state, seed)
    recorder = EpisodeRecorder(os.path.join(out_root, ep_id))
    annotations = annotations if annotations is not None else load_annotations(cfg)
    prompts = annotations.get(f"{key}:{init_state}") if annotations else None
    planner = planner or make_planner(cfg.agent.planner)
    if cfg.open_agent.get("enabled"):
        from spar.open import OpenAgent
        agent = OpenAgent(cfg, robot, planner, recorder=recorder)
    else:
        agent = SparAgent(cfg, robot, planner=planner, locator=OracleLocator(oracle) if oracle_needed else None,
                          recorder=recorder)
    trace = agent.run(sim.instruction, task_id=key, prompts=prompts)

    # official success: LIBERO's own BDDL goal predicate on simulator state, read after the agent has finished
    # Two readings of the same predicate. `success` follows the standard LIBERO protocol (the goal held at some control
    # step within the budget, which is what published VLA numbers use); `success_final_state` is the stricter reading
    # (it still holds after the agent has finished and the arm is back at its start pose).
    final = evaluator.success()
    first = evaluator.first_success_step()
    ev = {"success": final or first is not None, "success_final_state": final, "first_success_step": first,
          "evaluator": "libero_bddl_check_success_any_step", **evaluator.task_info()}
    claimed = trace.get("claimed_success")
    rec: Dict[str, Any] = {
        "episode_id": ep_id, "method_id": cfg.method_id, "task_id": key, "task_name": sim.task_name,
        "instruction_raw": getattr(sim, "instruction_raw", None), "benchmark_variant": lc.get("variant", "libero"),
        "split": split, "seed": seed, "init_state_id": init_state, "config_hash": cfg.hash(),
        "config_path": cfg.source_path, "code": code_version(),
        "targeting_source": cfg.agent.targeting.source,
        "oracle_components": ["segmentation"] if oracle_needed else [],
        **trace,
        "evaluation": ev, "success": ev["success"],
        "failure_category": None if ev["success"] else (trace.get("failure_category") or "verification_error_or_unknown"),
        "verifier_vs_evaluator": None if claimed is None else (
            "agree" if claimed == ev["success"] else ("false_positive" if claimed else "false_negative")),
        "sim_steps": sim.steps, "step_budget": spec.max_steps, "budget_exhausted": robot.budget_exhausted(),
    }
    rec["timing_s"]["env_setup_excluded"] = setup_s
    rec["timing_s"]["episode_total"] = time.monotonic() - t0
    recorder.finish(rec)
    return rec
