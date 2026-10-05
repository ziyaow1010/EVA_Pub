"""Run SPAR on a ManiSkill3 task and score it with the task's own success flag.

    # a maniskill3-spatial-benchmark task YAML (instruction = its task_description)
    python examples/maniskill/run_episode.py --task examples/maniskill/tasks/put_red_cube_on_tray.yml \
        --config examples/maniskill/configs/spar_maniskill_claude_code.yaml --seeds 0-9 --out outputs/maniskill/demo

    # any registered ManiSkill env id (no language in the env, so give the instruction)
    python examples/maniskill/run_episode.py --env-id StackCube-v1 --instruction "put the red cube on the green cube" \
        --config ... --seeds 0-4 --out ...

One directory per episode (episode.json, observations, overlays, events), plus summary.jsonl in --out. Episodes
that already have an episode.json are skipped (resume). Like spar_bench/runner.py, this harness is the only place
that holds both the method-facing robot and the evaluator; `info` from env.step never reaches the agent.

--gt-prompts PICK PLACE is a pipeline check without model calls: the 2D target prompts are projected from the
simulator's object meshes (privileged, like the LIBERO oracle ablation). Never report it as the method.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)

from backend import _pose_T, make_maniskill_environment  # noqa: E402
from sb_tasks import DEFAULT_SB_ROOT, load_task  # noqa: E402
from spar import SparAgent, SparConfig  # noqa: E402
from spar.geometry import apply_T, invert_T, project  # noqa: E402
from spar.planning import make_planner  # noqa: E402
from spar.trace import EpisodeRecorder, code_version  # noqa: E402


def seed_list(s: str):
    out = []
    for part in s.split(","):
        a, b = part.split("-") if "-" in part else (part, part)
        out += list(range(int(a), int(b) + 1))
    return out


def gt_prompts(sim, robot, pick: str, place: str):
    """ORACLE: prompts from the simulator's object meshes projected into the side camera."""
    u = sim.unwrapped
    objs = getattr(u, "_objects", {})
    cam = robot.observe().cameras["side"]
    Tcb = invert_T(cam.T_base_camera)
    Tbw = robot.T_base_world()
    out = {}
    for slot, name in (("pick", pick), ("place", place)):
        actor = objs.get(name) or getattr(u, name)
        v = apply_T(Tbw, np.asarray(actor.get_first_collision_mesh(to_world_frame=True).vertices))
        top = v[v[:, 2] > v[:, 2].max() - 0.005].mean(0)  # centre of the top face
        out[slot] = project(apply_T(Tcb, top[None]), cam.rgb_intrinsics)[0].tolist()
        if slot == "place":
            px = project(apply_T(Tcb, v), cam.rgb_intrinsics)
            out["place_bbox"] = [*(px.min(0) - 2).tolist(), *(px.max(0) + 2).tolist()]
    return out


def cost_metrics(trace, sim, wall_s):
    """Token, money and time accounting for one episode, from the planner's per-call usage records."""
    calls = trace.get("usage", {}).get("calls", [])
    tot = lambda k: sum(float(c.get(k) or 0) for c in calls)  # noqa: E731
    model_s = tot("latency_s")
    return {"model_calls": len(calls), "tokens_in": int(tot("tokens_in")), "tokens_out": int(tot("tokens_out")),
            "tokens_cache_read": int(tot("tokens_cache_read")), "tokens_cache_write": int(tot("tokens_cache_write")),
            "tokens_in_uncached": int(tot("tokens_in_uncached")), "tokens_thinking": int(tot("tokens_thinking")),
            "cost_usd": round(tot("cost_usd"), 4), "model_latency_s": round(model_s, 1),
            "model_latency_per_call_s": [round(float(c.get("latency_s") or 0), 1) for c in calls],
            "control_steps": sim.steps - sim.start_step, "step_budget": sim.budget,
            "sim_time_s": round((sim.steps - sim.start_step) * sim.control_period_s, 2),
            "wall_s": round(wall_s, 1), "wall_non_model_s": round(wall_s - model_s, 1),
            "served_models": sorted({m for c in calls for m in (c.get("served_models") or {})})}


def run_one(cfg, task, sim, robot, evaluator, planner, seed, out_root, gt=None, video=False):
    t0 = time.monotonic()
    sim.reset(seed)
    setup_s = time.monotonic() - t0
    ep_id = f"{task.label}_s{seed}"
    rec = EpisodeRecorder(os.path.join(out_root, ep_id))
    vid = None
    if video:  # harness-side recording: env frames plus a card after every model call
        from video import EpisodeVideo
        vid = EpisodeVideo(os.path.join(out_root, ep_id, "episode.mp4"), f"{task.label} seed {seed}: {task.instruction}"[:120],
                           fps=int(round(1 / sim.control_period_s)))
        sim.video = vid
        vid.frame(sim.raw_obs, sim.side_camera, sim.wrist_camera, 0, sim.budget)  # the scene the agent first sees
        if hasattr(planner, "_ask"):
            ask = type(planner)._ask.__get__(planner)

            def recorded_ask(system, images, text, schema):
                data, usage = ask(system, images, text, schema)
                vid.card(usage, data, "call")
                return data, usage
            planner._ask = recorded_ask
    prompts = gt_prompts(sim, robot, *gt) if gt else None
    if cfg.open_agent.get("enabled"):
        from spar.open import OpenAgent
        agent = OpenAgent(cfg, robot, planner, recorder=rec)
    else:
        agent = SparAgent(cfg, robot, planner=planner, recorder=rec)
    try:
        trace = agent.run(task.instruction, task_id=task.label, prompts=prompts)
    finally:
        if vid is not None:
            planner.__dict__.pop("_ask", None)
            sim.video = None
            vid.close()
    # official result: the task's own success flag, read after the agent has finished
    ev = {"success": evaluator.success(), "success_once": evaluator.success_once(),
          "evaluator": "maniskill_info_success", "grader_details": evaluator.details()}
    claimed = trace.get("claimed_success")
    r = {"episode_id": ep_id, "method_id": cfg.method_id, "env_id": task.env_id, "instruction": task.instruction,
         "seed": seed, "config_hash": cfg.hash(), "config_path": cfg.source_path, "code": code_version(),
         "targeting_source": "oracle_gt_prompts" if gt else cfg.agent.targeting.source, **trace,
         "evaluation": ev, "success": ev["success"],
         "failure_category": None if ev["success"] else (trace.get("failure_category") or "verification_error_or_unknown"),
         "verifier_vs_evaluator": None if claimed is None else (
             "agree" if claimed == ev["success"] else ("false_positive" if claimed else "false_negative")),
         "sim_steps": sim.steps, "step_budget": sim.budget, "budget_exhausted": robot.budget_exhausted()}
    r["timing_s"]["env_setup_excluded"] = setup_s
    r["timing_s"]["episode_total"] = time.monotonic() - t0
    r["metrics"] = cost_metrics(trace, sim, time.monotonic() - t0 - setup_s)
    if vid is not None:
        r["video"] = "episode.mp4"
    rec.finish(r)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", help="maniskill3-spatial-benchmark task YAML")
    ap.add_argument("--env-id", help="registered ManiSkill env id (with --instruction)")
    ap.add_argument("--instruction")
    ap.add_argument("--sb-root", default=DEFAULT_SB_ROOT)
    ap.add_argument("--config", required=True, help="SPAR experiment config")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=None, help="control-step budget (default: config, then task)")
    ap.add_argument("--camera-px", type=int, default=None)
    ap.add_argument("--gt-prompts", nargs=2, metavar=("PICK", "PLACE"), default=None)
    ap.add_argument("--video", action="store_true", help="write episode.mp4 (side | wrist, model-call cards)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    out = os.path.abspath(a.out)
    cfg = SparConfig.from_yaml(os.path.abspath(a.config))  # resolve before load_task changes directory
    mc = cfg.benchmark.get("maniskill", {})
    task = load_task(a.task, a.env_id, a.instruction, a.sb_root)
    max_steps = a.max_steps or mc.get("max_steps") or task.max_episode_steps
    sim, robot, evaluator = make_maniskill_environment(
        task.env_id, max_steps=max_steps, side_camera=mc.get("side_camera", "base_camera"),
        wrist_camera=mc.get("wrist_camera", "hand_camera"), camera_px=a.camera_px or mc.get("camera_px"),
        settle_steps=mc.get("settle_steps", 10))
    planner = make_planner(cfg.agent.planner)
    os.makedirs(out, exist_ok=True)
    seeds = seed_list(a.seeds)
    n_ok = 0
    for i, seed in enumerate(seeds):
        done = os.path.join(out, f"{task.label}_s{seed}", "episode.json")
        if os.path.exists(done):
            n_ok += bool(json.load(open(done)).get("success"))
            continue
        try:
            r = run_one(cfg, task, sim, robot, evaluator, planner, seed, out, a.gt_prompts, a.video)
        except Exception as e:  # infrastructure failures are recorded, never counted as success
            r = {"episode_id": f"{task.label}_s{seed}", "seed": seed, "success": False,
                 "failure_category": "infrastructure_failure", "error": repr(e), "traceback": traceback.format_exc()}
        n_ok += bool(r["success"])
        with open(os.path.join(out, "summary.jsonl"), "a") as f:
            f.write(json.dumps(dict({k: r.get(k) for k in ("episode_id", "seed", "success", "failure_category",
                                                           "claimed_success", "sim_steps", "n_attempts")},
                                    **(r.get("metrics") or {}))) + "\n")
        print(f"[{i + 1}/{len(seeds)}] {r['episode_id']} success={r['success']} "
              f"failure={r.get('failure_category')} steps={r.get('sim_steps')} "
              f"model_calls={r.get('usage', {}).get('agent_calls')}", flush=True)
    print(f"done: {n_ok}/{len(seeds)} successes (task success flag at the end of the episode)", flush=True)
    sim.env.close()


if __name__ == "__main__":
    main()
