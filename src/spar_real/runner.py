"""Run the agent on the real cell, and take diagnostic snapshots of what it would see."""
from __future__ import annotations

import datetime
import logging
import os
from typing import Any, Callable, Dict, Optional

import numpy as np

from spar import SparAgent, SparConfig
from spar.geometry import apply_T, invert_T, project
from spar.perception.scene import estimate_table_z
from spar.planning import make_planner
from spar.trace import EpisodeRecorder, code_version
from spar_real.approval import PlanNotApproved
from spar_real.cell import build_backend, side_view_dir_xy
from spar_real.planner import FastClaudeCodePlanner

log = logging.getLogger("spar_real")


def operator_gate(mode: str, ask: Callable[[str], bool]) -> Optional[Callable]:
    """Motion gate for the backend. mode: "none" | "first" (ask before the first arm move, with its target) |
    "step" (ask before every arm move and gripper action)."""
    if mode == "none":
        return None
    moves = {"n": 0}

    def gate(kind: str, T) -> bool:
        if mode == "first" and (T is None or moves["n"] > 0):
            return True
        moves["n"] += T is not None
        where = "" if T is None else f" to TCP xyz {np.round(T[:3, 3], 3).tolist()} m"
        return ask(f"{kind}{where}?")
    return gate


def real_planner(pc, fast: bool = True):
    """The planner for the cell: the Claude Code CLI with the image in the message (`spar_real.planner`) unless
    `fast` is off; every other kind as configured."""
    if fast and pc.kind == "claude_code":
        return FastClaudeCodePlanner(pc.cli_path, pc.model, pc.local_work_dir, pc.timeout_s, effort=pc.effort)
    return make_planner(pc)


def prepare(cfg: SparConfig, dry_run: bool):
    """Backend for an episode, with the perception settings that depend on the calibration filled in."""
    backend, cal = build_backend(cfg, calibrated=True)
    cfg.perception.view_dir_xy = side_view_dir_xy(backend)
    if dry_run:  # perceive, plan and compile once; nothing moves, so nothing that needs motion is attempted
        cfg.agent.active_perception.mode = "off"
        cfg.agent.recovery.relocate_obstacle = False
        cfg.agent.closed_loop.max_attempts = 1
        if cfg.open_agent.get("enabled"):  # the open agent: plan the first round, then stop before executing it
            cfg.open_agent["max_rounds"] = 0
    return backend, cal


def run_instruction(cfg: SparConfig, instruction: str, out_root: str = "outputs/real", dry_run: bool = False,
                    gate: str = "first", ask: Optional[Callable[[str], bool]] = None,
                    fast_planner: bool = True, one_pass: bool = False, skill: Optional[str] = None,
                    record: bool = False, tag: str = "", plan_gate=None) -> Dict[str, Any]:
    """Execute one instruction on the real robot (or, with dry_run, everything except the motion).

    Returns the episode record (also written to <out_root>/<timestamp>/episode.json). There is no evaluator:
    `claimed_success` is the agent's own verdict from its cameras.

    record: both cameras as video and a timeline of model calls, captures and arm commands next to the episode
    (`spar_real.record`), and a row in <out_root>/index.csv under `tag` (default: the instruction).

    plan_gate: a `spar_real.approval.PlanGate`. Motion then stays disabled until a plan has been approved (the arm is
    not even enabled before), every program is shown before it runs, and `gate` is not used.
    """
    rec_ep = None
    if record:
        from spar_real.record import EpisodeRecording
        ep_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_dry" if dry_run else "")
        rec_ep = EpisodeRecording(os.path.join(out_root, ep_id))
        with rec_ep.tl.span("setup", "connect_arm_and_cameras"):
            backend, cal = prepare(cfg, dry_run)
    else:
        backend, cal = prepare(cfg, dry_run)
        ep_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ("_dry" if dry_run else "")
    recorder = EpisodeRecorder(os.path.join(out_root, ep_id))
    timing = None
    try:
        if rec_ep is not None:
            rec_ep.attach_backend(backend)
        if plan_gate is not None:
            backend.plan_gate = plan_gate
        elif not dry_run:
            backend.motion_gate = operator_gate(gate, ask or (lambda q: True))
            if rec_ep is not None:
                with rec_ep.tl.span("setup", "enable_motion"):
                    backend.enable_motion()
            else:
                backend.enable_motion()
        planner = real_planner(cfg.agent.planner, fast_planner)
        # the one task-specific skill kept; everything else is the open agent with the real cell's knowledge
        if skill == "parcels":
            from spar_real.parcels import ParcelAgent
            agent = ParcelAgent(cfg, backend, planner=planner, recorder=recorder)
            agent.one_pass = one_pass  # --one-pass: one look, every parcel in one program, no looking again
        elif one_pass:
            from spar_real.onepass import OnePassAgent
            agent = OnePassAgent(cfg, backend, planner=planner, recorder=recorder)
        elif cfg.open_agent.get("enabled"):
            from spar_real.open_real import RealOpenAgent
            agent = RealOpenAgent(cfg, backend, planner, recorder=recorder)
        else:
            agent = SparAgent(cfg, backend, planner=planner, recorder=recorder)
        if rec_ep is not None:
            rec_ep.attach_agent(agent)
            with rec_ep.tl.span("agent", "agent_run"):
                trace = agent.run(instruction, task_id="real")
        else:
            trace = agent.run(instruction, task_id="real")
    except PlanNotApproved as e:
        trace = {"claimed_success": None, "failure_category": "not_approved", "failure_detail": str(e)}
    except KeyboardInterrupt:
        if plan_gate is not None:
            plan_gate.stopping = True
        if plan_gate is None or plan_gate.approved_any:  # else nothing was enabled: no command to a shared arm
            backend.stop("interrupted")
        raise
    finally:
        fault = backend.fault
        if rec_ep is not None:
            timing = rec_ep.finish()  # the camera threads stop before the cameras close
        backend.close()
    rec = {"episode_id": ep_id, "method_id": cfg.method_id, "instruction": instruction, "dry_run": dry_run,
           "config_hash": cfg.hash(), "config_path": cfg.source_path, "code": code_version(),
           "calibration_id": cal["calibration_id"], "backend_fault": fault, "one_pass": one_pass, "skill": skill, **trace}
    if timing is not None:
        rec["recording"] = timing
    rec["episode_json"] = recorder.finish(rec)
    if rec_ep is not None:
        from spar_real.record import append_index, next_trial
        tag_ = tag or instruction
        claimed = rec.get("claimed_success")
        append_index(out_root, dict(timing, episode_id=ep_id, tag=tag_, trial=next_trial(out_root, tag_),
                                    instruction=instruction, config=cfg.source_path,
                                    calibration_id=cal["calibration_id"], backend_fault=fault or "",
                                    agent_claimed="" if claimed is None else int(bool(claimed)),
                                    dir=os.path.join(out_root, ep_id)))
    return rec


def summarize(rec: Dict[str, Any]) -> str:
    """A few lines a person reads after a run."""
    lines = [f"episode {rec['episode_id']}: {rec['instruction']!r}"]
    plan = rec.get("plan") or {}
    for o in plan.get("object_queries", []):
        lines.append(f"  object {o['object_id']} ({o['role']}): {o['description']}")
    gd = rec.get("grasp_decision")
    if gd:
        lines.append(f"  grasp: {gd['strategy']}, approach {gd['approach']}, placement {gd['placement']}")
    for k, g in (rec.get("grounding") or {}).items():
        pose = g.get("pose") or {}
        xyz = np.round(pose.get("position_m", [np.nan] * 3), 3).tolist()
        lines.append(f"  {k}: {g['status']} xyz {xyz} {g.get('message') or ''}".rstrip())
    cmd = rec.get("command")
    if cmd:
        for k, p in cmd["key_poses"].items():
            lines.append(f"  key pose {k}: xyz {np.round(p['position_m'], 3).tolist()} m, quat xyzw "
                         f"{np.round(p['quaternion_xyzw'], 3).tolist()}")
    for st in rec.get("steps") or []:
        lines.append(f"  move {st['step'] + 1}: {st['pick']} -> {st['place']}: claimed_success={st['claimed_success']} "
                     f"attempts={len(st['attempts'])}" + (f" failure={st['failure_category']}" if st['failure_category'] else ""))
    if rec.get("dry_run"):
        lines.append("  dry run: nothing was moved" + ("" if cmd else " (no executable command was produced)"))
    else:
        lines.append(f"  claimed_success={rec.get('claimed_success')} failure={rec.get('failure_category')} "
                     f"attempts={rec.get('n_attempts')}")
    if rec.get("failure_detail"):
        lines.append(f"  detail: {rec['failure_detail']}")
    if rec.get("backend_fault"):
        lines.append(f"  ARM FAULT: {rec['backend_fault']}")
    lines.append(f"  record: {rec.get('episode_json')}")
    return "\n".join(lines)


def snapshot(cfg: SparConfig, out_dir: str) -> Dict[str, Any]:
    """Save what the agent would see right now: images, depth, and the base frame drawn into the side image
    (a quick visual check of the calibration). Nothing moves."""
    from PIL import Image, ImageDraw
    backend, cal = build_backend(cfg, calibrated=True)
    os.makedirs(out_dir, exist_ok=True)
    try:
        obs = backend.observe()
        info: Dict[str, Any] = {"calibration_id": cal["calibration_id"], "out_dir": out_dir,
                                "tcp_xyz_m": np.round(obs.robot.tcp_pose.position_m, 4).tolist(),
                                "gripper_width_m": round(obs.robot.gripper_width_m, 4)}
        for name, cam in obs.cameras.items():
            if cam.rgb is None:
                continue
            Image.fromarray(cam.rgb).save(os.path.join(out_dir, f"{name}_rgb.png"))
            np.savez_compressed(os.path.join(out_dir, f"{name}.npz"), rgb=cam.rgb, depth_m=cam.depth_m,
                                K=cam.rgb_intrinsics.K(), T_base_camera=cam.T_base_camera)
            d = np.nan_to_num(cam.depth_m, nan=0.0)
            hi = np.nanpercentile(cam.depth_m, 98) if cam.validity_mask.any() else 1.0
            Image.fromarray((255 * np.clip(d / hi, 0, 1)).astype(np.uint8)).save(
                os.path.join(out_dir, f"{name}_depth.png"))
            info[f"{name}_valid_depth"] = round(float(cam.validity_mask.mean()), 3)
        side = obs.cameras["side"]
        table_z = estimate_table_z(obs)
        info["table_z_m"] = round(table_z, 4)
        im = Image.fromarray(side.rgb).convert("RGB")
        draw = ImageDraw.Draw(im)
        T_cam_base = invert_T(side.T_base_camera)

        def px(p):
            pc = apply_T(T_cam_base, np.asarray(p, float)[None])
            return None if pc[0, 2] <= 0.05 else tuple(project(pc, side.rgb_intrinsics)[0])

        for x in np.arange(0.2, 0.81, 0.1):  # 10 cm grid on the table, in the base frame
            a, b = px([x, -0.4, table_z]), px([x, 0.4, table_z])
            if a and b:
                draw.line([a, b], fill=(120, 120, 255), width=1)
                draw.text(a, f"x={x:.1f}", fill=(60, 60, 255))
        for y in np.arange(-0.4, 0.41, 0.1):
            a, b = px([0.2, y, table_z]), px([0.8, y, table_z])
            if a and b:
                draw.line([a, b], fill=(120, 255, 120), width=1)
                draw.text(b, f"y={y:+.1f}", fill=(0, 140, 0))
        tcp = px(obs.robot.tcp_pose.position_m)
        if tcp:
            draw.ellipse([tcp[0] - 5, tcp[1] - 5, tcp[0] + 5, tcp[1] + 5], outline=(255, 0, 0), width=2)
            draw.text((tcp[0] + 8, tcp[1] - 6), "TCP", fill=(255, 0, 0))
        im.save(os.path.join(out_dir, "side_base_frame.png"))
        return info
    finally:
        backend.close()
