"""Replay recorded open-agent episodes without the model and read the simulator ground truth.

Each round's program is re-validated and re-executed from the same initial state, with the same return to the start
pose in between, so the trajectory is the recorded one (checked: the replayed per-waypoint log must match). While
replaying, every goal atom of the BDDL goal is evaluated at every control step; at the end each atom is explained with
the numbers its LIBERO predicate uses (body positions, xy distance, contact, site-frame offset, joint position).

    python scripts/analyze_results/replay_episode.py <episode_dir> [<episode_dir> ...] --out <dir>

Writes <out>/<episode_id>.json and <episode_id>_final.png (agentview, 512 px). Harness-side analysis only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from spar.geometry import T_to_pose, quat_xyzw_to_R
from spar.open.program import run_program, validate_program
from spar.skills import get_skill
from spar.skills.motion import motion_command
from spar_bench.evaluate import config_for_suite
from spar_bench.libero import LiberoTaskSpec, make_libero_environment


def body_pos(env, name):
    return env.sim.data.body_xpos[env.obj_body_id[name]].copy()


def explain_atom(env, atom):
    """The quantities LIBERO's predicate looks at, for one goal atom."""
    st = env.object_states_dict
    out = {"atom": atom, "holds": bool(env._eval_predicate(atom))}
    if len(atom) == 3:
        a, b = st[atom[1]], st[atom[2]]
        out["b_type"] = b.object_state_type
        if b.object_state_type == "site":
            site = env.object_sites_dict[atom[2]]
            p_site = env.sim.data.get_site_xpos(atom[2]).copy()
            R_site = env.sim.data.get_site_xmat(atom[2]).copy()
            p_a = body_pos(env, atom[1])
            out.update(a_pos=p_a.round(4).tolist(), site_pos=p_site.round(4).tolist(),
                       site_size=np.asarray(site.size).round(4).tolist(),
                       delta_in_site_frame=(R_site @ (p_a - p_site)).round(4).tolist())
            parent = env.get_object(getattr(b, "parent_name", None)) if getattr(b, "parent_name", None) else None
            if parent is not None:
                out["contact_with_parent"] = bool(env.check_contact(parent, env.get_object(atom[1])))
        else:
            p_a, p_b = body_pos(env, atom[1]), body_pos(env, atom[2])
            out.update(a_pos=p_a.round(4).tolist(), b_pos=p_b.round(4).tolist(),
                       xy_dist=float(np.linalg.norm(p_a[:2] - p_b[:2])),
                       contact=bool(env.check_contact(env.get_object(atom[1]), env.get_object(atom[2]))))
    else:
        s = st[atom[1]]
        name = getattr(s, "parent_name", None) or atom[1]
        obj = env.get_object(name)
        joints = {}
        for j in getattr(obj, "joints", []) or []:
            joints[j] = float(env.sim.data.qpos[env.sim.model.get_joint_qpos_addr(j)])
        art = (getattr(obj, "object_properties", {}) or {}).get("articulation", {})
        out.update(object=name, joints=joints, articulation=art)
    return out


def replay(ep_dir: Path, out_dir: Path):
    e = json.loads((ep_dir / "episode.json").read_text())
    suite, task = e["task_id"].split(":")
    cfg = config_for_suite(e["config_path"], suite)
    lc = cfg.benchmark.get("libero", {})
    spec = LiberoTaskSpec(suite=suite, task_id=int(task), init_state_id=int(e["init_state_id"]),
                          camera=lc.get("camera", "agentview"), image_size=lc.get("image_size", 256),
                          settle_steps=lc.get("settle_steps", 10), bddl_dir=lc.get("bddl_dir"),
                          init_dir=lc.get("init_dir"), max_steps=lc.get("max_steps"))
    sim, robot, evaluator, _ = make_libero_environment(spec, with_oracle_segmentation=False)
    env = sim.env.env
    goal = env.parsed_problem["goal_state"]
    held = {json.dumps(a): [] for a in goal}

    step0 = sim.step

    def step(action):
        step0(action)
        for a in goal:
            if env._eval_predicate(a):
                held[json.dumps(a)].append(sim.steps)
    sim.step = step
    sim.reset(int(e["seed"]))

    opt = dict({"max_waypoints": 24}, **{k: v for k, v in cfg.open_agent.items() if k != "enabled"})
    R_nominal = quat_xyzw_to_R(cfg.robot.nominal_tool_quat_xyzw)
    robot.observe()
    T_home = robot.tcp_T_base()
    closed, rounds = False, []
    for r in e["rounds"]:
        if "execution" not in r:
            continue
        wps, problems = validate_program(r["step"]["waypoints"], R_nominal, cfg.robot.workspace_bounds_m,
                                         cfg.robot.reach or None, opt["max_waypoints"])
        if problems:
            rounds.append({"round": r["round"], "problems": problems})
            break
        log, _, closed = run_program(robot, wps, start_closed=closed)
        home_cmd = motion_command("go_home", T_to_pose(T_home), {"max_steps_per_segment": 150}, robot.now())
        home_cmd.parameters.update({"gripper_closed": closed, "pos_tol_m": 0.02, "rot_tol_rad": 0.2})
        get_skill("go_home").execute(home_cmd, robot, np.inf)
        rec = [(x.get("name") or x.get("phase"), x.get("steps")) for x in r["execution"]]
        rep = [(x.get("name") or x.get("phase"), x.get("steps")) for x in log]
        rounds.append({"round": r["round"], "matches_recording": rec == rep, "recorded": rec, "replayed": rep,
                       "steps_after": sim.steps})

    res = {"episode_id": e["episode_id"], "instruction": e["instruction_raw"], "claimed": e["claimed_success"],
           "recorded_eval": e["evaluation"], "recorded_sim_steps": e["sim_steps"], "replayed_sim_steps": sim.steps,
           "replayed_success_final": bool(evaluator.success()),
           "replayed_first_success_step": sim.first_success_step, "rounds": rounds,
           "atoms": [explain_atom(env, a) for a in goal],
           "atom_held_steps": {k: ([v[0], v[-1], len(v)] if v else None) for k, v in held.items()},
           "objects": {n: body_pos(env, n).round(4).tolist() for n in env.objects_dict}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{e['episode_id']}.json").write_text(json.dumps(res, indent=1, default=str))
    img = sim.sim.render(camera_name=spec.camera, width=512, height=512, depth=False)[::-1]
    from PIL import Image
    Image.fromarray(np.ascontiguousarray(img)).save(out_dir / f"{e['episode_id']}_final.png")
    sim.env.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    for d in a.episodes:
        try:
            r = replay(Path(d), Path(a.out))
            print(r["episode_id"], "match" if all(x.get("matches_recording") for x in r["rounds"]) else "MISMATCH",
                  "final", r["replayed_success_final"], "first", r["replayed_first_success_step"],
                  "recorded", r["recorded_eval"]["success_final_state"], flush=True)
        except Exception as ex:  # keep going with the other episodes
            import traceback
            traceback.print_exc()
            print(d, "FAILED", repr(ex), flush=True)


if __name__ == "__main__":
    sys.exit(main())
