"""Reach measurement (measurement harness, not method code; reads simulator state): which TCP poses around a point
can the arm actually reach with LIBERO's OSC_POSE controller, and which joint stops it?

For each candidate pose the scene is reset, the arm servos to a pre-pose (backed off along the tool axis) and then
to the pose; the final position/rotation error and the joint closest to its limit are recorded.

$LIBERO_PY scripts/calibrate/check_reach_libero.py --config configs/experiments/liberopro_object_swap_oracle.yaml \
    --task-id 5 --init-state 10 --object ketchup --grasp-z 0.124 --out outputs/reach/far_ketchup
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from spar import SparConfig  # noqa: E402
from spar.geometry import apply_T, grasp_frame, make_T, quat_xyzw_to_R, tilted_approach  # noqa: E402
from spar_bench.libero import LiberoTaskSpec, make_libero_environment  # noqa: E402


def object_table(sim, robot):
    """Base-frame position of every free object body (name ends with _main)."""
    Tbw = robot.T_base_world()
    out = {}
    for i in range(sim.model.nbody):
        name = sim.model.body_id2name(i)
        if name and name.endswith("_main"):
            out[name[:-5]] = apply_T(Tbw, sim.data.body_xpos[i][None])[0]
    return out


def joint_state(sim):
    """(q, margin to the nearer limit per joint) for the seven arm joints."""
    q, margin = [], []
    for k in range(1, 8):
        jid = sim.model.joint_name2id(f"robot0_joint{k}")
        v = float(sim.data.qpos[sim.model.jnt_qposadr[jid]])
        lo, hi = sim.model.jnt_range[jid]
        q.append(v)
        margin.append(float(min(v - lo, hi - v)))
    return q, margin


def try_pose(shared, robot, seed, R, tcp, back_off_m, steps):
    shared.reset(seed)
    T = make_T(R, tcp)
    pre = T.copy()
    pre[:3, 3] = T[:3, 3] - T[:3, 2] * back_off_m
    out = {}
    for name, target in (("pre", pre), ("grasp", T)):
        ok, n = robot.servo_to(target, 0.008, 0.08, steps, False)
        cur = robot.tcp_T_base()
        q, margin = joint_state(shared.sim)
        out[name] = {"reached": bool(ok), "steps": int(n),
                     "pos_err_mm": round(1e3 * float(np.linalg.norm(cur[:3, 3] - target[:3, 3])), 1),
                     "rot_err_deg": round(float(np.degrees(Rotation.from_matrix(target[:3, :3] @ cur[:3, :3].T).magnitude())), 1),
                     "tcp": cur[:3, 3].round(3).tolist(), "q": np.round(q, 2).tolist(),
                     "tightest_joint": int(np.argmin(margin)) + 1, "joint_margin_rad": round(min(margin), 3)}
        if not ok:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--task-id", type=int, required=True)
    ap.add_argument("--init-state", type=int, default=0)
    ap.add_argument("--object", required=True, help="substring of the simulator body name")
    ap.add_argument("--grasp-z", type=float, required=True, help="TCP height of a grasp from above (base frame)")
    ap.add_argument("--side-z", type=float, default=0.08, help="TCP height of a horizontal grasp (base frame)")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = SparConfig.from_yaml(a.config)
    lc = cfg.benchmark["libero"]
    spec = LiberoTaskSpec(suite=lc["suite"], task_id=a.task_id, init_state_id=a.init_state,
                          bddl_dir=lc.get("bddl_dir"), init_dir=lc.get("init_dir"))
    shared, robot, _, _ = make_libero_environment(spec, with_oracle_segmentation=False)
    shared.reset(a.init_state)
    R_nom = quat_xyzw_to_R(cfg.robot.nominal_tool_quat_xyzw)
    objs = object_table(shared.sim, robot)
    home = robot.tcp_T_base()
    print(f"instruction: {shared.instruction}")
    print(f"home tcp {home[:3, 3].round(3).tolist()}")
    for n, p in sorted(objs.items(), key=lambda kv: np.linalg.norm(kv[1][:2])):
        print(f"  {n:32s} xyz {p.round(3).tolist()}  horizontal distance from base {np.linalg.norm(p[:2]):.3f} m")
    name = next(n for n in objs if a.object in n)
    xy = objs[name][:2]
    radial = xy / np.linalg.norm(xy)
    tangential = np.array([-radial[1], radial[0]])
    rows = []

    def run(label, R, tcp):
        r = {"label": label, "target": np.round(tcp, 3).tolist(), **try_pose(shared, robot, a.init_state, R, tcp, 0.10, a.steps)}
        rows.append(r)
        last = r.get("grasp") or r["pre"]
        stage = "grasp" if "grasp" in r else "pre"
        print(f"{label:34s} {'REACHED' if r.get('grasp', {}).get('reached') else 'failed at ' + stage:16s} "
              f"err {last['pos_err_mm']:6.1f} mm {last['rot_err_deg']:5.1f} deg | tightest joint {last['tightest_joint']} "
              f"(margin {last['joint_margin_rad']:.3f} rad) | q {last['q']}", flush=True)

    # 1) grasps from above at the object, tilted toward the robot by increasing angles
    for tilt in (0, 10, 20, 35, 50):
        approach = tilted_approach(radial, np.deg2rad(tilt))
        run(f"at object, tilt {tilt} deg", grasp_frame(approach, tangential, R_nom), np.array([xy[0], xy[1], a.grasp_z]))
    # 2) horizontal grasp of the body from the robot's side
    run("at object, horizontal (side grasp)", grasp_frame([radial[0], radial[1], 0.0], tangential, R_nom),
        np.array([xy[0], xy[1], a.side_z]))
    # 3) how far does a vertical grasp reach in this direction, at the grasp height and near the table?
    for z in (a.grasp_z, 0.03):
        for d in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
            p = radial * d
            run(f"vertical, distance {d:.2f} m, z {z:.2f}", grasp_frame([0, 0, -1.0], tangential, R_nom),
                np.array([p[0], p[1], z]))
    os.makedirs(a.out, exist_ok=True)
    json.dump({"object": name, "object_xyz": objs[name].tolist(), "objects": {k: v.tolist() for k, v in objs.items()},
               "rows": rows}, open(os.path.join(a.out, "reach.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
