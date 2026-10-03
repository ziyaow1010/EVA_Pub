"""P0 measurement: 3D grounding error vs simulator ground truth (measurement harness, not method code).

For every object in each LIBERO-Object scene, ground its visible top-centre from the side RGB-D camera and
compare the xy position to the object's body position in the simulator. Ground truth is used only here.

$LIBERO_PY scripts/calibrate/check_grounding_libero.py --tasks 0-9 --inits 0-1 --out outputs/p0_grounding
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from robot_agent.backends.libero_backend import LiberoTaskSpec, make_libero_environment  # noqa: E402
from robot_agent.geometry import apply_T  # noqa: E402
from robot_agent.grounding import GeometricGrounder  # noqa: E402
from robot_agent.schemas import GeometryType, GroundingRequest, GroundingStatus, SkillRequirements  # noqa: E402


def rng(s):
    a, b = s.split("-") if "-" in s else (s, s)
    return range(int(a), int(b) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--inits", default="0-1")
    ap.add_argument("--out", default="outputs/p0_grounding")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for t in rng(a.tasks):
        shared = robot = None
        for i in rng(a.inits):
            spec = LiberoTaskSpec("libero_object", t, i)
            if shared is None:
                shared, robot, _, oracle = make_libero_environment(spec, True)
            shared.spec = spec
            shared.reset(seed=i)
            obs = robot.observe()
            g = GeometricGrounder(lambda req, c, o: oracle.segment(req.target_query, c), oracle.source,
                                  {"grasp_depth_m": 0.03}, robot.now, robot.gripper_closing_axis_base,
                                  lambda: robot.tcp_T_base()[:3, :3])
            sim = shared.sim
            Tbw = robot.T_base_world()
            for inst in oracle.instance_names():
                if inst.startswith(("Panda", "Rethink", "PandaGripper")) or "basket" in inst:
                    continue
                q = inst.rsplit("_", 1)[0].replace("_", " ")
                req = GroundingRequest(q, GeometryType.GRASP_POSE, SkillRequirements(0.08))
                mask, info = oracle.segment(q)
                r = g.ground(req, obs)
                try:
                    bid = sim.model.body_name2id(inst + "_main")
                except Exception:
                    continue
                gt = apply_T(Tbw, sim.data.body_xpos[bid][None])[0]
                row = {"task": t, "init": i, "object": inst, "status": r.status.value,
                       "visible_px": int(mask.sum()) if mask is not None else 0, "gt_xyz": gt.tolist()}
                if r.pose is not None:
                    p = np.array(r.pose.position_m)
                    row.update({"pred_xy": p[:2].tolist(), "err_xy_m": float(np.linalg.norm(p[:2] - gt[:2])),
                                "cam_dist_m": float(np.linalg.norm(p - obs.cameras["side"].T_base_camera[:3, 3]))})
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(os.path.join(a.out, "grounding_errors.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    e = np.array([r["err_xy_m"] for r in rows if "err_xy_m" in r])
    st = {"n_measured": len(e), "n_total": len(rows),
          "status_counts": {s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}}}
    if len(e):
        st.update({"xy_err_mm": {"mean": 1e3 * e.mean(), "median": 1e3 * np.median(e),
                                 "p90": 1e3 * np.percentile(e, 90), "max": 1e3 * e.max()}})
    json.dump(st, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(st, indent=2))


if __name__ == "__main__":
    main()
