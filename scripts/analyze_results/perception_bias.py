"""Where does the agent's measured object centre differ from the simulator's, and from what LIBERO judges?

For every recorded episode the initial scene is rebuilt (no model, no motion) and each movable object gets three
ground-truth points in the robot base frame: the body origin (what LIBERO's `On` compares), the centre of its
geometry's bounding box, and the centre of the top tenth of its geometry (the rim of a cup or bowl, without a handle).
These are matched to the round-0 object table the agent was given (nearest entry) so the offsets can be tabulated.

    python scripts/analyze_results/perception_bias.py <eval_out_dir> [<eval_out_dir> ...] --out <file.json>

Harness-side analysis only.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict

import numpy as np

from spar_bench.evaluate import config_for_suite
from spar_bench.libero import LiberoTaskSpec, make_libero_environment


def object_points(env, name):
    """Body origin, bounding-box centre and top-slice centre of one object, in world coordinates."""
    m, d = env.sim.model, env.sim.data
    root = env.obj_body_id[name]
    bodies = {root}
    for b in range(m.nbody):  # bodies are ordered parents first
        if m.body_parentid[b] in bodies:
            bodies.add(b)
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] not in bodies:
            continue
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if m.geom_type[g] == 7 and m.geom_dataid[g] >= 0:  # mesh
            i = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[i]: m.mesh_vertadr[i] + m.mesh_vertnum[i]]
        else:  # primitive: the corners of its half-size box
            s = np.where(m.geom_size[g] > 0, m.geom_size[g], m.geom_size[g][0])
            v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * s
        pts.append(v @ R.T + p)
    origin = d.body_xpos[root].copy()
    if not pts:
        return origin, origin, origin, np.zeros(3)
    P = np.concatenate(pts)
    lo, hi = P.min(0), P.max(0)
    top = P[P[:, 2] >= hi[2] - 0.1 * (hi[2] - lo[2])]
    return origin, (lo + hi) / 2, (top.min(0) + top.max(0)) / 2, hi - lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    by_task = defaultdict(list)
    for run in a.runs:
        for f in sorted(glob.glob(f"{run}/libero_*/*/episode.json")):
            e = json.load(open(f))
            by_task[e["task_id"]].append((f, e))
    rows = []
    for key, eps in sorted(by_task.items()):
        suite, task = key.split(":")
        cfg = config_for_suite(eps[0][1]["config_path"], suite)
        lc = cfg.benchmark.get("libero", {})
        spec = LiberoTaskSpec(suite=suite, task_id=int(task), init_state_id=0, camera=lc.get("camera", "agentview"),
                              image_size=lc.get("image_size", 256), settle_steps=lc.get("settle_steps", 10),
                              bddl_dir=lc.get("bddl_dir"), init_dir=lc.get("init_dir"), max_steps=lc.get("max_steps"))
        try:
            sim, robot, _, _ = make_libero_environment(spec, with_oracle_segmentation=False)
        except Exception as ex:
            print(key, "FAILED", repr(ex), flush=True)
            continue
        env = sim.env.env
        for f, e in eps:
            sim.spec.init_state_id = int(e["init_state_id"])
            sim.reset(int(e["seed"]))
            T = np.asarray(robot.T_base_world())
            to_base = lambda p: (T[:3, :3] @ p + T[:3, 3])
            cam = to_base(env.sim.data.cam_xpos[env.sim.model.camera_name2id(spec.camera)])
            table = e["rounds"][0].get("objects") or []
            for name in env.objects_dict:
                o, c, t, size = object_points(env, name)
                o, c, t = to_base(o), to_base(c), to_base(t)
                best, bd = None, 1e9
                for row in table:  # nearest table entry to the geometric centre
                    lo, hi = np.array(row["bounds_min_m"]), np.array(row["bounds_max_m"])
                    dist = float(np.linalg.norm(((lo + hi) / 2)[:2] - c[:2]))
                    if dist < bd:
                        best, bd = row, dist
                rows.append({"episode": e["episode_id"], "run": f.split("/")[-4], "object": name,
                             "origin": o.round(4).tolist(), "bbox_centre": c.round(4).tolist(),
                             "top_centre": t.round(4).tolist(), "size": np.asarray(size).round(4).tolist(),
                             "camera": cam.round(4).tolist(), "match_dist": bd,
                             "table": None if best is None else {k: best[k] for k in (
                                 "top_centre_xy_m", "bounds_min_m", "bounds_max_m", "top_z_m")}})
        print(key, len(eps), "episodes", flush=True)
        sim.env.close()
    json.dump(rows, open(a.out, "w"))
    print("rows", len(rows), flush=True)


if __name__ == "__main__":
    sys.exit(main())
