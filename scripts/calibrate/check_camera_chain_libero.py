"""P0 diagnostic: validate intrinsics + extrinsics + depth conversion against MuJoCo ray casting.

For a grid of pixels, build the ray from our K and T_base_camera, cast it in the simulator with mj_ray,
and compare the hit point with the point back-projected from the rendered depth image.
Independent of object meshes, so it isolates camera-model errors from object-origin offsets.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from robot_agent.backends.libero_backend import LiberoTaskSpec, make_libero_environment  # noqa: E402
from robot_agent.geometry import apply_T, backproject, invert_T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--step", type=int, default=8)
    ap.add_argument("--camera", default="side", choices=["side", "wrist"])
    ap.add_argument("--wrist-height", type=float, default=0.25, help="move TCP to this height (base z) before observing")
    a = ap.parse_args()
    import mujoco
    shared, robot, _, _ = make_libero_environment(LiberoTaskSpec("libero_object", a.task, 0), False)
    shared.reset(0)
    if a.camera == "wrist":  # look down at the table from above, like the active-perception pose
        T = robot.tcp_T_base()
        T[:3, 3] = [0.55, -0.1, a.wrist_height]
        robot.servo_to(T, 0.01, 0.1, 200, False)
    obs = robot.observe()
    cam = obs.cameras[a.camera]
    K = cam.depth_intrinsics
    T_world_cam = invert_T(robot.T_base_world()) @ cam.T_base_camera
    m, d = shared.sim.model._model, shared.sim.data._data
    rows = []
    geomid = np.zeros(1, dtype=np.int32)
    visual_only = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)  # robosuite: group 1 = visual geoms (what depth renders)
    for v in range(a.step // 2, K.height, a.step):
        for u in range(a.step // 2, K.width, a.step):
            z = cam.depth_m[v, u]
            dir_c = np.array([(u - K.cx) / K.fx, (v - K.cy) / K.fy, 1.0])
            dir_w = T_world_cam[:3, :3] @ dir_c
            n = np.linalg.norm(dir_w)
            dist = mujoco.mj_ray(m, d, T_world_cam[:3, 3], dir_w / n, visual_only, 1, -1, geomid)
            if dist < 0 or not np.isfinite(z):
                continue
            hit_z_depth = dist / n  # ray parameter in units of dir_c, i.e. optical z
            rows.append((u, v, z, hit_z_depth, int(geomid[0])))
    r = np.array(rows, dtype=float)
    err = r[:, 2] - r[:, 3]
    # compare 3D points in base frame along the camera's viewing direction
    print(json.dumps({
        "pixels": len(r),
        "depth_minus_raycast_mm": {"median": 1e3 * float(np.median(err)), "mean": 1e3 * float(err.mean()),
                                   "p5": 1e3 * float(np.percentile(err, 5)), "p95": 1e3 * float(np.percentile(err, 95))},
        "abs_err_mm_median": 1e3 * float(np.median(np.abs(err))),
        "camera_pos_base": cam.T_base_camera[:3, 3].tolist(),
        "fx_fy_cx_cy": [K.fx, K.fy, K.cx, K.cy],
    }, indent=2))
    # sweep principal-point offsets: which pixel-centre convention makes our rays hit what the depth sees?
    sweep = {}
    for dcx in (-1.0, -0.5, 0.0, 0.5):
        for dcy in (-1.5, -1.25, -1.0, -0.75, -0.5, 0.0):
            e = []
            for u, v, z, _, _ in rows:
                dir_c = np.array([(u - (K.cx + dcx)) / K.fx, (v - (K.cy + dcy)) / K.fy, 1.0])
                dir_w = T_world_cam[:3, :3] @ dir_c
                n = np.linalg.norm(dir_w)
                dist = mujoco.mj_ray(m, d, T_world_cam[:3, 3], dir_w / n, visual_only, 1, -1, geomid)
                if dist > 0:
                    e.append(z - dist / n)
            sweep[f"dcx={dcx:+.1f},dcy={dcy:+.1f}"] = round(1e3 * float(np.median(np.abs(e))), 3)
    best = sorted(sweep.items(), key=lambda kv: kv[1])[:5]
    print("best principal-point offsets (median |depth - raycast| mm):", best)


if __name__ == "__main__":
    main()
