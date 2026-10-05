"""Check the SPAR <-> ManiSkill adapter on one scene before running the agent, and print the robot-config values
that depend on the robot and the camera.

    python examples/maniskill/check_backend.py --task examples/maniskill/tasks/put_red_cube_on_tray.yml \
        --gt-actor obj_red

1. frame facts: TCP orientation at the start pose (-> robot.nominal_tool_quat_xyzw), the side camera's horizontal
   view direction in the base frame (-> perception.view_dir_xy), table height
2. calibration (with --gt-actor; reads the simulator's object pose, so it is a calibration tool, never part of the
   method): SPAR's depth-region geometry of that object vs its true pose
3. servoing: a 10 cm / 45 deg move and back, then gripper close / open
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
sys.path.insert(0, HERE)

from backend import _np, _pose_T, make_maniskill_environment  # noqa: E402
from sb_tasks import DEFAULT_SB_ROOT, load_task  # noqa: E402
from spar.geometry import apply_T, invert_T, level_tool, make_T, project  # noqa: E402
from spar.open.measure import _object_geometry  # noqa: E402
from spar.perception.scene import _base_points_image, estimate_table_z, point_depth_component  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task")
    ap.add_argument("--env-id")
    ap.add_argument("--instruction", default="check")
    ap.add_argument("--sb-root", default=DEFAULT_SB_ROOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--camera-px", type=int, default=None)
    ap.add_argument("--gt-actor", default=None, help="object name for the calibration check (privileged)")
    a = ap.parse_args()
    task = load_task(a.task, a.env_id, a.instruction, a.sb_root)
    sim, robot, _ = make_maniskill_environment(task.env_id, camera_px=a.camera_px)
    sim.reset(a.seed)
    obs = robot.observe()
    side = obs.cameras["side"]

    print("== frame facts")
    T = robot.tcp_T_base()
    R_lvl = level_tool(T[:3, :3])[0]
    print(f"tcp at start (base): xyz {T[:3, 3].round(4).tolist()}  tilt from vertical "
          f"{np.degrees(np.arccos(np.clip(-T[2, 2], -1, 1))):.1f} deg")
    print(f"  -> robot.nominal_tool_quat_xyzw: {Rotation.from_matrix(R_lvl).as_quat().round(4).tolist()}")
    fwd = side.T_base_camera[:3, 2]
    vd = fwd[:2] / (np.linalg.norm(fwd[:2]) + 1e-9)
    print(f"side camera '{sim.side_camera}': {side.rgb.shape[1]}x{side.rgb.shape[0]} px, position (base) "
          f"{side.T_base_camera[:3, 3].round(3).tolist()}")
    print(f"  -> perception.view_dir_xy: {vd.round(3).tolist()}")
    table_z = estimate_table_z(obs)
    print(f"table z (base, from depth): {table_z:.4f} m; depth range {np.nanmin(side.depth_m):.3f}-"
          f"{np.nanmax(side.depth_m):.3f} m; wrist camera: {obs.cameras['wrist'].status.value}")
    base_px = project(apply_T(invert_T(side.T_base_camera), np.zeros((1, 3))), side.rgb_intrinsics)[0]
    print(f"robot base projects to pixel {base_px.round(1).tolist()} "
          "(the planner prompt says the base is at the top of the image)")

    if a.gt_actor:
        print("== calibration vs simulator pose (privileged; calibration only)")
        u = sim.unwrapped
        actor = getattr(u, "_objects", {}).get(a.gt_actor) or getattr(u, a.gt_actor)
        Tbw = robot.T_base_world()
        p = apply_T(Tbw, _pose_T(actor.pose)[:3, 3][None])[0]
        mesh = actor.get_first_collision_mesh(to_world_frame=True)
        top = apply_T(Tbw, np.asarray(mesh.vertices))[:, 2].max()
        uv = project(apply_T(invert_T(side.T_base_camera), p[None]), side.rgb_intrinsics)[0]
        mask, info = point_depth_component(obs, uv, table_z=table_z)
        if mask is None:
            print("no depth region at the projected centre:", info)
        else:
            geo = _object_geometry(_base_points_image(side)[mask], table_z)
            exy = np.linalg.norm(np.array(geo["top_centre_xy_m"]) - p[:2])
            print(f"true centre xy {p[:2].round(4).tolist()}, top z {top:.4f}")
            print(f"SPAR top centre xy {geo['top_centre_xy_m']}, top z {geo['top_z_m']}")
            print(f"  error: centre xy {1000 * exy:.1f} mm, top z {1000 * (geo['top_z_m'] - top):+.1f} mm "
                  "(a few mm is expected; >1 cm means intrinsics/extrinsics are wrong)")

    print("== servoing")
    home = robot.tcp_T_base()
    tgt = make_T(Rotation.from_euler("z", 45, degrees=True).as_matrix() @ home[:3, :3],
                 home[:3, 3] + np.array([0.10, 0.10, -0.08]))
    for name, Tt in (("move", tgt), ("back", home)):
        ok, n = robot.servo_to(Tt, 0.004, 0.08, 300, False)
        cur = robot.tcp_T_base()
        print(f"{name}: reached={ok} in {n} steps, pos err {1000 * np.linalg.norm(cur[:3, 3] - Tt[:3, 3]):.1f} mm, "
              f"rot err {np.degrees(Rotation.from_matrix(Tt[:3, :3] @ cur[:3, :3].T).magnitude()):.1f} deg")
    robot.actuate_gripper(True, 15)
    w_closed = robot.gripper_width_m()
    robot.actuate_gripper(False, 15)
    print(f"gripper width closed {w_closed:.4f} m, open {robot.gripper_width_m():.4f} m")
    sim.env.close()


if __name__ == "__main__":
    main()
