"""Skill for hanging a mug on a mug tree by its handle: `spar-real run --skill hang_mug`, in one pass.

The open agent grasped the mug but did not bring the handle's opening onto the peg. Here the model only marks four
points; the handle-to-peg geometry is computed:

    rim_grasp   : a point on the rim opposite the handle (grasped from above, fingers across the wall)
    handle_outer: the outermost point of the handle, halfway up it
    peg_tip     : the free end of the peg the mug goes on
    peg_root    : where that peg leaves the trunk

The handle's opening lies just inside handle_outer. While held, the opening keeps its offset from the tool. The
mug is turned about the vertical so that the handle points across the peg (the peg then passes through the
opening), brought with the opening just outside and above the peg tip, slid along the peg axis past the tip,
lowered so the handle rests on the peg, and released; the fingers leave straight up. One model call, one program.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.geometry import grasp_frame, make_T, quat_xyzw_to_R
from spar.open.measure import _base_points_image
from spar.perception.scene import estimate_table_z
from spar.planning.vlm import encode_png_b64
from spar_real.onepass import (HOME_JOINT_ACC_RAD_S2, HOME_JOINT_SPEED_RAD_S, OnePassAgent, grip, joint_home,
                               settle)
from spar_real.parcels import local_surface

PARAMS = {"rim_grasp_depth_m": 0.02,       # fingertips below the rim top, straddling the wall
          "handle_hole_inset_m": 0.02,     # opening centre inside the handle's outermost point
          "above_peg_m": 0.015,            # opening centre above the peg axis while threading
          "outside_tip_m": 0.05,           # start of the threading move, beyond the tip along the peg
          "past_tip_m": 0.035,             # how far the opening goes onto the peg past its tip
          "drop_m": 0.025,                 # lowered onto the peg before releasing
          "clear_z_m": 0.32,               # TCP height for carrying and leaving
          "release_up_m": 0.07,            # straight up after releasing (fingers leave the rim)
          "pos_tol_m": 0.006, "rot_tol_rad": 0.08, "max_steps": 200,
          "empty_grasp_width_m": 0.0015}   # a pinched mug wall reads about 3 mm, an empty gripper 0

SYSTEM = (
    "A robot arm will hang a mug on a mug tree by the mug's handle. The image is {w} pixels wide and {h} high; "
    "points are [u, v] with u to the right and v downward from the top-left corner. Mark four points, each on "
    "the visible surface of the thing itself (not on the background behind it):\n"
    "- rim_grasp: on the mug's rim, on the side opposite the handle (the robot grasps the rim there from above).\n"
    "- handle_outer: the outermost point of the handle, halfway up it.\n"
    "- peg_tip: the free end of the peg the mug should go on: choose a free peg, reachable, whose tip points "
    "away from the trunk and has room below it for the mug to hang.\n"
    "- peg_root: on that same peg, where it leaves the trunk.\n"
    "Choose the mug the instruction means. Be brief."
)
_PT = {"type": "array", "items": {"type": "number"}}
SCHEMA = {
    "type": "object",
    "properties": {"observation": {"type": "string"}, "rim_grasp": _PT, "handle_outer": _PT, "peg_tip": _PT,
                   "peg_root": _PT, "possible": {"type": "boolean"}},
    "required": ["observation", "rim_grasp", "handle_outer", "peg_tip", "peg_root", "possible"],
    "additionalProperties": False,
}


def hang_program(rim: np.ndarray, handle_outer: np.ndarray, peg_tip: np.ndarray, peg_root: np.ndarray,
                 R_nominal: np.ndarray, P: Dict[str, Any]) -> Tuple[List[Tuple[str, np.ndarray]], Dict[str, Any]]:
    """Waypoints (name, TCP pose) and the numbers they come from. Base frame, metres.

    The grasp is straight down on the rim, fingers closing along the handle direction h (across the wall). The
    handle opening O is handle_outer moved back along h by the inset. Turning the held mug by theta about the
    vertical through the tool keeps the tool-to-opening offset rigid; theta makes h perpendicular to the peg."""
    h = handle_outer[:2] - rim[:2]
    h = h / np.linalg.norm(h)
    T_grasp = make_T(grasp_frame(np.array([0.0, 0.0, -1.0]), np.r_[h, 0.0], R_nominal),
                     [rim[0], rim[1], rim[2] - P["rim_grasp_depth_m"]])
    O = np.r_[handle_outer[:2] - P["handle_hole_inset_m"] * h, handle_outer[2]]
    off = O - T_grasp[:3, 3]  # tool -> opening, rigid while held
    u = peg_root - peg_tip
    u = u / np.linalg.norm(u)  # along the peg, toward the trunk
    u_xy = u[:2] / (np.linalg.norm(u[:2]) + 1e-12)
    # the handle has to point across the peg: of the two directions, the smaller turn
    best = None
    for side in (1.0, -1.0):
        target = side * np.array([-u_xy[1], u_xy[0]])
        theta = float(np.arctan2(h[0] * target[1] - h[1] * target[0], h @ target))
        if best is None or abs(theta) < abs(best):
            best = theta
    Rz = Rotation.from_euler("z", best).as_matrix()
    off_r = Rz @ off
    R_held = Rz @ T_grasp[:3, :3]

    def tool_for(opening):  # TCP pose that puts the (turned) handle opening at `opening`
        return make_T(R_held, opening - off_r)

    lift = P["above_peg_m"] * np.array([0.0, 0.0, 1.0])
    start = peg_tip - P["outside_tip_m"] * u + lift
    on = peg_tip + P["past_tip_m"] * u + lift
    down = on - np.array([0.0, 0.0, P["drop_m"]])
    T_start = tool_for(start)
    wps = [("above_rim", make_T(T_grasp[:3, :3], [T_grasp[0, 3], T_grasp[1, 3], P["clear_z_m"]])),
           ("grasp_rim", T_grasp),
           ("lift", make_T(T_grasp[:3, :3], [T_grasp[0, 3], T_grasp[1, 3], P["clear_z_m"]])),
           ("over_peg", make_T(R_held, [T_start[0, 3], T_start[1, 3], P["clear_z_m"]])),
           ("align", T_start),
           ("thread", tool_for(on)),
           ("lower", tool_for(down))]
    up = tool_for(down)
    up[2, 3] += P["release_up_m"]
    wps.append(("release_up", up))
    info = {"handle_dir_xy": h.round(3).tolist(), "peg_dir": u.round(3).tolist(), "turn_deg": round(np.degrees(best), 1),
            "opening_xyz": O.round(3).tolist(), "tool_to_opening_m": off.round(3).tolist()}
    return wps, info


class MugHangAgent(OnePassAgent):
    params = PARAMS

    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        P = self.params
        t0 = time.monotonic()
        tr: Dict[str, Any] = {"instruction": instruction, "task_id": task_id, "agent": "hang_mug", "usage": {},
                              "timing_s": {}, "steps": [], "attempts": [], "claimed_success": None,
                              "failure_category": None}
        self.T_home = self.robot.tcp_T_base()
        self.q_home = list(self.robot.arm.get_servo_angle(is_radian=True)[1][:6])
        obs = self._observe_for_planner()
        tr["observations"] = {"initial": self.rec.save_observation(obs, "initial")}
        cam = obs.cameras["side"]
        img = cam.rgb_hires if cam.rgb_hires is not None else cam.rgb
        k = img.shape[1] / cam.rgb.shape[1]
        table_z = estimate_table_z(obs)
        t = time.monotonic()
        data, usage = self.planner._ask(SYSTEM.format(w=img.shape[1], h=img.shape[0]), [encode_png_b64(img)],
                                        f"Instruction: {instruction}", SCHEMA)
        tr["timing_s"]["plan"] = time.monotonic() - t
        self._add_usage(tr, usage)
        tr["answer"] = data
        if data is None:
            return self._done(tr, t0, None, "infrastructure_failure", "the model call failed")
        if not data["possible"]:
            return self._done(tr, t0, False, "unsupported", data["observation"])
        pb = _base_points_image(cam)
        pts, marks = {}, {}
        for name in ("rim_grasp", "handle_outer", "peg_tip", "peg_root"):
            uv = (data[name][0] / k, data[name][1] / k)
            m = local_surface(pb, uv, radius_m=0.01)
            marks[name] = list(uv)
            if m is None:
                self.rec.save_overlay(cam.rgb, {}, marks, "marks")
                return self._done(tr, t0, False, "depth_or_transform_error", f"no valid depth at {name}")
            pts[name] = m["xyz_m"]
        tr["points_m"] = {n: np.round(p, 3).tolist() for n, p in pts.items()}
        tr["overlay"] = self.rec.save_overlay(cam.rgb, {}, marks, "marks")
        if np.linalg.norm(pts["peg_root"] - pts["peg_tip"]) < 0.03:
            return self._done(tr, t0, False, "depth_or_transform_error", "peg tip and root less than 3 cm apart")
        wps, info = hang_program(pts["rim_grasp"], pts["handle_outer"], pts["peg_tip"], pts["peg_root"],
                                 quat_xyzw_to_R(self.cfg.robot.nominal_tool_quat_xyzw), P)
        tr["geometry"] = info
        tr["program"] = [{"name": n, "xyz": T[:3, 3].round(3).tolist()} for n, T in wps]
        bad = [n for n, T in wps if not self.robot._in_workspace(T)]
        if bad:
            return self._done(tr, t0, False, "manipulation_pose_error", f"outside the workspace: {bad}")
        t = time.monotonic()
        tr["execution"], held = self._execute_hang(wps)
        tr["timing_s"]["execution"] = time.monotonic() - t
        obs_end = self.robot.observe()
        tr["observations"]["final"] = self.rec.save_observation(obs_end, "final")
        self.rec.save_overlay(obs_end.cameras["side"].rgb, {}, {}, "final")
        done = held and all(e.get("reached", True) for e in tr["execution"])
        return self._done(tr, t0, None if done else False, None if done else "manipulation_pose_error",
                          "" if done else "see execution")

    def _execute_hang(self, wps) -> Tuple[List[Dict[str, Any]], bool]:
        P, b = self.params, self.robot
        log, held = [], False
        for name, T in wps:
            ok, _ = b.servo_to(T, P["pos_tol_m"], P["rot_tol_rad"], P["max_steps"], held)
            err = float(np.linalg.norm(b.tcp_T_base()[:3, 3] - T[:3, 3]))
            if not ok:
                err = settle(b, T)
                ok = err < P["pos_tol_m"]
            e: Dict[str, Any] = {"name": name, "reached": bool(ok), "position_error_m": round(err, 4)}
            log.append(e)
            if not ok or b.fault:
                e["note"] = b.fault or "not reached: program stopped"
                break
            if name == "grasp_rim":
                w = grip(b, True)
                e["finger_gap_m"] = round(w, 4)
                held = w > P["empty_grasp_width_m"]
                if not held:
                    grip(b, False)
                    e["note"] = "nothing between the fingers: program stopped"
                    break
            if name == "lower":
                e["finger_gap_m"] = round(grip(b, False), 4)
        if not b.fault:
            up = b.tcp_T_base()
            if up[2, 3] < P["clear_z_m"]:
                up[2, 3] = P["clear_z_m"]
                b.servo_to(up, 0.01, 0.1, P["max_steps"], False)
            joint_home(b, self.q_home, HOME_JOINT_SPEED_RAD_S, HOME_JOINT_ACC_RAD_S2)
        return log, held
