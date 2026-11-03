"""General skill: pour from one container into another: `spar-real run --skill pour`.

The model marks points; the geometry is computed:

    grasp, close_along : where the source is grasped from above, and the line the fingers close along
    lip                : the point of the source's rim the liquid should leave from
    target_base        : the centre of the target container's bottom, where it stands on the table
    target_rim_near    : the point of the target's rim on the side facing the source

The target may be transparent (a glass): its position comes from camera rays, not its depth. target_base's ray
meets the table plane at the target's centre; target_rim_near's ray passes the vertical through that centre at
the rim's height and meets that height's plane at the near rim edge.

Edge to edge: the held source is turned about the vertical so its lip faces the target, brought beside the
target at rim height, moved straight across until the lip is just over the near rim edge, and tipped about the
lip (the wall under the lip swings away from the target), in steps up to `tilt_deg`; it holds, turns back,
withdraws the same way, and goes back where it was. It never comes down onto the target. Every pose is checked
with the controller's inverse kinematics before anything moves.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.backends.xarm import T_to_pose_mm
from spar.geometry import grasp_frame, invert_T, make_T, quat_xyzw_to_R
from spar.open.measure import _base_points_image
from spar.perception.scene import estimate_table_z
from spar.planning.vlm import encode_png_b64
from spar_real.onepass import (HOME_JOINT_ACC_RAD_S2, HOME_JOINT_SPEED_RAD_S, OnePassAgent, grip, joint_home,
                               settle)
from spar_real.parcels import local_surface, pixel_on_table

PARAMS = {"grasp_depth_m": 0.01,          # fingertips below the surface at the grasp point
          "lip_above_rim_m": 0.01,        # the lip above the target's rim while pouring
          "lip_over_rim_m": 0.01,         # the lip past the near rim edge, over the target
          "beside_m": 0.06,               # the lip this far outside the rim edge before moving across
          "table_clear_m": 0.01,          # the source's bottom above the table
          "tilt_deg": 105.0, "tilt_step_deg": 15.0, "hold_s": 3.0,
          "clear_z_m": 0.30,
          "pos_tol_m": 0.008, "rot_tol_rad": 0.1, "max_steps": 200,
          "empty_grasp_width_m": 0.0015}

SYSTEM = (
    "A robot arm will pour from one container into another, as the instruction says. The image is {w} pixels "
    "wide and {h} high; points are [u, v] with u to the right and v downward from the top-left corner. Mark, each "
    "on the visible surface of the thing itself:\n"
    "- grasp: where the gripper takes the source container from above: a handle if it has one (its top), else a "
    "part narrower than 8 cm; the fingers must not go into the liquid.\n"
    "- close_along: a second point; the fingers close along the horizontal line from grasp toward it, so that "
    "line must cross the part being grasped.\n"
    "- lip: the point of the source's rim the liquid should leave from: on the side facing the target, away from "
    "the handle.\n"
    "- target_base: the centre of the target container's bottom, where it stands on the table.\n"
    "- target_rim_near: the point on the top edge of the target's rim on the side facing the source.\n"
    "Be brief."
)
_PT = {"type": "array", "items": {"type": "number"}}
SCHEMA = {
    "type": "object",
    "properties": {"observation": {"type": "string"}, "grasp": _PT, "close_along": _PT, "lip": _PT,
                   "target_base": _PT, "target_rim_near": _PT, "possible": {"type": "boolean"}},
    "required": ["observation", "grasp", "close_along", "lip", "target_base", "target_rim_near", "possible"],
    "additionalProperties": False,
}


def rim_height_above(cam, uv, centre_xy) -> Optional[float]:
    """Height where the camera ray through a pixel passes closest to the vertical line through centre_xy."""
    K = cam.rgb_intrinsics
    d = cam.T_base_camera[:3, :3] @ np.array([(uv[0] - K.cx) / K.fx, (uv[1] - K.cy) / K.fy, 1.0])
    o = cam.T_base_camera[:3, 3]
    dh = d[:2] @ d[:2]
    if dh < 1e-12:
        return None
    t = float((np.asarray(centre_xy) - o[:2]) @ d[:2] / dh)
    return None if t <= 0 else float(o[2] + t * d[2])


def pour_program(grasp, close_along, lip, rim_near_xy, target_xy, rim_z, table_z, R_nominal, P
                 ) -> Tuple[List[Tuple[str, np.ndarray, str]], Dict[str, Any]]:
    """[(name, TCP pose, action after arriving)] and the numbers; actions '' | 'close' | 'hold' | 'open'."""
    c = close_along[:2] - grasp[:2]
    l = lip[:2] - grasp[:2]
    l = l / np.linalg.norm(l)
    c = c / np.linalg.norm(c) if np.linalg.norm(c) > 1e-3 else np.array([-l[1], l[0]])
    T_g = make_T(grasp_frame(np.array([0.0, 0.0, -1.0]), np.r_[c, 0.0], R_nominal),
                 [grasp[0], grasp[1], grasp[2] - P["grasp_depth_m"]])
    lip_off = lip - T_g[:3, 3]  # tool -> lip, rigid while held
    height = float(lip[2] - table_z)  # the source stands on the table: its bottom is this far below the lip
    inward = np.asarray(target_xy, float) - np.asarray(rim_near_xy, float)
    inward = inward / np.linalg.norm(inward)  # from the near rim edge toward the target's centre
    # turn the source about the vertical so the lip faces the target
    turn = float(np.arctan2(l[0] * inward[1] - l[1] * inward[0], l @ inward))
    Rz = Rotation.from_euler("z", turn).as_matrix()
    R0, off0 = Rz @ T_g[:3, :3], Rz @ lip_off
    axis = np.cross([0.0, 0.0, 1.0], np.r_[inward, 0.0])  # turning by +phi about it lowers the lip

    def pose(lip_at, phi_deg):  # TCP pose putting the lip at lip_at with the source tipped by phi
        R = Rotation.from_rotvec(np.radians(phi_deg) * axis).as_matrix()
        return make_T(R @ R0, np.asarray(lip_at) - R @ off0)

    z = max(rim_z + P["lip_above_rim_m"], table_z + height + P["table_clear_m"])
    edge = np.r_[np.asarray(rim_near_xy) + P["lip_over_rim_m"] * inward, z]
    beside = np.r_[np.asarray(rim_near_xy) - P["beside_m"] * inward, z]
    high = np.r_[beside[:2], max(P["clear_z_m"], z)]
    up = make_T(T_g[:3, :3], [*T_g[:2, 3], P["clear_z_m"]])
    prog = [("above_grasp", up, ""), ("grasp", T_g, "close"), ("lift", up, ""),
            ("over_beside", pose(high, 0.0), ""), ("beside", pose(beside, 0.0), ""), ("to_edge", pose(edge, 0.0), "")]
    steps = np.arange(P["tilt_step_deg"], P["tilt_deg"] + 1e-6, P["tilt_step_deg"])
    prog += [(f"tilt_{int(a)}", pose(edge, a), "hold" if a == steps[-1] else "") for a in steps]
    prog += [(f"untilt_{int(a)}", pose(edge, a), "") for a in steps[-2::-1]]
    prog += [("upright", pose(edge, 0.0), ""), ("withdraw", pose(beside, 0.0), ""), ("up", pose(high, 0.0), ""),
             ("back_over_spot", up, ""), ("set_down", make_T(T_g[:3, :3], T_g[:3, 3] + [0, 0, 0.003]), "open"),
             ("clear", up, "")]
    info = {"lip_dir_xy": l.round(3).tolist(), "turn_deg": round(np.degrees(turn), 1), "inward_xy": inward.round(3).tolist(),
            "tool_to_lip_m": lip_off.round(3).tolist(), "source_height_m": round(height, 3),
            "rim_near_xy": np.round(rim_near_xy, 3).tolist(), "target_xy": np.round(target_xy, 3).tolist(),
            "target_rim_z_m": round(float(rim_z), 3), "lip_z_m": round(float(z), 3)}
    return prog, info


class PourAgent(OnePassAgent):
    params = PARAMS

    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        P = self.params
        t0 = time.monotonic()
        tr: Dict[str, Any] = {"instruction": instruction, "task_id": task_id, "agent": "pour", "usage": {},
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
        uv = {n: (data[n][0] / k, data[n][1] / k)
              for n in ("grasp", "close_along", "lip", "target_base", "target_rim_near")}
        tr["overlay"] = self.rec.save_overlay(cam.rgb, {}, {n: list(v) for n, v in uv.items()}, "marks")
        pts = {}
        for n in ("grasp", "close_along", "lip"):
            m = local_surface(pb, uv[n], radius_m=0.01)
            if m is None:
                return self._done(tr, t0, False, "depth_or_transform_error", f"no valid depth at {n}")
            pts[n] = m["xyz_m"]
        target_xy = pixel_on_table(cam, uv["target_base"], table_z)
        rim_z = None if target_xy is None else rim_height_above(cam, uv["target_rim_near"], target_xy)
        if target_xy is None or rim_z is None or not table_z + 0.02 < rim_z < table_z + 0.35:
            return self._done(tr, t0, False, "depth_or_transform_error", f"target not located (rim z {rim_z})")
        rim_near_xy = pixel_on_table(cam, uv["target_rim_near"], rim_z)
        r = None if rim_near_xy is None else float(np.linalg.norm(rim_near_xy - target_xy))
        if r is None or not 0.01 < r < 0.12:
            return self._done(tr, t0, False, "depth_or_transform_error", f"target rim not located (radius {r})")
        tr["points_m"] = {n: np.round(p, 3).tolist() for n, p in pts.items()}
        prog, info = pour_program(pts["grasp"], pts["close_along"], pts["lip"], rim_near_xy, target_xy, rim_z,
                                  table_z, quat_xyzw_to_R(self.cfg.robot.nominal_tool_quat_xyzw), P)
        tr["geometry"] = info
        tr["program"] = [{"name": nm, "xyz": T[:3, 3].round(3).tolist()} for nm, T, _ in prog]
        bad = [nm for nm, T, _ in prog if not self.robot._in_workspace(T)] + self._unreachable(prog)
        if bad:
            return self._done(tr, t0, False, "manipulation_pose_error", f"not reachable: {bad}")
        t = time.monotonic()
        tr["execution"], ok = self._execute_pour(prog)
        tr["timing_s"]["execution"] = time.monotonic() - t
        obs_end = self.robot.observe()
        tr["observations"]["final"] = self.rec.save_observation(obs_end, "final")
        self.rec.save_overlay(obs_end.cameras["side"].rgb, {}, {}, "final")
        return self._done(tr, t0, None if ok else False, None if ok else "manipulation_pose_error",
                          "" if ok else tr["execution"][-1].get("note", ""))

    def _unreachable(self, prog) -> List[str]:
        """Poses the controller's inverse kinematics has no solution for (checked before anything moves)."""
        b = self.robot
        out = []
        for nm, T, _ in prog:
            code, _ = b.arm.get_inverse_kinematics(T_to_pose_mm(T @ invert_T(b._T_ctrl_tcp)), input_is_radian=True,
                                                   return_is_radian=True)
            if code != 0:
                out.append(nm)
        return out

    def _execute_pour(self, prog) -> Tuple[List[Dict[str, Any]], bool]:
        P, b = self.params, self.robot
        log, held = [], False
        grip(b, False)  # open before the first descent (skipped when already open)
        for nm, T, action in prog:
            ok, _ = b.servo_to(T, P["pos_tol_m"], P["rot_tol_rad"], P["max_steps"], held)
            err = float(np.linalg.norm(b.tcp_T_base()[:3, 3] - T[:3, 3]))
            if not ok and not b.fault:
                err = settle(b, T)
                ok = err < P["pos_tol_m"]
            e: Dict[str, Any] = {"name": nm, "reached": bool(ok), "position_error_m": round(err, 4)}
            log.append(e)
            if not ok or b.fault:
                e["note"] = b.fault or f"{nm} not reached"
                break
            if action == "close":
                w = grip(b, True)
                e["finger_gap_m"] = round(w, 4)
                held = w > P["empty_grasp_width_m"]
                if not held:
                    grip(b, False)
                    e["note"] = "nothing between the fingers"
                    break
            elif action == "hold":
                time.sleep(P["hold_s"])
            elif action == "open":
                e["finger_gap_m"] = round(grip(b, False), 4)
                held = False
        ok = all(e["reached"] for e in log) and len(log) == len(prog)
        if not b.fault:
            if not ok:  # keep what is held upright and get clear: straight up, then home
                up = b.tcp_T_base()
                if up[2, 3] < P["clear_z_m"]:
                    up[2, 3] = P["clear_z_m"]
                    b.servo_to(up, 0.01, 0.1, P["max_steps"], held)
            joint_home(b, self.q_home, HOME_JOINT_SPEED_RAD_S, HOME_JOINT_ACC_RAD_S2)
        return log, ok
