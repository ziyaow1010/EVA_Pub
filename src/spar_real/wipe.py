"""General skill: wipe a region of a flat, horizontal surface with a hand-held tool: `spar-real run --skill wipe`.
The instruction says what (an eraser on a whiteboard, a sponge on the table, a cloth on a tray, ...); the model
finds the tool and the region; the geometry is computed:

    round 0: observe -> model marks the tool's two ends and a box around what is to be wiped -> grasp the tool in
             the middle, fingers across its width -> wipe -> back home holding it
    round r: observe -> model says whether anything is left in the region (and boxes it) -> wipe again, pressing
             a little more
    end    : the tool goes back where it was

Wiping: the surface height is measured from depth at the region's corners; the tool's underside is set `press_m`
below it; the tool is turned so its long side is across the wiping direction; it goes back and forth along the
region's long direction, `overrun_m` past both ends, on one or more lines across it. There is no force sensing:
the press is a position, so it starts small and grows by `press_step_m` per round.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.geometry import make_T, quat_xyzw_to_R
from spar.open.measure import _base_points_image
from spar.perception.scene import estimate_table_z
from spar.planning.vlm import encode_png_b64
from spar_real.onepass import (HOME_JOINT_ACC_RAD_S2, HOME_JOINT_SPEED_RAD_S, OnePassAgent, grip, joint_home,
                               settle)
from spar_real.parcels import grasp_pose, local_surface

PARAMS = {"max_rounds": 3,
          "grasp_depth_m": 0.015,       # fingertips below the tool's top
          "press_m": 0.002, "press_step_m": 0.002, "max_press_m": 0.006,
          # the fingertips never come nearer the wiped surface than this, whatever the press (2026-11-02: with
          # the TCP 1 cm too high in the config they touched and scored a whiteboard)
          "finger_surface_clearance_m": 0.008,
          "overrun_m": 0.04,            # past each end of the region
          "line_spacing_m": 0.09,       # between wiping lines across a wide region (a 12 cm tool covers ~11 cm)
          "strokes_per_line": 3,        # there, back, there
          "approach_m": 0.05,           # above the surface before touching it
          "clear_z_m": 0.30,
          "pos_tol_m": 0.006, "rot_tol_rad": 0.08, "max_steps": 200,
          "empty_grasp_width_m": 0.0015}

SYSTEM = (
    "A robot arm does what the instruction asks by wiping a region of a flat surface with a hand-held tool. The "
    "image is {w} pixels wide and {h} high; points are [u, v] with u to the right and v downward from the "
    "top-left corner. From the instruction and the image decide which tool and which region are meant.\n"
    "- tool_ends: two points on the tool's top, at the two ends of its long side (the robot grasps it in the "
    "middle between them). Needed while the tool lies on the table; once it is in the gripper, repeat any two "
    "points (they are not used).\n"
    "- region_needs_wiping: true while the instruction's goal is not yet met in the region.\n"
    "- region_box: four points on the surface, the corners of a box that encloses everything still to be wiped, "
    "in order around it, a little outside it. When nothing is left, repeat any four points.\n"
    "Be brief."
)
_PT = {"type": "array", "items": {"type": "number"}}
SCHEMA = {
    "type": "object",
    "properties": {"observation": {"type": "string"}, "tool_ends": {"type": "array", "items": _PT},
                   "region_needs_wiping": {"type": "boolean"}, "region_box": {"type": "array", "items": _PT}},
    "required": ["observation", "tool_ends", "region_needs_wiping", "region_box"],
    "additionalProperties": False,
}


def wipe_lines(box_xy: np.ndarray, P: Dict[str, Any]) -> Tuple[np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """(wiping direction, [(start, end)] per line) covering a box given by its corners on the surface (xy)."""
    box = np.asarray(box_xy, float)
    c = box.mean(0)
    _, _, vt = np.linalg.svd(box - c)
    d, n = vt[0], vt[1]  # along the region, across it
    along, across = (box - c) @ d, (box - c) @ n
    half = (along.max() - along.min()) / 2 + P["overrun_m"]
    c = c + d * (along.max() + along.min()) / 2 + n * (across.max() + across.min()) / 2
    height = across.max() - across.min()
    k = max(int(np.ceil(height / P["line_spacing_m"])), 1)
    offs = [0.0] if k == 1 else list(np.linspace(-height / 2 + P["line_spacing_m"] / 2,
                                                 height / 2 - P["line_spacing_m"] / 2, k))
    return d, [(c + o * n - half * d, c + o * n + half * d) for o in offs]


def turn_to_across(R_tool: np.ndarray, long_xy: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The tool turned about the vertical (the smaller way) so the held tool's long side is across d."""
    a = np.asarray(long_xy, float) / np.linalg.norm(long_xy)
    best = None
    for side in (1.0, -1.0):
        t = side * np.array([-d[1], d[0]])
        th = float(np.arctan2(a[0] * t[1] - a[1] * t[0], a @ t))
        best = th if best is None or abs(th) < abs(best) else best
    return Rotation.from_euler("z", best).as_matrix() @ R_tool


class WipeAgent(OnePassAgent):
    params = PARAMS

    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        P = self.params
        t0 = time.monotonic()
        tr: Dict[str, Any] = {"instruction": instruction, "task_id": task_id, "agent": "wipe", "usage": {},
                              "timing_s": {}, "rounds": [], "steps": [], "attempts": [], "claimed_success": None,
                              "failure_category": None}
        self.T_home = self.robot.tcp_T_base()
        self.q_home = list(self.robot.arm.get_servo_angle(is_radian=True)[1][:6])
        R_nom = quat_xyzw_to_R(self.cfg.robot.nominal_tool_quat_xyzw)
        held = None  # {"T_grasp", "long_xy", "below_tcp_m"} once the tool is in the gripper
        press = P["press_m"]
        rounds = P["max_rounds"] + 1 if self.robot._motion_enabled else 1
        result = None
        for n in range(rounds):
            rnd: Dict[str, Any] = {"round": n}
            tr["rounds"].append(rnd)
            obs = self._observe_for_planner()
            rnd["observation"] = self.rec.save_observation(obs, f"round{n}")
            cam = obs.cameras["side"]
            img = cam.rgb_hires if cam.rgb_hires is not None else cam.rgb
            k = img.shape[1] / cam.rgb.shape[1]
            table_z = estimate_table_z(obs)
            t = time.monotonic()
            data, usage = self.planner._ask(SYSTEM.format(w=img.shape[1], h=img.shape[0]), [encode_png_b64(img)],
                                            f"Instruction: {instruction}\nRound {n}: "
                                            + ("the tool is on the table." if held is None else
                                               "the tool is in the gripper; look at the region."), SCHEMA)
            tr["timing_s"][f"plan_r{n}"] = time.monotonic() - t
            self._add_usage(tr, usage)
            rnd["answer"] = data
            if data is None:
                result = (None, "infrastructure_failure", "a model call failed")
                break
            if not data["region_needs_wiping"]:
                result = (True, None, "")
                break
            if n == P["max_rounds"]:
                result = (False, "manipulation_pose_error", f"region not done after {n} wipes")
                break
            pb = _base_points_image(cam)
            marks = {}
            if held is None:
                ends = [local_surface(pb, (e[0] / k, e[1] / k), radius_m=0.01) for e in data["tool_ends"][:2]]
                if len(ends) < 2 or any(e is None for e in ends):
                    result = (False, "depth_or_transform_error", "no depth at an end of the tool")
                    break
                long_xy = ends[1]["xyz_m"][:2] - ends[0]["xyz_m"][:2]
                mid = local_surface(pb, np.mean([(e[0] / k, e[1] / k) for e in data["tool_ends"][:2]], 0),
                                    radius_m=0.01)
                top = mid["xyz_m"] if mid is not None else (ends[0]["xyz_m"] + ends[1]["xyz_m"]) / 2
                T_grasp = grasp_pose(top, long_xy, table_z, R_nom, P["grasp_depth_m"],
                                     self.cfg.perception.finger_table_clearance_m)
                held = {"T_grasp": T_grasp, "long_xy": long_xy, "below_tcp_m": T_grasp[2, 3] - table_z}
                rnd["tool"] = {"grasp_xyz": T_grasp[:3, 3].round(3).tolist(),
                                 "length_m": round(float(np.linalg.norm(long_xy)), 3)}
                marks.update({f"tool{i}": [e[0] / k, e[1] / k] for i, e in enumerate(data["tool_ends"][:2])})
            corners = [local_surface(pb, (c[0] / k, c[1] / k), radius_m=0.01) for c in data["region_box"][:4]]
            corners = [c["xyz_m"] for c in corners if c is not None]
            marks.update({f"w{i}": [c[0] / k, c[1] / k] for i, c in enumerate(data["region_box"][:4])})
            rnd["overlay"] = self.rec.save_overlay(cam.rgb, {}, marks, f"marks_r{n}")
            if len(corners) < 3:
                result = (False, "depth_or_transform_error", "no depth at the region")
                break
            surface_z = float(np.median([c[2] for c in corners]))
            d, lines = wipe_lines(np.array([c[:2] for c in corners]), P)
            R_wipe = turn_to_across(held["T_grasp"][:3, :3], held["long_xy"], d)
            z = max(surface_z + held["below_tcp_m"] - press, surface_z + P["finger_surface_clearance_m"])
            rnd["wipe"] = {"surface_z_m": round(surface_z, 4), "press_m": press, "tcp_z_m": round(z, 4),
                           "lines": [[a.round(3).tolist(), b.round(3).tolist()] for a, b in lines]}
            prog = self._program(held, lines, R_wipe, z, first=n == 0 and "grasped" not in held)
            bad = [nm for nm, T, _ in prog if not self.robot._in_workspace(T)]
            if bad:
                result = (False, "manipulation_pose_error", f"outside the workspace: {bad}")
                break
            t = time.monotonic()
            log, ok = self._run(prog, held)
            rnd["execution"] = log
            tr["timing_s"][f"wipe_r{n}"] = time.monotonic() - t
            if not ok:
                result = (False, "manipulation_pose_error", log[-1].get("note", "not reached"))
                break
            press = min(press + P["press_step_m"], P["max_press_m"])
        if held is not None and held.get("grasped") and not self.robot.fault:
            tr["put_back"] = self._put_back(held)
        claimed, failure, detail = result or (False, "timeout", "")
        return self._done(tr, t0, claimed, failure, detail)

    # ------------------------------------------------------------------------------------------------ motion
    def _program(self, held, lines, R_wipe, z, first: bool) -> List[Tuple[str, np.ndarray, str]]:
        """[(name, pose, action after arriving)]; actions: '' | 'close'."""
        P = self.params
        T_g = held["T_grasp"]
        prog: List[Tuple[str, np.ndarray, str]] = []
        if first:
            prog += [("above_tool", make_T(T_g[:3, :3], [*T_g[:2, 3], P["clear_z_m"]]), ""),
                     ("grasp_tool", T_g, "close"),
                     ("lift", make_T(T_g[:3, :3], [*T_g[:2, 3], P["clear_z_m"]]), "")]
        a0 = lines[0][0]
        prog += [("over_region", make_T(R_wipe, [a0[0], a0[1], P["clear_z_m"]]), ""),
                 ("approach", make_T(R_wipe, [a0[0], a0[1], z + P["approach_m"]]), ""),
                 ("touch", make_T(R_wipe, [a0[0], a0[1], z]), "")]
        for i, (a, b) in enumerate(lines):
            if i:
                prog.append((f"line{i}", make_T(R_wipe, [a[0], a[1], z]), ""))
            for s in range(P["strokes_per_line"]):
                p = b if s % 2 == 0 else a
                prog.append((f"stroke{i}_{s}", make_T(R_wipe, [p[0], p[1], z]), ""))
        last = prog[-1][1]
        prog.append(("lift_off", make_T(R_wipe, [last[0, 3], last[1, 3], P["clear_z_m"]]), ""))
        return prog

    def _move(self, name, T, holding) -> Dict[str, Any]:
        P, b = self.params, self.robot
        ok, _ = b.servo_to(T, P["pos_tol_m"], P["rot_tol_rad"], P["max_steps"], holding)
        err = float(np.linalg.norm(b.tcp_T_base()[:3, 3] - T[:3, 3]))
        if not ok and not b.fault:
            err = settle(b, T)
            ok = err < P["pos_tol_m"]
        e = {"name": name, "reached": bool(ok), "position_error_m": round(err, 4)}
        if not ok:
            e["note"] = b.fault or f"{name} not reached ({100 * err:.1f} cm short)"
        return e

    def _run(self, prog, held) -> Tuple[List[Dict[str, Any]], bool]:
        b = self.robot
        log = []
        if not held.get("grasped"):
            grip(b, False)  # open before the first descent (skipped when already open)
        for name, T, action in prog:
            e = self._move(name, T, bool(held.get("grasped")))
            log.append(e)
            if not e["reached"]:
                self._leave(held)
                return log, False
            if action == "close":
                w = grip(b, True)
                e["finger_gap_m"] = round(w, 4)
                if w <= self.params["empty_grasp_width_m"]:
                    grip(b, False)
                    e["note"] = "nothing between the fingers"
                    self._leave(held)
                    return log, False
                held["grasped"] = True
        if not b.fault:
            joint_home(b, self.q_home, HOME_JOINT_SPEED_RAD_S, HOME_JOINT_ACC_RAD_S2)
        return log, True

    def _leave(self, held):
        """Up to the clear height and home, keeping whatever is held."""
        b = self.robot
        if b.fault:
            return
        up = b.tcp_T_base()
        if up[2, 3] < self.params["clear_z_m"]:
            up[2, 3] = self.params["clear_z_m"]
            b.servo_to(up, 0.01, 0.1, self.params["max_steps"], bool(held.get("grasped")))
        joint_home(b, self.q_home, HOME_JOINT_SPEED_RAD_S, HOME_JOINT_ACC_RAD_S2)

    def _put_back(self, held) -> List[Dict[str, Any]]:
        """The tool back where it was picked up, then home."""
        P, b = self.params, self.robot
        T_g = held["T_grasp"].copy()
        down = T_g.copy()
        down[2, 3] += 0.005
        log = [self._move("over_spot", make_T(T_g[:3, :3], [*T_g[:2, 3], P["clear_z_m"]]), True)]
        if log[-1]["reached"]:
            log.append(self._move("set_down", down, True))
        grip(b, False)
        held["grasped"] = False
        log.append(self._move("leave", make_T(T_g[:3, :3], [*T_g[:2, 3], P["clear_z_m"]]), False))
        if not b.fault:
            joint_home(b, self.q_home, HOME_JOINT_SPEED_RAD_S, HOME_JOINT_ACC_RAD_S2)
        return log
