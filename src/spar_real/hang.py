"""General skill: hang an object on a hook or peg by a loop on it (a handle, ring, strap or hole):
`spar-real run --skill hang`, in one pass. The instruction says what (a mug on a mug tree, a bag on a hook, ...).

The model only marks points; the loop-to-peg geometry is computed:

    grasp       : where the object is grasped, from above
    close_along : a second point; the fingers close along the line from grasp to it (across the part grasped)
    loop_outer  : the outermost point of the loop, halfway up it
    peg_tip     : the free end of the hook or peg
    peg_root    : where it leaves its support

The loop's opening lies just inside loop_outer, and the loop points from the grasp toward loop_outer. While
held, the opening keeps its offset from the tool. The object is turned about the vertical so that the loop points
across the peg (the peg then passes through the opening), brought with the opening just outside and above the peg
tip, slid along the peg axis past the tip, lowered so the loop rests on the peg, and released; the fingers leave
straight up. One model call, one program.
"""
from __future__ import annotations

import json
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
from spar_real.parcels import local_surface, pixel_on_table

PARAMS = {"grasp_depth_m": 0.02,           # fingertips below the surface at the grasp point
          "loop_hole_inset_m": 0.02,       # opening centre inside the loop's outermost point
          "above_peg_m": 0.015,            # opening centre above the peg axis while threading
          "outside_tip_m": 0.05,           # start of the threading move, beyond the tip along the peg
          "past_tip_m": 0.035,             # how far the opening goes onto the peg past its tip
          "drop_m": 0.025,                 # lowered onto the peg before releasing
          "clear_z_m": 0.32,               # TCP height for carrying and leaving
          "release_up_m": 0.07,            # straight up after releasing (the fingers leave the object)
          "pos_tol_m": 0.006, "rot_tol_rad": 0.08, "max_steps": 200,
          "empty_grasp_width_m": 0.0015,
          # measured points are checked before planning; a point on a thin dark peg can fall on the background
          # behind it (2026-11-02: a 7 cm peg measured 25 cm). On a problem the model marks again, once.
          "peg_length_m": (0.03, 0.15), "max_loop_from_grasp_m": 0.20, "mark_attempts": 2,
          # rounds: hang, back home, look; the next round's answer says whether it hangs, else it tries again
          # from the new image (2026-11-02: one pass dropped the mug on the tree's base; the user wants rounds)
          "max_rounds": 3}   # a pinched thin wall reads about 3 mm, an empty gripper 0

SYSTEM = (
    "A robot arm will hang an object on a hook or peg by a loop on the object (a handle, ring, strap or hole), "
    "as the instruction says. The image is {w} pixels wide and {h} high; points are [u, v] with u to the right "
    "and v downward from the top-left corner. Mark five points, each on the visible surface of the thing itself "
    "(not on the background behind it):\n"
    "- grasp: where the gripper takes the object from above, on a part narrower than 8 cm that holds the object "
    "firmly, on the far side of the object from the loop.\n"
    "- close_along: a second point on the object; the fingers close along the horizontal line from grasp toward "
    "it, so that line must cross the part being grasped.\n"
    "- loop_outer: the outermost point of the loop, halfway up it.\n"
    "- peg_tip: the free end of the hook or peg: choose a free one, reachable, whose tip points away from its "
    "support and has room below it for the object to hang.\n"
    "- peg_root: on that same hook or peg, where it leaves its support.\n"
    "- done: true when the object already hangs on a hook or peg as the instruction asks (then the points are "
    "not used: repeat any). Judge it from the image: the loop around the peg and the object clear of the table.\n"
    "Be brief."
)
_PT = {"type": "array", "items": {"type": "number"}}
SCHEMA = {
    "type": "object",
    "properties": {"observation": {"type": "string"}, "grasp": _PT, "close_along": _PT, "loop_outer": _PT,
                   "peg_tip": _PT, "peg_root": _PT, "possible": {"type": "boolean"}, "done": {"type": "boolean"}},
    "required": ["observation", "grasp", "close_along", "loop_outer", "peg_tip", "peg_root", "possible", "done"],
    "additionalProperties": False,
}


def hang_program(grasp: np.ndarray, close_along: np.ndarray, loop_outer: np.ndarray, peg_tip: np.ndarray,
                 peg_root: np.ndarray, R_nominal: np.ndarray, P: Dict[str, Any]
                 ) -> Tuple[List[Tuple[str, np.ndarray]], Dict[str, Any]]:
    """Waypoints (name, TCP pose) and the numbers they come from. Base frame, metres.

    The grasp is straight down at `grasp`, the fingers closing along grasp -> close_along. The loop points along
    h = grasp -> loop_outer (horizontal); its opening O is loop_outer moved back along h by the inset. Turning the
    held object by theta about the vertical through the tool keeps the tool-to-opening offset rigid; theta makes
    h perpendicular to the peg."""
    h = loop_outer[:2] - grasp[:2]
    h = h / np.linalg.norm(h)
    c = close_along[:2] - grasp[:2]
    c = c / np.linalg.norm(c) if np.linalg.norm(c) > 1e-3 else h
    T_grasp = make_T(grasp_frame(np.array([0.0, 0.0, -1.0]), np.r_[c, 0.0], R_nominal),
                     [grasp[0], grasp[1], grasp[2] - P["grasp_depth_m"]])
    O = np.r_[loop_outer[:2] - P["loop_hole_inset_m"] * h, loop_outer[2]]
    off = O - T_grasp[:3, 3]  # tool -> opening, rigid while held
    u = peg_root - peg_tip
    u = u / np.linalg.norm(u)  # along the peg, toward the trunk
    u_xy = u[:2] / (np.linalg.norm(u[:2]) + 1e-12)
    # the loop has to point across the peg: of the two directions, the smaller turn
    best = None
    for side in (1.0, -1.0):
        target = side * np.array([-u_xy[1], u_xy[0]])
        theta = float(np.arctan2(h[0] * target[1] - h[1] * target[0], h @ target))
        if best is None or abs(theta) < abs(best):
            best = theta
    Rz = Rotation.from_euler("z", best).as_matrix()
    off_r = Rz @ off
    R_held = Rz @ T_grasp[:3, :3]

    def tool_for(opening):  # TCP pose that puts the (turned) loop opening at `opening`
        return make_T(R_held, opening - off_r)

    lift = P["above_peg_m"] * np.array([0.0, 0.0, 1.0])
    start = peg_tip - P["outside_tip_m"] * u + lift
    on = peg_tip + P["past_tip_m"] * u + lift
    down = on - np.array([0.0, 0.0, P["drop_m"]])
    T_start = tool_for(start)
    wps = [("above_grasp", make_T(T_grasp[:3, :3], [T_grasp[0, 3], T_grasp[1, 3], P["clear_z_m"]])),
           ("grasp", T_grasp),
           ("lift", make_T(T_grasp[:3, :3], [T_grasp[0, 3], T_grasp[1, 3], P["clear_z_m"]])),
           ("over_peg", make_T(R_held, [T_start[0, 3], T_start[1, 3], P["clear_z_m"]])),
           ("align", T_start),
           ("thread", tool_for(on)),
           ("lower", tool_for(down))]
    up = tool_for(down)
    up[2, 3] += P["release_up_m"]
    wps.append(("release_up", up))
    info = {"loop_dir_xy": h.round(3).tolist(), "closing_dir_xy": c.round(3).tolist(), "peg_dir": u.round(3).tolist(), "turn_deg": round(np.degrees(best), 1),
            "opening_xyz": O.round(3).tolist(), "tool_to_opening_m": off.round(3).tolist()}
    return wps, info


def point_problems(pts: Dict[str, np.ndarray], P: Dict[str, Any]) -> List[str]:
    """What is implausible about the measured points, written for the model to correct."""
    out = []
    peg = float(np.linalg.norm(pts["peg_root"] - pts["peg_tip"]))
    lo, hi = P["peg_length_m"]
    if not lo <= peg <= hi:
        out.append(f"peg_tip and peg_root measured {100 * peg:.0f} cm apart, but a hook or peg is "
                   f"{100 * lo:.0f}-{100 * hi:.0f} cm long: one of them probably fell on the background behind the "
                   f"peg. Mark both on the peg itself, a little inside its ends.")
    loop = float(np.linalg.norm(pts["loop_outer"][:2] - pts["grasp"][:2]))
    if loop > P["max_loop_from_grasp_m"]:
        out.append(f"loop_outer is {100 * loop:.0f} cm from grasp: mark it on the loop itself.")
    return out


def foreground_point(pb: np.ndarray, cam_xyz: np.ndarray, uv, half: int = 4, layer_m: float = 0.015
                     ) -> Optional[np.ndarray]:
    """The surface point at a pixel on a thin part (a handle, a peg): of the points in a (2*half+1)^2 window, only
    those within layer_m of the one nearest the camera, so the background behind the part does not pull the
    point away (a 5x5 median put a handle 3.5 cm too low, 2026-11-02)."""
    h, w = pb.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return None
    win = pb[max(v - half, 0):v + half + 1, max(u - half, 0):u + half + 1].reshape(-1, 3)
    win = win[np.isfinite(win).all(1)]
    if not len(win):
        return None
    r = np.linalg.norm(win - cam_xyz, axis=1)
    return np.median(win[r <= r.min() + layer_m], axis=0)


class HangAgent(OnePassAgent):
    params = PARAMS

    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        """Rounds of: look (is it hanging already?) -> mark -> measure -> hang -> home. The last look only checks."""
        P = self.params
        t0 = time.monotonic()
        tr: Dict[str, Any] = {"instruction": instruction, "task_id": task_id, "agent": "hang", "usage": {},
                              "timing_s": {}, "rounds": [], "steps": [], "attempts": [], "claimed_success": None,
                              "failure_category": None}
        self.T_home = self.robot.tcp_T_base()
        self.q_home = list(self.robot.arm.get_servo_angle(is_radian=True)[1][:6])
        rounds = P["max_rounds"] + 1 if self.robot._motion_enabled else 1  # a dry run plans one round
        last: Optional[str] = None
        for n in range(rounds):
            rnd: Dict[str, Any] = {"round": n}
            tr["rounds"].append(rnd)
            obs = self._observe_for_planner()
            rnd["observation"] = self.rec.save_observation(obs, f"round{n}")
            out = self._round(n, instruction, last, obs, rnd, tr)
            if out[0] == "done":
                return self._done(tr, t0, True, None)
            if out[0] == "stop":
                return self._done(tr, t0, out[1], out[2], out[3])
            last = out[1]
        detail = "not hanging after the last round" if rounds > 1 else "dry run: one round planned"
        return self._done(tr, t0, False if rounds > 1 else None, "manipulation_pose_error" if rounds > 1 else None,
                          detail)

    def _round(self, n, instruction, last, obs, rnd, tr) -> Tuple:
        """('done',) | ('stop', claimed, failure, detail) | ('next', what happened, for the next look)."""
        P = self.params
        cam = obs.cameras["side"]
        img = cam.rgb_hires if cam.rgb_hires is not None else cam.rgb
        k = img.shape[1] / cam.rgb.shape[1]
        pb = _base_points_image(cam)
        base = f"Instruction: {instruction}\nRound {n}." + (f" Last round: {last}" if last else "")
        text, rnd["marks"] = base, []
        for attempt in range(P["mark_attempts"]):
            t = time.monotonic()
            data, usage = self.planner._ask(SYSTEM.format(w=img.shape[1], h=img.shape[0]), [encode_png_b64(img)],
                                            text, SCHEMA)
            tr["timing_s"][f"plan_r{n}_{attempt}"] = time.monotonic() - t
            self._add_usage(tr, usage)
            rnd["answer"] = data
            if data is None:
                return ("stop", None, "infrastructure_failure", "the model call failed")
            if data["done"]:
                return ("done",)
            if not data["possible"]:
                return ("stop", False, "unsupported", data["observation"])
            if n == P["max_rounds"]:
                return ("stop", False, "manipulation_pose_error", f"not hanging after {n} rounds")
            pts, marks, missing = {}, {}, []
            for name in ("grasp", "close_along", "loop_outer", "peg_tip", "peg_root"):
                uv = (data[name][0] / k, data[name][1] / k)
                marks[name] = list(uv)
                if name in ("loop_outer", "peg_tip", "peg_root"):  # thin parts: the nearest layer only
                    xyz = foreground_point(pb, cam.T_base_camera[:3, 3], uv)
                else:
                    m = local_surface(pb, uv, radius_m=0.01)
                    xyz = None if m is None else m["xyz_m"]
                if xyz is None:
                    missing.append(name)
                else:
                    pts[name] = xyz
            rnd["overlay"] = self.rec.save_overlay(cam.rgb, {}, marks, f"marks_r{n}_{attempt}")
            # a thin dark peg's tip often has no depth of its own (the background behind it is measured):
            # the tip is on the camera ray through its pixel, at about the root's height (pegs are near level)
            if "peg_root" in pts and ("peg_tip" in missing or point_problems(pts, P)):
                xy = pixel_on_table(cam, marks["peg_tip"], float(pts["peg_root"][2]))
                if xy is not None:
                    trial = dict(pts, peg_tip=np.r_[xy, pts["peg_root"][2]])
                    if "grasp" in trial and "loop_outer" in trial and not point_problems(trial, P):
                        pts, missing = trial, [m for m in missing if m != "peg_tip"]
                        rnd["peg_tip_from_ray"] = True
            problems = [f"no depth at {', '.join(missing)}: mark it on the thing itself, away from its edges."] \
                if missing else point_problems(pts, P)
            rnd["points_m"] = {nm: np.round(p, 3).tolist() for nm, p in pts.items()}
            rnd["marks"].append({"answer": data, "points_m": rnd["points_m"], "problems": problems})
            if not problems:
                break
            text = (base + f"\n\nYour last points: {json.dumps({nm: data[nm] for nm in marks})}\n"
                    "They could not be used:\n- " + "\n- ".join(problems) + "\nMark the points again.")
        else:
            return ("next", "the points could not be measured: " + "; ".join(problems))
        wps, info = hang_program(pts["grasp"], pts["close_along"], pts["loop_outer"], pts["peg_tip"], pts["peg_root"],
                                 quat_xyzw_to_R(self.cfg.robot.nominal_tool_quat_xyzw), P)
        rnd["geometry"] = info
        rnd["program"] = [{"name": nm, "xyz": T[:3, 3].round(3).tolist()} for nm, T in wps]
        bad = [nm for nm, T in wps if not self.robot._in_workspace(T)]
        if bad:
            return ("next", f"the plan for that peg left the workspace at {bad}: choose another peg")
        t = time.monotonic()
        rnd["execution"], held = self._execute_hang(wps)
        tr["timing_s"][f"execution_r{n}"] = time.monotonic() - t
        if self.robot.fault:
            return ("stop", False, "unreachable_or_collision", self.robot.fault)
        if not held:
            return ("next", "the gripper closed on nothing at the grasp point: grasp the object elsewhere")
        stopped = [e["name"] for e in rnd["execution"] if not e.get("reached", True)]
        return ("next", f"stopped at {stopped[0]}" if stopped else
                "the object was hung and released; look whether it hangs on the peg or fell")

    def _execute_hang(self, wps) -> Tuple[List[Dict[str, Any]], bool]:
        P, b = self.params, self.robot
        log, held = [], False
        grip(b, False)  # the fingers must be open before the first descent (skipped when they already are)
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
            if name == "grasp":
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
