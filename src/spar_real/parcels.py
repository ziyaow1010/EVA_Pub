"""Skill for moving soft parcels (mailer bags) between the table and a box, either way, as the instruction says:
`spar-real run --skill parcels`.

The pick-and-place agent segments an object as the depth-connected region around a point; soft parcels touching
each other in a box are one region, wider than the gripper, so nothing can be grasped. This skill works layer by
layer, and the model picks the grasp of each parcel rather than its whole outline:

    round: observe -> one model call: every parcel told apart, the uncovered ones chosen for this round, for each a
           the two ends of its long side (the grasp is always halfway between them), the destination (box or table)
           and a point there
           -> geometry measured at those pixels -> one blended program for the layer -> back home -> next round

A grasp is straight down, the fingers lined up with the alignment line and closing across it, `grasp_depth_m`
below the measured surface (never lower than the table plus the finger clearance). On the table, parcels are set
down beside each other around the model's point, on places the depth image shows to be free; into the box they are
dropped from above its rim around the model's point. The run ends when the model says every parcel is where the
instruction wants it, after `max_rounds`, or on a controller fault.
"""
from __future__ import annotations

import copy
import json
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from spar.config import ConfigError
from spar.geometry import grasp_frame, make_T, quat_xyzw_to_R
from spar.open.measure import _base_points_image
from spar.perception.scene import estimate_table_z
from spar.planning.vlm import encode_png_b64
from spar.types import to_jsonable
from spar_real.approval import describe_moves, has_gate, request_approval
from spar_real.onepass import OnePassAgent, build_program

PARAMS = {"max_rounds": 6, "max_per_round": 4,
          # how far below the measured surface in the parcel's middle the fingertips go
          "grasp_depth_m": 0.015,         # was 0.02 (2026-11-06: too low; closing pushes the fingertips ~1 cm down)
          "max_idle_rounds": 2,           # rounds in a row without a grasp attempt end the run
          "approach_clearance_m": 0.10,
          "carry_z_m": 0.30,              # TCP height for carrying: clears the box walls with a parcel hanging below
          "release_above_table_m": 0.07,  # TCP height above the table when a parcel is let go on the table
          "release_into_box_m": 0.20,     # TCP height above the table when a parcel is dropped into the box (over
                                          # the rim with the bag hanging below the fingers)
          "box_spot_spacing_m": 0.04,     # drops into the box are spread this much around the model's point
          "spot_spacing_m": 0.12, "spot_free_radius_m": 0.05, "spot_free_height_m": 0.015,
          # a pinched bag edge leaves 0.5-2 mm between the fingers (2026-10-30); only a fully closed gripper is empty
          "empty_grasp_width_m": 0.0002,
          # --- a cell sets these under `real.parcels:` (and may override any of the above there)
          # before each grasp the wrist camera looks from above the planned grasp point; the point is moved to the
          # middle of the parcel along the fingers' closing axis and its depth set from the parcel's top seen there
          "look_before_grasp": False,     # False: the whole program runs at once, blended, as planned
          "look_height_m": 0.22,          # TCP height above the table for that look
          "max_look_correction_m": 0.15,  # a larger shift means the wrong parcel was seen: keep the plan
          "raise_to_workspace_floor": False,  # a grasp below the workspace's floor is raised to it, not refused
          # destination 'right_floor' and moving the box exist only where this is set: where a parcel is let go past
          # the table's edge (base frame), and how high it is carried and let go (the hanging parcel clears the edge)
          "right_drop_xy_m": None, "right_drop_above_table_m": 0.35, "right_carry_above_table_m": 0.35,
          # moving the box itself: pinch one wall's top edge, pads this far below the rim
          "box_rim_depth_m": 0.03, "box_set_above_table_m": 0.01, "box_carry_above_rim_m": 0.10}

SYSTEM = (
    "You move soft parcels (plastic mailer bags) between the table and a box with a robot arm, as the instruction "
    "says: from the table into the box, or out of the box onto the table. The box is transparent. The image is "
    "{w} pixels wide and {h} high; points are [u, v] with u to the right and v downward from the top-left "
    "corner.\n\n"
    "1. Tell every parcel still to be moved apart from the others. They look alike: separate them by their "
    "outlines, folds, seams, labels and shading. Count them, including parcels only partly visible under others.\n"
    "2. Choose the parcels to move now: only parcels not covered by another one, in an order where taking one "
    "does not pull or bury the next. At most {max_per_round}. After them the arm returns and you see the scene "
    "again.\n"
    "3. Grasp. The robot always grasps a parcel in its MIDDLE: never at a corner, tip, peak or flap. For each "
    "parcel mark ends: two points on the parcel at the two ends of its long side (its length), on the parcel's "
    "own visible surface. The robot grasps exactly halfway between them, straight down, with the fingers lined "
    "up along the length and pinching the bag there. So mark the true ends of that parcel's long side, such "
    "that their midpoint lies on the same parcel and is not covered by another one.\n"
    "4. destination: 'box' or 'table'. place_point: for the box, a point in the middle of the box's inside (on "
    "its floor or on parcels already in it), away from its walls: parcels are dropped in there from above the "
    "rim; for the table, a point on the free table with nothing within 15 cm: parcels are set down next to each "
    "other around it.\n"
    "5. done: true only when every parcel the instruction names is at its destination (then parcels_to_pick is "
    "empty).\n"
    "Be brief."
)

ONE_PASS_NOTE = (
    "ONE PASS: you get one answer and the robot runs it once; nothing is looked at again. Put EVERY parcel still "
    "to be moved into parcels_to_pick, in an order where taking one does not pull or bury the next (uncovered "
    "ones first, the ones underneath after them, assuming the ones above are gone by then)."
)

_PT = {"type": "array", "items": {"type": "number"}}
SCHEMA = {
    "type": "object",
    "properties": {
        "observation": {"type": "string"},
        "parcels_left": {"type": "integer"},
        "done": {"type": "boolean"},
        "destination": {"type": "string", "enum": ["box", "table"]},
        "parcels_to_pick": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "description": {"type": "string"},
                           "ends": {"type": "array", "items": _PT}, "reason": {"type": "string"}},
            "required": ["id", "description", "ends", "reason"],
            "additionalProperties": False}},
        "place_point": _PT,
    },
    "required": ["observation", "parcels_left", "done", "destination", "parcels_to_pick", "place_point"],
    "additionalProperties": False,
}

# a cell with a floor drop (`right_drop_xy_m`): one more destination, one per parcel, and moving the box
SYSTEM_FLOOR = SYSTEM.replace(
    "4. destination: 'box' or 'table'. place_point:",
    "4. destination: 'box', 'table' or 'right_floor' (off the table's right edge, image right, onto the floor; "
    "place_point is then ignored: give any point). Each parcel in parcels_to_pick has its own destination (the "
    "top-level destination is the main one); the instruction may send different parcels to different places. "
    "place_point:").replace(
    "5. done:",
    "6. move_box: true only if the instruction says to move the box itself (after the parcels). Then box_wall_ends: "
    "two points on the TOP EDGE of one box wall (the wall nearest the table's middle, not a wall at the table "
    "edge), at its two ends; the gripper pinches that wall's top edge in its middle, one finger inside, one "
    "outside. box_place_point: the free table point where that wall's middle goes. Otherwise move_box false and "
    "both lists empty.\n"
    "5. done:")
SCHEMA_FLOOR = copy.deepcopy(SCHEMA)
_DEST = {"type": "string", "enum": ["box", "table", "right_floor"]}
SCHEMA_FLOOR["properties"].update(destination=_DEST, move_box={"type": "boolean"},
                                  box_wall_ends={"type": "array", "items": _PT}, box_place_point=_PT)
SCHEMA_FLOOR["required"] += ["move_box", "box_wall_ends", "box_place_point"]
_ITEM = SCHEMA_FLOOR["properties"]["parcels_to_pick"]["items"]
_ITEM["properties"]["destination"] = _DEST
_ITEM["required"].append("destination")


def closing_axis(align_xy: np.ndarray) -> np.ndarray:
    """Horizontal line the fingers close along: across the alignment line."""
    d = np.asarray(align_xy[:2], float)
    d = d / (np.linalg.norm(d) + 1e-12)
    return np.array([-d[1], d[0], 0.0])


def grasp_pose(surface_xyz, align_xy, table_z: float, R_nominal: np.ndarray, grasp_depth_m: float,
               finger_table_clearance_m: float) -> np.ndarray:
    """Straight-down grasp below a surface point, fingers lined up with align_xy."""
    p = np.asarray(surface_xyz, float).copy()
    p[2] = max(p[2] - grasp_depth_m, table_z + finger_table_clearance_m)
    return make_T(grasp_frame(np.array([0.0, 0.0, -1.0]), closing_axis(align_xy), R_nominal), p)


def local_surface(pb: np.ndarray, uv, radius_m: float = 0.03) -> Optional[Dict[str, Any]]:
    """Surface point at a pixel of a base-frame point image (median of a 5x5 window) and the horizontal long
    direction of the surface within radius_m. None without valid depth there."""
    h, w = pb.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return None
    win = pb[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3].reshape(-1, 3)
    win = win[np.isfinite(win).all(1)]
    if not len(win):
        return None
    xyz = np.median(win, axis=0)
    r = int(np.ceil(3 * radius_m / 0.002))  # pixels around it that can be within radius_m (about 2 mm a pixel)
    near = pb[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].reshape(-1, 3)
    near = near[np.isfinite(near).all(1)]
    near = near[np.linalg.norm(near - xyz, axis=1) < radius_m]
    out: Dict[str, Any] = {"xyz_m": xyz}
    if len(near) >= 20:
        c = near[:, :2] - near[:, :2].mean(0)
        out["long_xy"] = np.linalg.svd(c, full_matrices=False)[2][0]
    return out


def pixel_on_table(cam, uv, table_z: float) -> Optional[np.ndarray]:
    """Base-frame xy where the camera ray through a geometry-image pixel meets the table plane."""
    K = cam.rgb_intrinsics
    d = cam.T_base_camera[:3, :3] @ np.array([(uv[0] - K.cx) / K.fx, (uv[1] - K.cy) / K.fy, 1.0])
    o = cam.T_base_camera[:3, 3]
    if abs(d[2]) < 1e-9 or (table_z - o[2]) / d[2] <= 0:
        return None
    return (o + (table_z - o[2]) / d[2] * d)[:2]


def free_spots(centre_xy, spacing: float) -> List[np.ndarray]:
    """Candidate set-down places around a centre: the centre, then a ring of 8, then a ring of 16."""
    c = np.asarray(centre_xy, float)
    out = [c]
    for ring in (1, 2):
        for i in range(8 * ring):
            a = 2 * np.pi * i / (8 * ring)
            out.append(c + ring * spacing * np.array([np.cos(a), np.sin(a)]))
    return out


def cell_params(real: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """PARAMS with this cell's values (`real.parcels`)."""
    own = (real or {}).get("parcels") or {}
    unknown = sorted(set(own) - set(PARAMS))
    if unknown:
        raise ConfigError(f"real.parcels: unknown keys {unknown}")
    return {**PARAMS, **own}


class ParcelAgent(OnePassAgent):
    """The parcel skill; execution, home and gripper handling are OnePassAgent's."""

    params = PARAMS
    one_pass = False  # True: one look, one answer with every parcel, one program, end (no looking again,
                      # no empty-grasp skipping); the claim is then 'not verified'

    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        P = self.params = cell_params(self.cfg.real)
        floor = P["right_drop_xy_m"] is not None
        t0 = time.monotonic()
        tr: Dict[str, Any] = {"instruction": instruction, "task_id": task_id, "agent": "parcel_skill", "usage": {},
                              "timing_s": {}, "rounds": [], "steps": [], "attempts": [], "claimed_success": None,
                              "failure_category": None}
        self.T_home = self.robot.tcp_T_base()
        self.q_home = list(self.robot.arm.get_servo_angle(is_radian=True)[1][:6])
        R_nom = quat_xyzw_to_R(self.cfg.robot.nominal_tool_quat_xyzw)
        used: List[np.ndarray] = []  # set-down places taken so far
        idle = 0
        last: Optional[str] = None
        may_move = self.robot._motion_enabled or has_gate(self.robot)  # with a plan gate: enabled once approved
        rounds = P["max_rounds"] if may_move and not self.one_pass else 1  # a dry run plans one
        per_round = 99 if self.one_pass else P["max_per_round"]
        self.act_on_checks = not self.one_pass
        for n in range(rounds):
            rnd: Dict[str, Any] = {"round": n}
            tr["rounds"].append(rnd)
            obs = self._observe_for_planner()
            rnd["observation"] = self.rec.save_observation(obs, f"round{n}")
            cam = obs.cameras["side"]
            img = cam.rgb_hires if cam.rgb_hires is not None else cam.rgb
            k = img.shape[1] / cam.rgb.shape[1]
            table_z = estimate_table_z(obs)
            text = f"Instruction: {instruction}"
            if last:
                text += f"\n\nLast round: {last}"
            t = time.monotonic()
            system = (SYSTEM_FLOOR if floor else SYSTEM).format(w=img.shape[1], h=img.shape[0], max_per_round=per_round)
            if self.one_pass:
                system += "\n\n" + ONE_PASS_NOTE
            data, usage = self.planner._ask(system, [encode_png_b64(img)], text,
                                            SCHEMA_FLOOR if floor else SCHEMA)
            tr["timing_s"][f"plan_r{n}"] = time.monotonic() - t
            self._add_usage(tr, usage)
            rnd["answer"] = data
            if data is None:
                return self._done(tr, t0, None, "infrastructure_failure", "a model call failed")
            if data["done"] or not data["parcels_to_pick"]:
                return self._done(tr, t0, bool(data["done"]), None if data["done"] else
                                  "relation_or_planning_error", "" if data["done"] else "nothing chosen to pick")
            pb = _base_points_image(cam)
            dest0 = data["destination"]
            uv_place = (data["place_point"][0] / k, data["place_point"][1] / k)
            place = local_surface(pb, uv_place)
            place_xy = place["xyz_m"][:2] if place is not None else pixel_on_table(cam, uv_place, table_z)
            if place_xy is None and any(p.get("destination", dest0) == "box" for p in data["parcels_to_pick"]):  # the box is clear plastic: its floor may give no depth; the table plane does
                return self._done(tr, t0, False, "depth_or_transform_error", "place_point is not on the table")
            moves, marks, refused = [], {}, []
            for p in data["parcels_to_pick"][:per_round]:
                dest = p.get("destination", dest0)
                step = {"step": len(tr["steps"]), "round": n, "pick": p["id"], "place": dest,
                        "attempts": [], "claimed_success": None,
                        "failure_category": None}
                tr["steps"].append(step)
                T_pick, why = self._grasp(pb, p, k, table_z, R_nom)
                if T_pick is not None and self.robot.workspace and P["raise_to_workspace_floor"]:
                    T_pick[2, 3] = max(T_pick[2, 3], self.robot.workspace["z"][0])
                spot = (np.array(P["right_drop_xy_m"]) if dest == "right_floor" and T_pick is not None
                        else self._spot(pb, place_xy, table_z, used, into_box=dest == "box"))
                if T_pick is None or spot is None:
                    step.update(claimed_success=False, failure_category="segmentation_error",
                                detail=why or f"no free place on the {dest}")
                    refused.append(step["detail"])
                    continue
                used.append(spot)
                rel = {"box": P["release_into_box_m"], "right_floor": P["right_drop_above_table_m"]}.get(
                    dest, P["release_above_table_m"])
                T_place = make_T(T_pick[:3, :3], [spot[0], spot[1], table_z + rel])
                if not (self.robot._in_workspace(T_pick) and self.robot._in_workspace(T_place)):
                    step.update(claimed_success=False, failure_category="manipulation_pose_error",
                                detail=f"outside the workspace: grasp {T_pick[:3, 3].round(3).tolist()} "
                                       f"{self.robot._in_workspace(T_pick)}, place {T_place[:3, 3].round(3).tolist()} "
                                       f"{self.robot._in_workspace(T_place)}")
                    continue
                step["grasp_xyz"] = T_pick[:3, 3].round(3).tolist()
                step["place_xyz"] = T_place[:3, 3].round(3).tolist()
                marks[p["id"]] = list(np.mean([[c / k for c in e] for e in p["ends"][:2]], axis=0))
                moves.append({"step": step["step"], "pick": T_pick, "place": T_place,
                              "approach_clearance_m": P["approach_clearance_m"],
                              "transport_clearance_m": max(
                                  (table_z + P["right_carry_above_table_m"]) if dest == "right_floor" else P["carry_z_m"],
                                  T_place[2, 3]) - max(T_pick[2, 3], T_place[2, 3]),
                              "empty_grasp_width_m": P["empty_grasp_width_m"]})
            if data.get("move_box") and len(data.get("box_wall_ends") or []) == 2 and len(data.get("box_place_point") or []) == 2:
                self._cam = cam
                bm = self._box_move(pb, data, k, table_z, R_nom, tr, n)
                if isinstance(bm, dict):
                    moves.append(bm)
                    marks["box_wall"] = list(np.mean([[c / k for c in e] for e in data["box_wall_ends"][:2]], axis=0))
            rnd["overlay"] = self.rec.save_overlay(cam.rgb, {}, marks, f"grasps_r{n}")
            if not moves:
                idle += 1
                last = "no chosen parcel could be grasped: " + "; ".join(
                    s.get("detail", "") for s in tr["steps"] if s.get("round") == n)
                if idle >= P["max_idle_rounds"]:
                    return self._done(tr, t0, False, "manipulation_pose_error",
                                      f"{idle} rounds without a graspable parcel: {last}")
                continue
            idle = 0
            if has_gate(self.robot):
                what = {p["id"]: p["description"] for p in data["parcels_to_pick"]}
                names = [tr["steps"][m["step"]] for m in moves]
                plan = describe_moves(
                    self.robot, build_program(moves, self.T_home), "parcels", says=data["observation"],
                    targets=[f"{s['pick']} {what.get(s['pick'], '')} -> {s['place']}" for s in names],
                    overlay=str(self.rec.dir / rnd["overlay"]) if rnd["overlay"] else None)
                plan["warnings"] += [f"不抓：{s['pick']}（{s['detail']}）" for s in tr["steps"]
                                     if s["round"] == n and s.get("detail")]
                if P["look_before_grasp"]:
                    plan["warnings"].append(f"抓取前腕部相机会再看一次，抓取点最多移动 "
                                            f"{100 * P['max_look_correction_m']:.0f} cm")
                request_approval(self.robot, plan)
            t = time.monotonic()
            self.look_height_m, self.max_look_correction_m = P["look_height_m"], P["max_look_correction_m"]
            self.look_grasp_depth_m = P["grasp_depth_m"]  # a parcel's top seen from above sets the grasp depth
            if P["look_before_grasp"]:
                events, held, aborted = self._execute_looking(moves, table_z, tr)
            else:  # one blended program, as planned from the side camera
                events, held, aborted = self._execute(build_program(moves, self.T_home), moves)
            tr["timing_s"][f"execution_r{n}"] = time.monotonic() - t
            rnd["events"] = self.rec.write_events(events, f"round{n}")
            for m in moves:
                st = tr["steps"][m["step"]]
                st["held"] = held.get(m["step"])
                st["claimed_success"] = None if held.get(m["step"]) else False  # judged by the next look
                if not held.get(m["step"]):
                    st["failure_category"] = "grasp_failure" if m["step"] in held else "unreachable_or_collision"
            got = [tr["steps"][m["step"]]["pick"] for m in moves if held.get(m["step"])]
            missed = [tr["steps"][m["step"]]["pick"] for m in moves if not held.get(m["step"])]
            last = (f"carried to {dest0}/per-parcel: {got or 'none'}; the gripper closed on nothing for: {missed or 'none'}"
                    + (f"; not attempted: {'; '.join(refused)}" if refused else "")
                    + (f"; stopped: {aborted}" if aborted else "") + ". Parcels may have shifted.")
            if self.robot.fault:
                return self._done(tr, t0, False, "unreachable_or_collision", aborted or self.robot.fault)
            if self.one_pass:  # ran once; not looked at again
                return self._done(tr, t0, None, None, "one pass: ran once, not checked")
        return self._done(tr, t0, False, "timeout", f"not done after {rounds} rounds")

    # --------------------------------------------------------------------------------------------- geometry
    def _grasp(self, pb, p, k, table_z, R_nom) -> Tuple[Optional[np.ndarray], str]:
        """Straight-down grasp in the middle of the parcel: halfway between the two ends the model marked, the
        fingers lined up with the line between them."""
        ends = [e for e in p["ends"][:2] if len(e) == 2]
        if len(ends) != 2:
            return None, f"{p['id']}: needs two ends"
        uv = [(e[0] / k, e[1] / k) for e in ends]
        a, b = (local_surface(pb, x, radius_m=0.01) for x in uv)
        for f in (0.1, 0.2, 0.3):  # an end at the image edge / on a dark fold has no depth: pull both ends inwards
            if a is not None and b is not None:
                break
            m = np.mean(uv, axis=0)
            a, b = (local_surface(pb, tuple(np.asarray(x) + f * (m - np.asarray(x))), radius_m=0.01) for x in uv)
        if a is None or b is None:
            return None, f"{p['id']}: no valid depth at an end"
        align = b["xyz_m"][:2] - a["xyz_m"][:2]
        if np.linalg.norm(align) < 0.02:
            return None, f"{p['id']}: the two ends are less than 2 cm apart"
        mid = local_surface(pb, np.mean(uv, axis=0), radius_m=0.01)  # the surface in the middle, as seen
        surface = mid["xyz_m"] if mid is not None else (a["xyz_m"] + b["xyz_m"]) / 2
        if np.linalg.norm(surface[:2] - (a["xyz_m"][:2] + b["xyz_m"][:2]) / 2) > 0.5 * np.linalg.norm(align):
            surface = (a["xyz_m"] + b["xyz_m"]) / 2  # the middle pixel shows something far away: use the ends
        return grasp_pose(surface, align, table_z, R_nom, self.params["grasp_depth_m"],
                          self.cfg.perception.finger_table_clearance_m), ""

    def _box_move(self, pb, data, k, table_z, R_nom, tr, n):
        """Pick the box by one wall's top edge (marked by the model) and set it down at box_place_point."""
        P = self.params
        step = {"step": len(tr["steps"]), "round": n, "pick": "box", "place": "table_right", "attempts": [],
                "claimed_success": None, "failure_category": None}
        tr["steps"].append(step)
        T_pick, why = self._grasp(pb, {"id": "box_wall", "ends": data["box_wall_ends"]}, k, table_z, R_nom)
        if T_pick is None:
            step.update(claimed_success=False, failure_category="segmentation_error", detail=why)
            return None
        pts = pb.reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(1)]
        near = pts[np.linalg.norm(pts[:, :2] - T_pick[:2, 3], axis=1) < 0.03]
        if len(near) < 20:
            step.update(claimed_success=False, failure_category="segmentation_error", detail="no depth at the wall")
            return None
        rim_z = float(np.percentile(near[:, 2], 97))
        T_pick[2, 3] = rim_z - P["box_rim_depth_m"]
        uvp = (data["box_place_point"][0] / k, data["box_place_point"][1] / k)
        xy = None
        loc = local_surface(pb, uvp)
        if loc is not None:
            xy = loc["xyz_m"][:2]
        else:
            xy = pixel_on_table(self._cam, uvp, table_z)
        if xy is None:
            step.update(claimed_success=False, failure_category="segmentation_error", detail="box_place_point: no depth")
            return None
        hang = T_pick[2, 3] - table_z  # the box's bottom is this far below the TCP's grip height above the table
        T_place = make_T(T_pick[:3, :3], [xy[0], xy[1], table_z + hang + P["box_set_above_table_m"]])
        if not (self.robot._in_workspace(T_pick) and self.robot._in_workspace(T_place)):
            step.update(claimed_success=False, failure_category="manipulation_pose_error",
                        detail=f"box outside the workspace: grasp {T_pick[:3, 3].round(3).tolist()}, "
                               f"place {T_place[:3, 3].round(3).tolist()}")
            return None
        step["grasp_xyz"] = T_pick[:3, 3].round(3).tolist()
        step["place_xyz"] = T_place[:3, 3].round(3).tolist()
        step["rim_z"] = round(rim_z, 3)
        carry = rim_z + P["box_carry_above_rim_m"] + (rim_z - table_z)
        return {"step": step["step"], "pick": T_pick, "place": T_place,
                "approach_clearance_m": P["approach_clearance_m"],
                "transport_clearance_m": max(carry - max(T_pick[2, 3], T_place[2, 3]), 0.0),
                "empty_grasp_width_m": P["empty_grasp_width_m"]}

    def _spot(self, pb, centre_xy, table_z, used, into_box: bool = False) -> Optional[np.ndarray]:
        P = self.params
        if into_box:  # parcels may pile up in the box: only spread the drops a little around the point
            spots = free_spots(centre_xy, P["box_spot_spacing_m"])[:9]
            return spots[sum(1 for u in used if np.linalg.norm(u - np.asarray(centre_xy)) < 0.1) % len(spots)]
        pts = pb.reshape(-1, 3)
        pts = pts[np.isfinite(pts).all(1)]
        tall = pts[pts[:, 2] > table_z + P["spot_free_height_m"]]
        for c in free_spots(centre_xy, P["spot_spacing_m"]):
            if any(np.linalg.norm(c - u) < 0.9 * P["spot_spacing_m"] for u in used):
                continue
            if (np.linalg.norm(tall[:, :2] - c, axis=1) < P["spot_free_radius_m"]).sum() > 20:
                continue
            T = make_T(np.eye(3), [c[0], c[1], table_z + P["release_above_table_m"]])
            if self.robot._in_workspace(T):
                return c
        return None
