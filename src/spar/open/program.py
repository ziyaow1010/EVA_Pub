"""Waypoint programs: the open agent's action format.

A program is an ordered list of tool waypoints. Each waypoint says where the tool point goes (base frame, metres),
how the gripper is oriented (approach direction = where the fingers point; closing axis = the line along which the
fingers close), and what the gripper does after arriving. The arm moves in straight lines between waypoints. How
many waypoints there are and how each is computed is the agent's decision.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.backends.base import RobotBackend
from spar.geometry import grasp_frame, make_T
from spar.perception.grounding import reach_margin
from spar.skills.base import Execution

REACH_SLACK_M = 0.05
# arrival tolerance (position m, rotation rad) by the precision the agent asks for
PRECISION = {"fine": (0.004, 0.08), "coarse": (0.02, 0.2)}
EXEC_PARAMS = {"max_steps_per_segment": 120, "gripper_steps": 15,
               "empty_grasp_width_m": 0.004,
               # a segment ends early when the tool stops getting closer (a part reached its stop, or contact)
               "stall_window_steps": 10, "stall_min_progress_m": 0.003, "stall_min_progress_rad": 0.03,
               # until_blocked: how far past the given point the tool keeps going when nothing stops it
               "until_blocked_extra_m": 0.10,
               # a move that ends this close to its target was not stopped by anything: the servo just settled
               "resistance_min_error_m": 0.01}

WAYPOINT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "purpose": {"type": "string"},
        "position_m": {"type": "array", "items": {"type": "number"}},
        "approach": {"type": "array", "items": {"type": "number"}},
        "closing_axis": {"type": "array", "items": {"type": "number"}},
        "gripper_after_arrival": {"type": "string", "enum": ["open", "closed"]},
        "precision": {"type": "string", "enum": ["coarse", "fine"]},
        "if_blocked": {"type": "string", "enum": ["continue", "abort"]},
        "must_hold": {"type": "boolean"},
        "until_blocked": {"type": "boolean"},
    },
    "required": ["name", "position_m", "approach", "closing_axis", "gripper_after_arrival", "precision", "if_blocked",
                 "must_hold", "until_blocked"],
    "additionalProperties": False,
}


@dataclass
class Waypoint:
    name: str
    position_m: List[float]
    approach: List[float]
    closing_axis: List[float]
    gripper_after_arrival: str = "open"
    precision: str = "fine"  # "coarse" for transit waypoints: arrives sooner
    if_blocked: str = "continue"  # "abort": being stopped before arrival means the plan failed
    must_hold: bool = False  # after closing: abort when nothing is between the fingers
    until_blocked: bool = False  # keep going past position_m, in the same direction, until something stops the tool
    R: Optional[np.ndarray] = field(default=None, repr=False)


def validate_program(raw: List[Dict[str, Any]], R_nominal: np.ndarray, workspace: Dict[str, List[float]],
                     reach: Optional[Dict], max_waypoints: int) -> Tuple[List[Waypoint], List[str]]:
    """Turn the agent's JSON waypoints into Waypoint objects. Returns (waypoints, problems); problems are written
    for the agent to read and fix. Nothing is executed when there are problems."""
    wps, problems = [], []
    if not raw:
        return [], ["the program has no waypoints"]
    if len(raw) > max_waypoints:
        problems.append(f"{len(raw)} waypoints; at most {max_waypoints} are allowed")
    for i, w in enumerate(raw[:max_waypoints]):
        tag = f"waypoint {i} ({w.get('name', '')})"
        try:
            p = np.asarray(w["position_m"], float)
            a = np.asarray(w["approach"], float)
            c = np.asarray(w["closing_axis"], float)
        except (KeyError, TypeError, ValueError):
            problems.append(f"{tag}: position_m, approach and closing_axis must be arrays of 3 numbers")
            continue
        if p.shape != (3,) or a.shape != (3,) or c.shape != (3,) or not np.isfinite(np.r_[p, a, c]).all():
            problems.append(f"{tag}: position_m, approach and closing_axis must be arrays of 3 finite numbers")
            continue
        if np.linalg.norm(a) < 1e-6 or np.linalg.norm(c) < 1e-6:
            problems.append(f"{tag}: approach and closing_axis must be non-zero")
            continue
        a = a / np.linalg.norm(a)
        try:
            R = grasp_frame(a, c, R_nominal)
        except ValueError:
            problems.append(f"{tag}: closing_axis is parallel to approach; it must have a component across it")
            continue
        for k, ax in enumerate("xyz"):
            lo, hi = workspace[ax]
            if not lo <= p[k] <= hi:
                problems.append(f"{tag}: {ax}={p[k]:.3f} is outside the workspace [{lo}, {hi}]")
        # The configured reach is the comfortable one; the arm still gets about 5 cm further (measured). Reject
        # only what is beyond that: a rejection costs a model call, a slightly stretched pose costs nothing.
        m = reach_margin(p, a, reach) + REACH_SLACK_M
        if m < 0:
            problems.append(f"{tag}: out of reach by {-m:.3f} m with this approach direction; move it "
                            f"closer to the robot or lean the approach so the wrist is nearer the base")
        wps.append(Waypoint(str(w.get("name", f"wp{i}")), p.tolist(), a.tolist(), c.tolist(),
                            w.get("gripper_after_arrival", "open"),
                            w.get("precision") if w.get("precision") in PRECISION else "fine",
                            "abort" if w.get("if_blocked") == "abort" else "continue", bool(w.get("must_hold")),
                            bool(w.get("until_blocked")), R))
    return wps, problems


def _error(robot: RobotBackend, T: np.ndarray) -> Tuple[float, float]:
    cur = robot.tcp_T_base()
    return (float(np.linalg.norm(cur[:3, 3] - T[:3, 3])),
            float(Rotation.from_matrix(T[:3, :3] @ cur[:3, :3].T).magnitude()))


def _move(ex: Execution, name: str, T: np.ndarray, closed: bool, precision: str = "fine") -> Tuple[bool, int, bool]:
    """Servo to T in short windows and stop when the error no longer shrinks. Returns (reached, steps, stalled)."""
    P, robot = ex.P, ex.robot
    ex.segments += 1
    ex.event(name, "phase_start", target=T[:3, 3].tolist())
    steps, ok, stalled = 0, False, False
    e_pos, e_rot = _error(robot, T)
    while steps < P["max_steps_per_segment"] and not robot.budget_exhausted():
        ok, n = robot.servo_to(T, PRECISION[precision][0], PRECISION[precision][1],
                               min(P["stall_window_steps"], P["max_steps_per_segment"] - steps), closed)
        steps += n
        if ok:
            break
        p, r = _error(robot, T)
        if e_pos - p < P["stall_min_progress_m"] and e_rot - r < P["stall_min_progress_rad"]:
            stalled = True
            break
        e_pos, e_rot = p, r
    reached = robot.tcp_T_base()
    ex.traj.append({"phase": name, "target": T[:3, 3].tolist(), "reached": reached[:3, 3].tolist(), "steps": steps,
                    "ok": ok, "gripper_closed": closed, "stalled": stalled})
    ex.event(name, "phase_end", reached=ok, steps=steps, stalled=stalled)
    return ok, steps, stalled


def run_program(robot: RobotBackend, wps: List[Waypoint], start_closed: bool = False,
                params: Optional[Dict[str, Any]] = None, start_holding: bool = False) -> Tuple[List[Dict[str, Any]], Execution, bool]:
    """Execute waypoints in order. A waypoint that is not reached (contact, joint stop) is recorded; whether that
    is expected (pushing a part to its stop) or a failure is the agent's call, per waypoint (`if_blocked`). The
    rest of the program is skipped after an abort, so no steps are spent on a plan that has already failed.
    `start_holding` carries a must_hold grip over from an earlier call (stepwise execution runs one waypoint per
    call); the final hold state is left in `execution.holding`. Returns (log, execution, closed)."""
    ex = Execution(robot, dict(EXEC_PARAMS, **(params or {})))
    closed, log, aborted = start_closed, [], ""
    holding = start_holding  # a closing waypoint with must_hold succeeded and the gripper has not opened since
    for w in wps:
        if aborted or robot.budget_exhausted():
            log.append({"name": w.name, "skipped": aborted or "step budget exhausted"})
            continue
        T = make_T(w.R, w.position_m)
        start = robot.tcp_T_base()[:3, 3].copy()
        line = np.asarray(w.position_m) - start
        if w.until_blocked and np.linalg.norm(line) > 1e-3:
            # the stop is found by running into it: aim past the given point and let the stall detection end the move
            line = line / np.linalg.norm(line)
            ok, steps, stalled = _move(ex, w.name, make_T(w.R, np.asarray(w.position_m) + ex.P["until_blocked_extra_m"] * line),
                                       closed, "coarse")
            cur = robot.tcp_T_base()
            travel = float((cur[:3, 3] - start) @ line)
            entry: Dict[str, Any] = {"name": w.name, "until_blocked": True, "steps": steps,
                                     "stopped_by_resistance": bool(stalled and not ok),
                                     "travel_m": round(travel, 3),
                                     "stopped_relative_to_given_point_m": round(float((cur[:3, 3] - np.asarray(w.position_m)) @ line), 3),
                                     "tool_position_m": cur[:3, 3].round(3).tolist(),
                                     "gripper_during_move": "closed" if closed else "open"}
            if not entry["stopped_by_resistance"]:
                entry["note"] = "nothing stopped the tool: it ran the whole extra distance, so no stop was found"
        else:
            ok, steps, stalled = _move(ex, w.name, T, closed, w.precision)
            if not ok and w.if_blocked == "abort":
                aborted = f"aborted: {w.name} was blocked"
            cur = robot.tcp_T_base()
            err = float(np.linalg.norm(cur[:3, 3] - T[:3, 3]))
            entry = {"name": w.name, "reached": bool(ok), "steps": steps,
                     "stopped_by_resistance": bool(stalled and err > ex.P["resistance_min_error_m"]),
                     "tool_position_m": cur[:3, 3].round(3).tolist(), "position_error_m": round(err, 3),
                     "gripper_during_move": "closed" if closed else "open"}
        if closed:  # what the fingers still hold on arrival: a slipped grip shows here, not in the position error
            gap = robot.gripper_width_m()
            entry["finger_gap_on_arrival_m"] = round(float(gap), 3)
            if holding and gap <= ex.P["empty_grasp_width_m"]:
                entry["lost_grip"] = True
                aborted = f"aborted: the grip was lost during the move to {w.name} (fingers closed on nothing)"
        want = w.gripper_after_arrival == "closed"
        if want != closed:
            width = ex.grip(w.name, want)
            closed = want
            entry["gripper_now"] = "closed" if closed else "open"
            entry["finger_gap_after_m"] = round(float(width), 3)
            holding = False
            if closed:
                entry["something_between_fingers"] = bool(width > ex.P["empty_grasp_width_m"])
                if w.must_hold and not entry["something_between_fingers"]:
                    aborted = f"aborted: nothing between the fingers after closing at {w.name}"
                holding = w.must_hold and entry["something_between_fingers"]
        log.append(entry)
    ex.holding, ex.aborted = holding, aborted
    return log, ex, closed
