"""S0 pick_place: two agent-level key poses (pick, place); all intermediate segments are skill-internal,
logged, and counted as execution cost."""
from __future__ import annotations

import time
from typing import Any, Dict, List

import numpy as np

from robot_agent.backends.base import RobotBackend
from robot_agent.geometry import pose_to_T, T_to_pose
from robot_agent.schemas import (ErrorCode, ExecutionEvent, ExecutionResult, ExecutionStatus, GroundingResult,
                                 GroundingStatus, Pose, SparseSkillCommand)

CONTRACT = {
    "skill_name": "pick_place",
    "key_poses": {"pick": "TCP pose at grasp (base frame)", "place": "TCP pose at release (base frame)"},
    "requires_geometry": {"pick": "grasp_pose", "place": "support_region"},
    "preconditions": ["gripper_empty", "pick_grounding_ok", "place_grounding_ok", "observation_fresh",
                      "poses_in_workspace"],
    "postconditions": ["object_released_above_support_region", "gripper_open", "tcp_retreated"],
    "internal_segments": ["open", "pre_grasp", "descend", "close", "grasp_check", "lift", "transport",
                          "lower", "release", "retreat"],
}


class ContractError(Exception):
    def __init__(self, code: ErrorCode, msg: str):
        super().__init__(msg)
        self.code = code


def compile_contract(pick: GroundingResult, place: GroundingResult, skill_cfg: Dict[str, Any],
                     workspace: Dict[str, List[float]], now: float) -> SparseSkillCommand:
    """Turn grounded geometry into the sparse two-pose command. Raises ContractError on violations."""
    for name, g in (("pick", pick), ("place", place)):
        if g.status != GroundingStatus.OK or g.pose is None:
            raise ContractError(ErrorCode.INVALID_COMMAND, f"{name} grounding not ok: {g.status.value} {g.message}")
    obj_below_tcp = float(pick.region.get("object_bottom_below_tcp_m", 0.0))
    rim_z = float(place.region["rim_z_m"])
    cx, cy = place.region["center_xy_m"]
    release_z = rim_z + obj_below_tcp + skill_cfg["release_clearance_m"]
    place_pose = Pose(position_m=[cx, cy, release_z], quaternion_xyzw=list(pick.pose.quaternion_xyzw))
    key_poses = {"pick": pick.pose, "place": place_pose}
    for name, p in key_poses.items():
        for i, ax in enumerate("xyz"):
            lo, hi = workspace[ax]
            if not lo <= p.position_m[i] <= hi:
                raise ContractError(ErrorCode.OUT_OF_WORKSPACE, f"{name}.{ax}={p.position_m[i]:.3f} outside [{lo},{hi}]")
    return SparseSkillCommand(
        skill_name="pick_place", key_poses=key_poses,
        parameters=dict({k: skill_cfg[k] for k in ("approach_clearance_m", "transport_clearance_m",
                                                    "release_clearance_m", "empty_grasp_width_m",
                                                    "pos_tol_m", "rot_tol_rad", "max_steps_per_segment",
                                                    "gripper_steps")},
                        object_bottom_below_tcp_m=obj_below_tcp),
        preconditions=CONTRACT["preconditions"], postconditions=CONTRACT["postconditions"],
        observation_ids=[pick.observation_id, place.observation_id],
        observation_timestamp=min(pick.timestamp, place.timestamp),
        timeout_s=float(skill_cfg["timeout_s"]), local_retry_budget=int(skill_cfg["local_retry_budget"]))


def _offset_z(T: np.ndarray, dz: float) -> np.ndarray:
    T = T.copy()
    T[2, 3] += dz
    return T


def execute_pick_place(cmd: SparseSkillCommand, robot: RobotBackend, max_obs_age_s: float) -> ExecutionResult:
    t0 = time.monotonic()
    b0 = robot.now()
    events: List[ExecutionEvent] = []
    traj: List[Dict[str, Any]] = []
    P = cmd.parameters
    retries = 0
    segments = 0

    def ev(phase, kind, **data):
        events.append(ExecutionEvent(t_monotonic=time.monotonic() - t0, sim_time=robot.now(), phase=phase,
                                     kind=kind, data=data))

    def done(status, code, reason=None, needs_agent=False):
        return ExecutionResult(status=status, terminal_error_code=code, achieved_tcp_pose=T_to_pose(robot.tcp_T_base()),
                               events=events, measured_duration_s=time.monotonic() - t0,
                               backend_motion_time_s=robot.now() - b0, local_retry_count=retries,
                               trajectory_ref=None, skill_segment_count=segments, reason_to_replan=reason,
                               needs_agent=needs_agent), traj

    age = robot.now() - cmd.observation_timestamp
    if age > max_obs_age_s:
        ev("precheck", "error", reason="stale_observation", age_s=age)
        return done(ExecutionStatus.REJECTED, ErrorCode.STALE_OBSERVATION, "observation too old", True)

    T_pick, T_place = pose_to_T(cmd.key_poses["pick"]), pose_to_T(cmd.key_poses["place"])
    transport_z = max(T_pick[2, 3], T_place[2, 3]) + P["transport_clearance_m"]

    def move(phase, T, closed):
        nonlocal segments
        segments += 1
        ev(phase, "phase_start", target=T[:3, 3].tolist())
        ok, steps = robot.servo_to(T, P["pos_tol_m"], P["rot_tol_rad"], P["max_steps_per_segment"], closed)
        reached = robot.tcp_T_base()
        err = float(np.linalg.norm(reached[:3, 3] - T[:3, 3]))
        traj.append({"phase": phase, "target": T[:3, 3].tolist(), "reached": reached[:3, 3].tolist(),
                     "steps": steps, "ok": ok, "gripper_closed": closed})
        ev(phase, "phase_end", reached=ok, steps=steps, pos_err_m=err)
        return ok

    def grip(phase, close):
        nonlocal segments
        segments += 1
        robot.actuate_gripper(close, P["gripper_steps"])
        w = robot.gripper_width_m()
        ev(phase, "gripper", close=close, width_m=w)
        return w

    grip("open", False)
    pre = _offset_z(T_pick, P["approach_clearance_m"])
    if not move("pre_grasp", pre, False):
        return done(ExecutionStatus.FAILED, ErrorCode.UNREACHABLE, "pre_grasp not reached", True)
    for attempt in range(cmd.local_retry_budget + 1):
        if not move("descend", T_pick, False):
            return done(ExecutionStatus.FAILED, ErrorCode.UNREACHABLE, "grasp pose not reached", True)
        w = grip("close", True)
        if w > P["empty_grasp_width_m"]:
            ev("grasp_check", "check", holding=True, width_m=w)
            break
        ev("grasp_check", "check", holding=False, width_m=w)
        if attempt < cmd.local_retry_budget:
            retries += 1
            ev("grasp_check", "retry", attempt=retries)
            grip("open", False)
            move("pre_grasp", pre, False)
            continue
        grip("open", False)
        move("retreat", pre, False)
        return done(ExecutionStatus.FAILED, ErrorCode.EMPTY_GRASP, "gripper closed on nothing", True)

    lift = T_pick.copy()
    lift[2, 3] = transport_z
    move("lift", lift, True)
    carry = T_place.copy()
    carry[2, 3] = transport_z
    move("transport", carry, True)
    if robot.gripper_width_m() <= P["empty_grasp_width_m"]:
        ev("transport", "error", reason="object_dropped")
        return done(ExecutionStatus.FAILED, ErrorCode.OBJECT_DROPPED, "lost object during transport", True)
    if not move("lower", T_place, True):
        ev("lower", "error", reason="release pose not reached; releasing at reached pose")
    grip("release", False)
    move("retreat", carry, False)
    return done(ExecutionStatus.SUCCEEDED, ErrorCode.NONE)
