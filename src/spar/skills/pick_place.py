"""Grasping skills: `pick`, `place` and their composition `pick_place` (S0/S1 of the project plan).

`pick_place` takes two agent-level key poses (pick, place). Pre-grasp, descend, close, grasp check, lift,
transport, lower, release and retreat are skill-internal segments: they are logged and counted as cost, but they
are not poses the agent generates. `pick` and `place` reuse the same segments so that an object can be held
across two separate skill calls.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from spar.backends.base import RobotBackend
from spar.geometry import pose_to_T
from spar.skills.base import ContractError, Execution, Skill, at_height, offset_z
from spar.types import (ErrorCode, ExecutionResult, ExecutionStatus, GeometryType, GroundingResult, Pose,
                        SparseSkillCommand)

_PARAM_KEYS = ("approach_clearance_m", "transport_clearance_m", "release_clearance_m", "empty_grasp_width_m",
               "pos_tol_m", "rot_tol_rad", "max_steps_per_segment", "gripper_steps")


def _params(params: Dict[str, Any], **extra) -> Dict[str, Any]:
    missing = [k for k in _PARAM_KEYS if k not in params]
    if missing:
        raise ContractError(ErrorCode.INVALID_COMMAND, f"missing skill parameters: {missing}")
    out = {k: params[k] for k in _PARAM_KEYS}
    out.update(extra)
    return out


def release_pose(place: GroundingResult, orientation_xyzw: List[float], object_bottom_below_tcp_m: float,
                 release_clearance_m: float, grasp_offset_xy_m=(0.0, 0.0)) -> Pose:
    """TCP pose at release: above the support/container rim by the held object's extent below the TCP plus a
    clearance. The TCP is never sent to the container floor. `grasp_offset_xy_m` (TCP relative to the held
    object's centre, e.g. for a rim grasp) keeps the object's centre, not the TCP, over the target centre."""
    cx, cy = place.region["center_xy_m"]
    cx, cy = cx + grasp_offset_xy_m[0], cy + grasp_offset_xy_m[1]
    z = float(place.region["rim_z_m"]) + object_bottom_below_tcp_m + release_clearance_m
    return Pose(position_m=[cx, cy, z], quaternion_xyzw=list(orientation_xyzw))


def _run_pick(ex: Execution, T_pick, lift_z: float, retry_budget: int):
    """open -> pre_grasp -> (descend -> close -> check) with local retries -> lift. Returns None on success,
    else a terminal (result, traj)."""
    P = ex.P
    ex.grip("open", False)
    pre = T_pick.copy()  # back off along the approach axis (tool z); vertical grasps: straight up
    pre[:3, 3] = T_pick[:3, 3] - T_pick[:3, 2] * P["approach_clearance_m"]
    if not ex.move("pre_grasp", pre, False):
        return ex.result(ExecutionStatus.FAILED, ErrorCode.UNREACHABLE, "pre_grasp not reached", True)
    for attempt in range(retry_budget + 1):
        if not ex.move("descend", T_pick, False):
            return ex.result(ExecutionStatus.FAILED, ErrorCode.UNREACHABLE, "grasp pose not reached", True)
        w = ex.grip("close", True)
        if w > P["empty_grasp_width_m"]:
            ex.event("grasp_check", "check", holding=True, width_m=w)
            break
        ex.event("grasp_check", "check", holding=False, width_m=w)
        if attempt < retry_budget:
            ex.retries += 1
            ex.event("grasp_check", "retry", attempt=ex.retries)
            ex.grip("open", False)
            ex.move("pre_grasp", pre, False)
            continue
        ex.grip("open", False)
        ex.move("retreat", pre, False)
        return ex.result(ExecutionStatus.FAILED, ErrorCode.EMPTY_GRASP, "gripper closed on nothing", True)
    ex.move("lift", at_height(T_pick, lift_z), True)
    return None


def _run_place(ex: Execution, T_place, transport_z: float):
    """transport -> holding check -> lower -> release -> retreat."""
    carry = at_height(T_place, transport_z)
    ex.move("transport", carry, True)
    if not ex.holding():
        ex.event("transport", "error", reason="object_dropped")
        return ex.result(ExecutionStatus.FAILED, ErrorCode.OBJECT_DROPPED, "lost object during transport", True)
    if not ex.move("lower", T_place, True):
        ex.event("lower", "error", reason="release pose not reached; releasing at reached pose")
    ex.grip("release", False)
    ex.move("retreat", carry, False)
    return None


def _fresh(cmd: SparseSkillCommand, robot: RobotBackend, max_obs_age_s: float, ex: Execution):
    age = robot.now() - cmd.observation_timestamp
    if age > max_obs_age_s:
        ex.event("precheck", "error", reason="stale_observation", age_s=age)
        return ex.result(ExecutionStatus.REJECTED, ErrorCode.STALE_OBSERVATION, "observation too old", True)
    return None


class PickPlaceSkill(Skill):
    name = "pick_place"
    required_geometry = {"pick": GeometryType.GRASP_POSE, "place": GeometryType.SUPPORT_REGION}
    preconditions = ["gripper_empty", "pick_grounding_ok", "place_grounding_ok", "observation_fresh",
                     "poses_in_workspace"]
    postconditions = ["object_released_above_support_region", "gripper_open", "tcp_retreated"]
    internal_segments = ["open", "pre_grasp", "descend", "close", "grasp_check", "lift", "transport", "lower",
                         "release", "retreat"]

    def compile(self, groundings, params, workspace) -> SparseSkillCommand:
        self.require_ok(groundings, ("pick", "place"))
        pick, place = groundings["pick"], groundings["place"]
        below = float(pick.region.get("object_bottom_below_tcp_m", 0.0))
        offset = pick.region.get("grasp_offset_xy_m", (0.0, 0.0))
        poses = {"pick": pick.pose,
                 "place": release_pose(place, pick.pose.quaternion_xyzw, below, params["release_clearance_m"], offset)}
        self.check_workspace(poses, workspace)
        return SparseSkillCommand(
            skill_name=self.name, key_poses=poses, parameters=_params(params, object_bottom_below_tcp_m=below),
            preconditions=self.preconditions, postconditions=self.postconditions,
            observation_ids=[pick.observation_id, place.observation_id],
            observation_timestamp=min(pick.timestamp, place.timestamp), timeout_s=float(params["timeout_s"]),
            local_retry_budget=int(params["local_retry_budget"]))

    def execute(self, cmd, robot, max_obs_age_s) -> Tuple[ExecutionResult, List[Dict[str, Any]]]:
        ex = Execution(robot, cmd.parameters)
        stale = _fresh(cmd, robot, max_obs_age_s, ex)
        if stale:
            return stale
        T_pick, T_place = pose_to_T(cmd.key_poses["pick"]), pose_to_T(cmd.key_poses["place"])
        transport_z = max(T_pick[2, 3], T_place[2, 3]) + cmd.parameters["transport_clearance_m"]
        return (_run_pick(ex, T_pick, transport_z, cmd.local_retry_budget)
                or _run_place(ex, T_place, transport_z)
                or ex.result(ExecutionStatus.SUCCEEDED, ErrorCode.NONE))


class PickSkill(Skill):
    """Grasp an object and lift it; the object stays in the gripper for a later `place`."""
    name = "pick"
    required_geometry = {"pick": GeometryType.GRASP_POSE}
    preconditions = ["gripper_empty", "pick_grounding_ok", "observation_fresh", "poses_in_workspace"]
    postconditions = ["object_in_gripper", "tcp_at_transport_height"]
    internal_segments = ["open", "pre_grasp", "descend", "close", "grasp_check", "lift"]

    def compile(self, groundings, params, workspace) -> SparseSkillCommand:
        self.require_ok(groundings, ("pick",))
        pick = groundings["pick"]
        self.check_workspace({"pick": pick.pose}, workspace)
        below = float(pick.region.get("object_bottom_below_tcp_m", 0.0))
        return SparseSkillCommand(
            skill_name=self.name, key_poses={"pick": pick.pose},
            parameters=_params(params, object_bottom_below_tcp_m=below), preconditions=self.preconditions,
            postconditions=self.postconditions, observation_ids=[pick.observation_id],
            observation_timestamp=pick.timestamp, timeout_s=float(params["timeout_s"]),
            local_retry_budget=int(params["local_retry_budget"]))

    def execute(self, cmd, robot, max_obs_age_s):
        ex = Execution(robot, cmd.parameters)
        stale = _fresh(cmd, robot, max_obs_age_s, ex)
        if stale:
            return stale
        T_pick = pose_to_T(cmd.key_poses["pick"])
        lift_z = T_pick[2, 3] + cmd.parameters["transport_clearance_m"]
        return _run_pick(ex, T_pick, lift_z, cmd.local_retry_budget) or ex.result(ExecutionStatus.SUCCEEDED,
                                                                                 ErrorCode.NONE)


class PlaceSkill(Skill):
    """Place the held object on/in a support region. Needs `object_bottom_below_tcp_m` from the pick."""
    name = "place"
    required_geometry = {"place": GeometryType.SUPPORT_REGION}
    preconditions = ["object_in_gripper", "place_grounding_ok", "observation_fresh", "poses_in_workspace"]
    postconditions = ["object_released_above_support_region", "gripper_open", "tcp_retreated"]
    internal_segments = ["transport", "lower", "release", "retreat"]

    def compile(self, groundings, params, workspace) -> SparseSkillCommand:
        self.require_ok(groundings, ("place",))
        if "object_bottom_below_tcp_m" not in params or "held_orientation_xyzw" not in params:
            raise ContractError(ErrorCode.INVALID_COMMAND, "place needs the held object's pick information")
        place = groundings["place"]
        pose = release_pose(place, params["held_orientation_xyzw"], params["object_bottom_below_tcp_m"],
                            params["release_clearance_m"])
        self.check_workspace({"place": pose}, workspace)
        return SparseSkillCommand(
            skill_name=self.name, key_poses={"place": pose},
            parameters=_params(params, object_bottom_below_tcp_m=params["object_bottom_below_tcp_m"]),
            preconditions=self.preconditions, postconditions=self.postconditions,
            observation_ids=[place.observation_id], observation_timestamp=place.timestamp,
            timeout_s=float(params["timeout_s"]), local_retry_budget=0)

    def execute(self, cmd, robot, max_obs_age_s):
        ex = Execution(robot, cmd.parameters)
        stale = _fresh(cmd, robot, max_obs_age_s, ex)
        if stale:
            return stale
        if not ex.holding():
            return ex.result(ExecutionStatus.REJECTED, ErrorCode.INVALID_COMMAND, "nothing in the gripper", True)
        T_place = pose_to_T(cmd.key_poses["place"])
        transport_z = max(robot.tcp_T_base()[2, 3], T_place[2, 3] + cmd.parameters["transport_clearance_m"])
        return _run_place(ex, T_place, transport_z) or ex.result(ExecutionStatus.SUCCEEDED, ErrorCode.NONE)
