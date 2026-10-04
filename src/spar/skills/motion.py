"""Free-space motion skills used by the agent between manipulation skills."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from spar.geometry import T_to_pose, pose_to_T
from spar.skills.base import Execution, Skill
from spar.types import ErrorCode, ExecutionResult, ExecutionStatus, Pose, SparseSkillCommand

_DEFAULTS = {"pos_tol_m": 0.01, "rot_tol_rad": 0.1, "max_steps_per_segment": 200, "gripper_steps": 0,
             "empty_grasp_width_m": 0.004}


def _cmd(name: str, pose: Pose, params: Dict[str, Any], now: float) -> SparseSkillCommand:
    p = dict(_DEFAULTS)
    p.update({k: v for k, v in params.items() if k in _DEFAULTS})
    return SparseSkillCommand(skill_name=name, key_poses={"target": pose}, parameters=p, preconditions=[],
                              postconditions=["tcp_at_target"], observation_ids=[], observation_timestamp=now,
                              timeout_s=float(params.get("timeout_s", 20.0)), local_retry_budget=0)


class MoveToSkill(Skill):
    """Move the TCP to a pose with the gripper state unchanged (open unless `gripper_closed`)."""
    name = "move_to"
    internal_segments = ["move"]

    def compile(self, groundings, params, workspace) -> SparseSkillCommand:
        pose = params["target_pose"]
        self.check_workspace({"target": pose}, workspace)
        return _cmd(self.name, pose, params, params.get("now", 0.0))

    def execute(self, cmd, robot, max_obs_age_s) -> Tuple[ExecutionResult, List[Dict[str, Any]]]:
        ex = Execution(robot, cmd.parameters)
        ok = ex.move(self.name, pose_to_T(cmd.key_poses["target"]), bool(cmd.parameters.get("gripper_closed", False)))
        return ex.result(ExecutionStatus.SUCCEEDED if ok else ExecutionStatus.FAILED,
                         ErrorCode.NONE if ok else ErrorCode.UNREACHABLE)


class LookSkill(MoveToSkill):
    """Active perception: put the wrist camera above a target point, looking down (keeps the current
    downward TCP orientation). The caller then takes a wrist observation."""
    name = "look"

    @staticmethod
    def observation_pose(target_xyz, R_nominal_tool: np.ndarray, height_above_m: float) -> Pose:
        """Pose looking straight down at the target, in the robot's nominal tool orientation (levelled).
        It does not depend on where the arm currently is."""
        from spar.geometry import level_tool, make_T
        R = level_tool(R_nominal_tool)[0]
        return T_to_pose(make_T(R, [target_xyz[0], target_xyz[1], target_xyz[2] + height_above_m]))


class GoHomeSkill(MoveToSkill):
    """Return to the episode's start pose so the arm leaves the side camera's view."""
    name = "go_home"
