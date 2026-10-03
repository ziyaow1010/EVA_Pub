"""Skill interface and the shared motion/event recorder used by skill executors.

A skill turns grounded geometry into a sparse command (a few key poses plus parameters) and executes it with
closed-loop servoing. Every internal segment is logged as an event and counted as execution cost.
"""
from __future__ import annotations

import abc
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from spar.backends.base import RobotBackend
from spar.geometry import T_to_pose
from spar.types import (ErrorCode, ExecutionEvent, ExecutionResult, ExecutionStatus, GeometryType, GroundingResult,
                        GroundingStatus, SparseSkillCommand)


class ContractError(Exception):
    """The skill contract cannot be satisfied (bad grounding, out of workspace, ...). Nothing was executed."""

    def __init__(self, code: ErrorCode, msg: str):
        super().__init__(msg)
        self.code = code


class Skill(abc.ABC):
    """Base class for SPAR skills.

    Subclasses declare which grounded geometry they need (`required_geometry`), compile it into a
    `SparseSkillCommand` (`compile`), and execute that command on a `RobotBackend` (`execute`).
    """

    name: str = "skill"
    required_geometry: Dict[str, GeometryType] = {}
    preconditions: List[str] = []
    postconditions: List[str] = []
    internal_segments: List[str] = []

    @abc.abstractmethod
    def compile(self, groundings: Dict[str, GroundingResult], params: Dict[str, Any],
                workspace: Dict[str, List[float]]) -> SparseSkillCommand:
        ...

    @abc.abstractmethod
    def execute(self, cmd: SparseSkillCommand, robot: RobotBackend,
                max_obs_age_s: float) -> Tuple[ExecutionResult, List[Dict[str, Any]]]:
        ...

    def contract(self) -> Dict[str, Any]:
        return {"skill_name": self.name, "requires_geometry": {k: v.value for k, v in self.required_geometry.items()},
                "preconditions": list(self.preconditions), "postconditions": list(self.postconditions),
                "internal_segments": list(self.internal_segments)}

    # helpers for subclasses
    @staticmethod
    def require_ok(groundings: Dict[str, GroundingResult], slots) -> None:
        for name in slots:
            g = groundings.get(name)
            if g is None or g.status != GroundingStatus.OK or g.pose is None:
                status = "missing" if g is None else f"{g.status.value} {g.message}"
                raise ContractError(ErrorCode.INVALID_COMMAND, f"{name} grounding not ok: {status}")

    @staticmethod
    def check_workspace(poses: Dict[str, Any], workspace: Dict[str, List[float]]) -> None:
        for name, p in poses.items():
            for i, ax in enumerate("xyz"):
                lo, hi = workspace[ax]
                if not lo <= p.position_m[i] <= hi:
                    raise ContractError(ErrorCode.OUT_OF_WORKSPACE,
                                        f"{name}.{ax}={p.position_m[i]:.3f} outside [{lo},{hi}]")


class Execution:
    """Runs skill segments on a robot and records events, trajectory, segment count and timing."""

    def __init__(self, robot: RobotBackend, params: Dict[str, Any]):
        self.robot = robot
        self.P = params
        self.t0 = time.monotonic()
        self.b0 = robot.now()
        self.events: List[ExecutionEvent] = []
        self.traj: List[Dict[str, Any]] = []
        self.retries = 0
        self.segments = 0

    def event(self, phase: str, kind: str, **data) -> None:
        self.events.append(ExecutionEvent(t_monotonic=time.monotonic() - self.t0, sim_time=self.robot.now(),
                                          phase=phase, kind=kind, data=data))

    def move(self, phase: str, T: np.ndarray, gripper_closed: bool) -> bool:
        self.segments += 1
        self.event(phase, "phase_start", target=T[:3, 3].tolist())
        ok, steps = self.robot.servo_to(T, self.P["pos_tol_m"], self.P["rot_tol_rad"],
                                        self.P["max_steps_per_segment"], gripper_closed)
        reached = self.robot.tcp_T_base()
        err = float(np.linalg.norm(reached[:3, 3] - T[:3, 3]))
        self.traj.append({"phase": phase, "target": T[:3, 3].tolist(), "reached": reached[:3, 3].tolist(),
                          "steps": steps, "ok": ok, "gripper_closed": gripper_closed})
        self.event(phase, "phase_end", reached=ok, steps=steps, pos_err_m=err)
        return ok

    def grip(self, phase: str, close: bool) -> float:
        self.segments += 1
        self.robot.actuate_gripper(close, self.P["gripper_steps"])
        w = self.robot.gripper_width_m()
        self.event(phase, "gripper", close=close, width_m=w)
        return w

    def holding(self) -> bool:
        return self.robot.gripper_width_m() > self.P["empty_grasp_width_m"]

    def result(self, status: ExecutionStatus, code: ErrorCode, reason: Optional[str] = None,
               needs_agent: bool = False) -> Tuple[ExecutionResult, List[Dict[str, Any]]]:
        return ExecutionResult(status=status, terminal_error_code=code,
                               achieved_tcp_pose=T_to_pose(self.robot.tcp_T_base()), events=self.events,
                               measured_duration_s=time.monotonic() - self.t0,
                               backend_motion_time_s=self.robot.now() - self.b0, local_retry_count=self.retries,
                               trajectory_ref=None, skill_segment_count=self.segments, reason_to_replan=reason,
                               needs_agent=needs_agent), self.traj


def offset_z(T: np.ndarray, dz: float) -> np.ndarray:
    T = T.copy()
    T[2, 3] += dz
    return T


def at_height(T: np.ndarray, z: float) -> np.ndarray:
    T = T.copy()
    T[2, 3] = z
    return T
