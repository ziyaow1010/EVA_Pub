"""Backend interface used by skills. Real robots, LIBERO and any future simulator implement this."""
from __future__ import annotations

import abc
from typing import Optional, Tuple

import numpy as np

from spar.types import Observation


class RobotBackend(abc.ABC):
    """Method-facing backend. Exposes only legal sensor observations and robot self-state.

    Evaluator-only information (object states, success predicates, instance segmentation)
    must NOT be reachable through this interface.
    """

    backend_id: str = "abstract"

    @abc.abstractmethod
    def observe(self) -> Observation: ...

    def capture_highres(self, camera: str = "side", size_px: int = 1024) -> Optional[np.ndarray]:
        """Optional: an RGB image of the same view at the camera's native / a higher resolution, for the
        planner to read labels and fine detail. Geometry always uses `observe()`. Default: not available."""
        return None

    def budget_exhausted(self) -> bool:
        """True once the episode's time/step budget is used up; skills stop moving and the agent stops retrying."""
        return False

    @abc.abstractmethod
    def now(self) -> float:
        """Backend clock (sensor timestamps use this clock)."""

    @abc.abstractmethod
    def T_base_world(self) -> np.ndarray:
        """Robot-base pose calibration; maps backend world coordinates into base."""

    @abc.abstractmethod
    def tcp_T_base(self) -> np.ndarray:
        """Current TCP pose in base frame (4x4)."""

    @abc.abstractmethod
    def gripper_width_m(self) -> float: ...

    @abc.abstractmethod
    def gripper_closing_axis_base(self) -> np.ndarray:
        """Unit vector (base frame) along which the fingers close, from robot kinematics."""

    @abc.abstractmethod
    def servo_to(self, T_base_tcp_target: np.ndarray, pos_tol_m: float, rot_tol_rad: float,
                 max_steps: int, gripper_closed: bool) -> Tuple[bool, int]:
        """Closed-loop move of the TCP to the target. Returns (reached, control_steps)."""

    @abc.abstractmethod
    def actuate_gripper(self, close: bool, steps: int) -> int:
        """Open/close the gripper while holding position. Returns control steps used."""

    @property
    @abc.abstractmethod
    def control_period_s(self) -> float: ...
