"""Method-facing backend for UFACTORY arms (xArm 5/6/7, 850, Lite 6) driven through xarm-python-sdk.

What the agent gets is the same as in simulation: calibrated RGB-D from a fixed "side" camera and an optional
"wrist" camera, the robot's own state, and closed-loop TCP moves. What differs from LIBERO is handled here:

- Frames. SPAR's TCP is the point between the fingertip pads with tool z = approach and tool y = finger closing
  axis. The controller reports and accepts the pose of its own tool frame (the flange unless a TCP offset is set in
  UFACTORY Studio). This backend reads the controller's offset and converts in software, so nothing stored on the
  controller is changed.
- Cameras. A camera is mounted either on the base (fixed) or on the flange (moves with the arm); its pose and
  the bias of its depth readings come from a hand-eye calibration (`spar-real calibrate`), never from a model.
- Depth of the robot itself. Pixels on the gripper and outside the scene bounds are marked invalid, so the arm is
  not mistaken for an obstacle or a table object.
- Motion. `servo_to` is one position-mode move executed by the controller (which also enforces its own speed
  limit, safety boundary and collision detection). Controller errors that mean "this pose cannot be reached" are
  cleared and reported as not reached; anything else (e.g. a detected collision) latches a fault and every later
  motion is refused until a person has looked at the arm.

Units at the SDK boundary are mm and rad; everything else in SPAR is m and rad.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.backends.base import RobotBackend
from spar.geometry import T_to_pose, apply_T, invert_T, make_T
from spar.types import CameraFrame, CameraStatus, Observation, RobotState

log = logging.getLogger("spar.xarm")

# Controller error codes after which the arm is stationary and safe to command again: the requested pose was
# rejected or the move stopped at a limit (kinematics, self-collision check, joint limits, speed limit, planning,
# safety boundary). Every other error (collision current, hardware, communication) needs a person.
RECOVERABLE_ERRORS = frozenset({21, 22, 23, 24, 25, 35})


def pose_to_T_mm(pose) -> np.ndarray:
    """xArm pose [x, y, z (mm), roll, pitch, yaw (rad)] -> 4x4 in metres. xArm's roll/pitch/yaw are rotations
    about the fixed x, y, z axes in that order (R = Rz(yaw) Ry(pitch) Rx(roll))."""
    p = np.asarray(pose, float)
    return make_T(Rotation.from_euler("xyz", p[3:6]).as_matrix(), p[:3] / 1000.0)


def T_to_pose_mm(T: np.ndarray) -> List[float]:
    rpy = Rotation.from_matrix(T[:3, :3]).as_euler("xyz")
    return [*(T[:3, 3] * 1000.0).tolist(), *rpy.tolist()]


@dataclass
class CameraMount:
    """A camera and where it is bolted. `camera.capture()` returns a `spar.backends.realsense.RGBDCapture`."""
    camera: Any
    parent: str  # "base": fixed in the cell | "flange": moves with the arm
    T_parent_camera: np.ndarray  # camera optical frame (x right, y down, z forward) in the parent frame
    calibration_id: str = "uncalibrated"
    depth_bias_m: float = 0.0  # measured (depth reading - true optical z); subtracted from every depth image

    def __post_init__(self):
        if self.parent not in ("base", "flange"):
            raise ValueError(f"camera parent must be base|flange, got {self.parent!r}")
        self.T_parent_camera = np.asarray(self.T_parent_camera, float)


@dataclass
class XArmParams:
    # SPAR TCP (between the fingertip pads; z = approach, y = closing axis) in the flange frame
    tcp_in_flange_m: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.172])
    tcp_in_flange_rpy_rad: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    linear_speed_mm_s: float = 100.0
    linear_acc_mm_s2: float = 500.0
    motion_type: int = 0  # 0: straight line (fails cleanly when impossible); 1: line, else joint move; 2: joint move
    control_period_s: float = 0.1  # converts the skills' step budgets into time: max_steps * control_period_s
    settle_s: float = 0.4  # wait after a move before a wrist-camera image is taken
    gripper_open_pulse: float = 850.0
    gripper_closed_pulse: float = 0.0
    gripper_speed: float = 2000.0
    gripper_m_per_pulse: float = 1.0e-4  # finger opening per position unit (xArm Gripper: 850 ~ 85 mm)
    gripper_timeout_s: float = 4.0
    max_duration_s: Optional[float] = None  # episode budget; None = no budget
    scene_bounds_m: Optional[Dict[str, List[float]]] = None  # base-frame box; fixed-camera depth outside is invalid
    self_filter_radius_m: float = 0.12  # depth within this distance of the tool axis is the gripper itself


class XArmBackend(RobotBackend):
    """Args:
        arm: an `xarm.wrapper.XArmAPI` created with `is_radian=True` (or an object with the same methods).
        mounts: {"side": CameraMount, "wrist": CameraMount}; "side" is required by the agent.
        params: XArmParams.
        workspace_bounds_m: {"x": [lo, hi], "y": ..., "z": ...} for the TCP in the base frame; targets outside
            are refused. This is in addition to the controller's own safety boundary.
    """
    backend_id = "xarm"

    def __init__(self, arm, mounts: Dict[str, CameraMount], params: Optional[XArmParams] = None,
                 workspace_bounds_m: Optional[Dict[str, List[float]]] = None):
        self.arm = arm
        self.mounts = dict(mounts)
        self.P = params or XArmParams()
        self.workspace = workspace_bounds_m
        self._t0 = time.monotonic()
        self._obs_counter = 0
        self._last_native: Dict[str, np.ndarray] = {}
        self._moved_at = -np.inf
        self._motion_enabled = False
        self.fault: Optional[str] = None  # set once; motion stays refused
        # Called before every move with (kind, target TCP pose 4x4 or None); returning False refuses the move
        # and latches a fault. `spar-real run` uses it to ask the operator.
        self.motion_gate: Optional[Callable[[str, Optional[np.ndarray]], bool]] = None
        self.T_flange_tcp = make_T(Rotation.from_euler("xyz", self.P.tcp_in_flange_rpy_rad).as_matrix(),
                                   self.P.tcp_in_flange_m)
        self._T_flange_ctrl = pose_to_T_mm(self._read_tcp_offset())
        self._T_ctrl_tcp = invert_T(self._T_flange_ctrl) @ self.T_flange_tcp

    # ------------------------------------------------------------------------------------- arm bookkeeping
    def _read_tcp_offset(self) -> List[float]:
        if not getattr(self.arm, "default_is_radian", True):
            raise ValueError("create XArmAPI with is_radian=True")
        return list(self.arm.tcp_offset)

    def enable_motion(self) -> None:
        """Put the arm in position mode, ready to move, and enable the gripper. Clears a pending error."""
        a = self.arm
        a.clean_warn()
        if a.error_code != 0:
            log.warning("clearing controller error %s", a.error_code)
            a.clean_error()
        a.motion_enable(True)
        a.set_mode(0)
        a.set_state(0)
        time.sleep(0.5)
        a.set_gripper_mode(0)
        a.set_gripper_enable(True)
        a.set_gripper_speed(self.P.gripper_speed)
        if a.error_code != 0:
            raise RuntimeError(f"arm not ready: controller error {a.error_code}")
        self._motion_enabled = True
        self._t0 = time.monotonic()  # the episode budget starts when the arm is ready

    def stop(self, reason: str = "stopped") -> None:
        """Stop the arm now and refuse further motion."""
        self.fault = self.fault or reason
        try:
            self.arm.set_state(4)
        except Exception as e:  # stopping must not raise on top of the original problem
            log.error("stop failed: %r", e)

    def close(self) -> None:
        for m in self.mounts.values():
            if hasattr(m.camera, "stop"):
                m.camera.stop()
        self.arm.disconnect()

    # ------------------------------------------------------------------------------ clocks / calibration
    def now(self) -> float:
        return time.monotonic() - self._t0

    @property
    def control_period_s(self) -> float:
        return self.P.control_period_s

    def T_base_world(self) -> np.ndarray:
        return np.eye(4)  # the robot base is the world

    def budget_exhausted(self) -> bool:
        return self.fault is not None or (self.P.max_duration_s is not None and self.now() >= self.P.max_duration_s)

    def steps_left(self) -> Optional[int]:
        if self.P.max_duration_s is None:
            return None
        return max(int((self.P.max_duration_s - self.now()) / self.P.control_period_s), 0)

    # --------------------------------------------------------------------------------------- robot state
    def _ctrl_T_base(self) -> np.ndarray:
        code, pose = self.arm.get_position(is_radian=True)
        if code != 0:
            raise RuntimeError(f"get_position failed with code {code}")
        return pose_to_T_mm(pose)

    def flange_T_base(self) -> np.ndarray:
        return self._ctrl_T_base() @ invert_T(self._T_flange_ctrl)

    def tcp_T_base(self) -> np.ndarray:
        return self._ctrl_T_base() @ self._T_ctrl_tcp

    def gripper_width_m(self) -> float:
        ret = self.arm.get_gripper_position()
        if not isinstance(ret, (tuple, list)) or ret[0] != 0 or ret[1] is None:  # a bare code = gripper fault
            raise RuntimeError(f"get_gripper_position failed: {ret}")
        pulse = ret[1]
        return max(float(pulse) - self.P.gripper_closed_pulse, 0.0) * self.P.gripper_m_per_pulse

    # ------------------------------------------------------------------------------------------- sensing
    def _robot_mask(self, depth_m: np.ndarray, valid: np.ndarray, K, T_base_camera: np.ndarray,
                    T_base_flange: np.ndarray) -> np.ndarray:
        """Pixels of a fixed camera that are outside the scene bounds or on the gripper."""
        vv, uu = np.mgrid[0:K.height, 0:K.width]
        z = np.where(valid, depth_m, 0.0)
        pc = np.stack([(uu - K.cx) / K.fx * z, (vv - K.cy) / K.fy * z, z], -1).reshape(-1, 3)
        pb = apply_T(T_base_camera, pc)
        drop = np.zeros(len(pb), bool)
        if self.P.scene_bounds_m:
            for i, ax in enumerate("xyz"):
                lo, hi = self.P.scene_bounds_m[ax]
                drop |= (pb[:, i] < lo) | (pb[:, i] > hi)
        if self.P.self_filter_radius_m > 0:
            # capsule around the tool axis, from behind the flange (wrist link, camera) to just past the fingertips
            axis = T_base_flange[:3, 2]
            tcp = (T_base_flange @ self.T_flange_tcp)[:3, 3]
            a, b = T_base_flange[:3, 3] - 0.12 * axis, tcp + 0.02 * axis
            ab = b - a
            t = np.clip((pb - a) @ ab / (ab @ ab), 0.0, 1.0)
            drop |= np.linalg.norm(pb - (a + t[:, None] * ab), axis=1) < self.P.self_filter_radius_m
        return drop.reshape(K.height, K.width)

    def _camera_frame(self, name: str, T_base_flange: np.ndarray) -> CameraFrame:
        m = self.mounts[name]
        cap = m.camera.capture()
        self._last_native[name] = cap.rgb_native
        T_base_camera = m.T_parent_camera if m.parent == "base" else T_base_flange @ m.T_parent_camera
        valid, depth = cap.valid, (cap.depth_m - m.depth_bias_m).astype(np.float32)
        if m.parent == "base":
            valid = valid & ~self._robot_mask(depth, valid, cap.K, T_base_camera, T_base_flange)
            depth = np.where(valid, depth, np.nan).astype(np.float32)
        return CameraFrame(camera_id=name, status=CameraStatus.AVAILABLE, timestamp=self.now(), rgb=cap.rgb,
                           rgb_hires=cap.rgb_native if cap.rgb_native.shape != cap.rgb.shape else None,
                           rgb_intrinsics=cap.K, depth_m=depth, depth_intrinsics=cap.K, validity_mask=valid,
                           T_base_camera=T_base_camera, calibration_id=m.calibration_id)

    def observe(self) -> Observation:
        wait = self._moved_at + self.P.settle_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)  # let the arm (and the wrist camera on it) come to rest
        self._obs_counter += 1
        T_bf = self.flange_T_base()
        cams = {}
        for name in self.mounts:
            try:
                cams[name] = self._camera_frame(name, T_bf)
            except Exception as e:  # a camera that fails is reported unavailable, never fabricated
                if name == "side":
                    raise
                log.warning("camera %s unavailable: %r", name, e)
                cams[name] = CameraFrame(camera_id=name, status=CameraStatus.UNAVAILABLE, timestamp=self.now())
        T = T_bf @ self.T_flange_tcp
        code, q = self.arm.get_servo_angle(is_radian=True)
        w = self.gripper_width_m()
        open_w = (self.P.gripper_open_pulse - self.P.gripper_closed_pulse) * self.P.gripper_m_per_pulse
        robot = RobotState(timestamp=self.now(), q=list(map(float, q)) if code == 0 else None, tcp_pose=T_to_pose(T),
                           gripper_width_m=w, gripper_closed=w < 0.9 * open_w)
        return Observation(observation_id=f"obs{self._obs_counter:04d}", timestamp=self.now(), cameras=cams,
                           robot=robot)

    def capture_highres(self, camera: str = "side", size_px: int = 1024) -> Optional[np.ndarray]:
        """The native-resolution colour image of the last `observe()` (same instant as its depth)."""
        return self._last_native.get(camera)

    # ----------------------------------------------------------------------------------------- actuation
    def _allowed(self, kind: str, T_target: Optional[np.ndarray]) -> bool:
        if not self._motion_enabled:
            log.info("motion disabled: %s not executed", kind)
            return False
        if self.budget_exhausted():
            return False
        if self.motion_gate is not None and not self.motion_gate(kind, T_target):
            self.stop("refused by the operator")
            return False
        return True

    def _in_workspace(self, T: np.ndarray) -> bool:
        if not self.workspace:
            return True
        return all(self.workspace[ax][0] - 1e-6 <= T[i, 3] <= self.workspace[ax][1] + 1e-6
                   for i, ax in enumerate("xyz"))

    def _after_failed_command(self, what: str, code: int) -> None:
        """Decide whether the arm can be commanded again after a non-zero SDK code."""
        err = int(self.arm.error_code or 0)
        if err == 0:  # no controller error: a wait timed out or the command was rejected; make sure it is still
            self.arm.set_state(4)
            self.arm.set_state(0)
            log.warning("%s: SDK code %s without a controller error", what, code)
        elif err in RECOVERABLE_ERRORS:
            log.warning("%s: controller error %s (pose not reachable); cleared", what, err)
            self.arm.clean_error()
            self.arm.motion_enable(True)
            self.arm.set_mode(0)
            self.arm.set_state(0)
        else:
            self.fault = f"controller error {err} during {what}"
            log.error("%s; motion is refused until the arm has been checked", self.fault)

    def servo_to(self, T_base_tcp_target: np.ndarray, pos_tol_m: float, rot_tol_rad: float, max_steps: int,
                 gripper_closed: bool) -> Tuple[bool, int]:
        """Move the TCP to the target in a straight line and report whether it arrived within the tolerances.
        `gripper_closed` is not acted on: the real gripper holds its last commanded state by itself."""
        T = np.asarray(T_base_tcp_target, float)
        if not self._in_workspace(T):
            log.warning("target %s outside the workspace: not executed", T[:3, 3].round(3).tolist())
            return False, 0
        if not self._allowed("move", T):
            return False, 0
        x, y, z, roll, pitch, yaw = T_to_pose_mm(T @ invert_T(self._T_ctrl_tcp))
        timeout = max(max_steps * self.P.control_period_s, 1.0)
        t0 = time.monotonic()
        code = self.arm.set_position(x, y, z, roll, pitch, yaw, speed=self.P.linear_speed_mm_s,
                                     mvacc=self.P.linear_acc_mm_s2, is_radian=True, wait=True, timeout=timeout,
                                     motion_type=self.P.motion_type)
        self._moved_at = time.monotonic()
        steps = int(np.ceil((self._moved_at - t0) / self.P.control_period_s))
        if code != 0:
            self._after_failed_command("move", code)
            return False, steps
        now = self.tcp_T_base()
        pos_err = float(np.linalg.norm(T[:3, 3] - now[:3, 3]))
        rot_err = float(Rotation.from_matrix(T[:3, :3] @ now[:3, :3].T).magnitude())
        return pos_err < pos_tol_m and rot_err < rot_tol_rad, steps

    def actuate_gripper(self, close: bool, steps: int) -> int:
        """Open or close fully. Closing stops on the object; the width is read back with `gripper_width_m`."""
        if not self._allowed("close gripper" if close else "open gripper", None):
            return 0
        target = self.P.gripper_closed_pulse if close else self.P.gripper_open_pulse
        t0 = time.monotonic()
        code = self.arm.set_gripper_position(target, wait=True, speed=self.P.gripper_speed,
                                             timeout=self.P.gripper_timeout_s)
        time.sleep(0.2)
        self._moved_at = time.monotonic()
        if code != 0 and int(self.arm.error_code or 0) != 0:
            self._after_failed_command("gripper", code)
        # a non-zero code without a controller error is the normal case of closing on an object (the target
        # position is never reached); the caller decides from the measured width
        return int(np.ceil((self._moved_at - t0) / self.P.control_period_s))
