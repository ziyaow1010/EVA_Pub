"""Stand-ins for the hardware: an arm that teleports and cameras that render nothing."""
import numpy as np

from spar.backends.realsense import RGBDCapture
from spar.backends.xarm import T_to_pose_mm, pose_to_T_mm
from spar.types import CameraIntrinsics


class FakeArm:
    """The subset of xarm.wrapper.XArmAPI the backend uses. Moves arrive instantly."""
    default_is_radian = True
    connected = True

    def __init__(self, pose=(400.0, 0.0, 400.0, np.pi, 0.0, 0.0), tcp_offset=(0, 0, 0, 0, 0, 0)):
        self.pose = list(pose)
        self.tcp_offset = list(tcp_offset)
        self.error_code = 0
        self.warn_code = 0
        self.mode = 2
        self.state = 2
        self.gripper = 850
        self.holding_pulse = None  # set to simulate an object between the fingers
        self.fail_next_move = None  # controller error code to raise on the next move
        self.calls = []

    def get_position(self, is_radian=None):
        return 0, list(self.pose)

    def get_servo_angle(self, is_radian=None):
        return 0, [0.0] * 7

    def set_position(self, x, y, z, roll, pitch, yaw, **kw):
        self.calls.append(("set_position", (x, y, z, roll, pitch, yaw), kw))
        if self.fail_next_move is not None:
            self.error_code, self.fail_next_move = self.fail_next_move, None
            return 1
        self.pose = [x, y, z, roll, pitch, yaw]
        return 0

    def get_inverse_kinematics(self, pose, **kw):
        return 0, [0.0] * 7

    def get_reduced_states(self, is_radian=None):
        return 0, [0, [0] * 6, 0, 0, [], 0, 0]

    def get_gripper_position(self):
        return 0, self.gripper

    def set_gripper_position(self, pos, **kw):
        self.calls.append(("set_gripper_position", pos, kw))
        self.gripper = max(pos, self.holding_pulse) if self.holding_pulse is not None else pos
        return 0 if self.gripper == pos else 100

    def _ok(self, name):
        def f(*a, **k):
            self.calls.append((name, a, k))
            return 0
        return f

    def clean_error(self):
        self.calls.append(("clean_error", (), {}))
        self.error_code = 0
        return 0

    def __getattr__(self, name):
        if name in ("clean_warn", "motion_enable", "set_mode", "set_state", "set_gripper_mode", "set_gripper_enable",
                    "set_gripper_speed", "disconnect"):
            return self._ok(name)
        raise AttributeError(name)


class FakeCamera:
    """Looks at a horizontal plane from T_base_camera; returns its depth."""

    def __init__(self, K=None, depth=0.5):
        self.K = K or CameraIntrinsics(fx=300.0, fy=300.0, cx=31.5, cy=23.5, width=64, height=48)
        self.depth = depth
        self.serial = "fake"

    def capture(self):
        h, w = self.K.height, self.K.width
        return RGBDCapture(rgb_native=np.zeros((2 * h, 2 * w, 3), np.uint8), K_native=self.K,
                           rgb=np.zeros((h, w, 3), np.uint8), depth_m=np.full((h, w), self.depth, np.float32),
                           valid=np.ones((h, w), bool), K=self.K)

    def stop(self):
        pass


__all__ = ["FakeArm", "FakeCamera", "T_to_pose_mm", "pose_to_T_mm"]
