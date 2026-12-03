"""The Topstar X5 behind the XArmAPI interface (spar.backends.x5_xarm), driven by the unchanged XArmBackend."""
import time
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from spar.backends.x5_xarm import ERR_ALARM, ERR_UNREACHABLE, X5Settings, X5XArmAPI, pose_to_T_x5
from spar.backends.xarm import RECOVERABLE_ERRORS, XArmBackend, XArmParams
from spar.geometry import make_T

ROOT = Path(__file__).resolve().parents[2]


class FakeX5:
    """An X5Client stand-in with a toy kinematics: pose = [10 q1, 10 q2, 10 q3, q4 + 150, q5, q6, arm angle = q7].
    Moves arrive instantly."""

    def __init__(self):
        self.q = [10.0, 0.0, 30.0, 20.0, 0.0, 0.0, 5.0, 0.0, 0.0]
        self.alarm = 0
        self.enable = 0
        self.mode = 3
        self.calls = []
        self.alarm_on_move = False

    def fk(self, q):
        q = list(q) + [0.0] * (9 - len(q))
        return [10 * q[0], 10 * q[1], 10 * q[2], q[3] + 150, q[4], q[5], q[6], 0.0, 0.0], (0, 0, 0, 0)

    def ik(self, pose, cfg, near_q):
        p = list(pose)
        return [p[0] / 10, p[1] / 10, p[2] / 10, p[3] - 150, p[4], p[5], p[6], 0.0, 0.0]

    def joints(self):
        return list(self.q)

    def state(self):
        return {"run": 0, "mode": self.mode, "in_pos": 1, "alarm": self.alarm, "remote": 0, "link": 1,
                "enable": self.enable, "cmd_que": 0}

    def alarms(self):
        return [{"code": "500", "content": "test"}] if self.alarm else []

    def move_state(self):
        return 1

    def movl(self, pose, cfg, vel, acc, dec):
        self.calls.append(("movl", list(pose), vel))
        if self.alarm_on_move:
            self.alarm = 1
            return
        self.q = self.ik(pose, cfg, self.q)

    def movj(self, q, vel, acc, dec):
        self.calls.append(("movj", list(q), vel))
        self.q = list(q) + [0.0] * (9 - len(q))

    def lua(self, cmd):
        self.calls.append(("lua", cmd))

    def set_do(self, i, v):
        self.calls.append(("do", i, v))

    def reset(self):
        self.alarm = 0

    def set_remote(self, on):
        pass

    def set_mode(self, m):
        self.mode = m

    def set_speed(self, p):
        self.calls.append(("speed", p))

    def enable_servo(self, on):
        self.enable = int(on)

    def stop(self):
        self.calls.append(("stop",))

    def version(self):
        return "fake"

    def disconnect(self):
        self.calls.append(("disconnect",))


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)


def _backend(**s):
    c = FakeX5()
    arm = X5XArmAPI(c, X5Settings(**{"speed_percent": 50, **s}))
    b = XArmBackend(arm, {}, XArmParams(tcp_in_flange_m=[0, 0, 0.17], linear_speed_mm_s=100),
                    {"x": [-1, 1], "y": [-1, 1], "z": [-1, 1]})
    b.enable_motion()
    return c, arm, b


def test_straight_move_keeps_the_arm_angle_and_reaches():
    c, arm, b = _backend()
    T = b.tcp_T_base().copy()
    T[:3, 3] += [0.02, -0.01, 0.03]
    ok, _ = b.servo_to(T, 0.003, 0.02, 100, False)
    assert ok and b.fault is None
    kind, pose, vel = c.calls[-1]
    assert kind == "movl" and pose[6] == 5.0  # arm angle unchanged
    assert vel == 100  # 100 mm/s at 50 % of 100 mm/s full speed: capped at 100 %
    assert np.allclose(b.tcp_T_base()[:3, 3], T[:3, 3], atol=1e-6)


def test_target_outside_the_joint_limits_is_refused_and_recoverable():
    c, arm, b = _backend()
    T = b.flange_T_base().copy()
    T[:3, :3] = Rotation.from_euler("xyz", [-10, 0, 0], degrees=True).as_matrix()  # q4 = -160: beyond J4
    ok, _ = b.servo_to(T @ b.T_flange_tcp, 0.003, 0.02, 100, False)
    assert not ok and b.fault is None  # cleared as "not reached"
    assert not any(k[0] == "movl" for k in c.calls)
    assert ERR_UNREACHABLE in RECOVERABLE_ERRORS and arm.error_code == 0


def test_alarm_during_a_move_latches_a_fault():
    c, arm, b = _backend()
    c.alarm_on_move = True
    T = b.tcp_T_base().copy()
    T[:3, 3] += [0.01, 0, 0]
    ok, _ = b.servo_to(T, 0.003, 0.02, 100, False)
    assert not ok and b.fault and arm.error_code == ERR_ALARM
    assert ("stop",) in c.calls


def test_six_joint_home_keeps_j7_read_with_it():
    c, arm, b = _backend()
    _, q = arm.get_servo_angle(is_radian=True)
    assert len(q) == 7
    c.q[6] = 40.0  # J7 changed since (Cartesian moves keep the arm angle, not J7)
    assert arm.set_servo_angle(angle=q[:6], speed=0.35, is_radian=True, wait=True) == 0
    assert c.calls[-1][0] == "movj" and c.calls[-1][1][6] == pytest.approx(5.0)


def test_dh485_gripper_frames_and_reported_width():
    c, arm, b = _backend()
    b.actuate_gripper(close=True, steps=0)
    b.actuate_gripper(close=False, steps=0)
    lua = [x[1] for x in c.calls if x[0] == "lua"]
    ch = lambda *v: "ComSend(0,string.char(" + ",".join(str(x) for x in v) + "))"  # noqa: E731
    assert lua == ["ComInit(0,115200)", ch(1, 6, 4, 2, 0, 0, 0x29, 0x3A), ch(1, 6, 1, 3, 0, 0, 0x78, 0x36),
                   ch(1, 6, 1, 3, 3, 0xE8, 0x78, 0x88)]  # frames verified on the gripper 2026-11-25
    arm.set_gripper_position(0)
    assert b.gripper_width_m() == pytest.approx(200 * 1e-4)  # no feedback: closed reads as holding


def test_tm004_configs_load_and_select_the_x5():
    from spar import SparConfig
    from spar_real.cell import real_section
    for p in sorted((ROOT / "configs/experiments").glob("tm004_x5_*.yaml")):
        cfg = SparConfig.from_yaml(p)
        real = real_section(cfg)
        assert real["x5"]["gripper"] == "dh485", p
        X5Settings(**real["x5"])
        assert cfg.robot.name == "tm004_850_x5_dh_gripper"
        assert len(real["home"]["joints_rad"]) == 7
