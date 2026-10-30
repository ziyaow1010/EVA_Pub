"""The open agent's waypoint programs on the xArm: one controller move per waypoint, blended transit."""
import numpy as np
from fakes import FakeArm, FakeCamera

from spar.backends.xarm import CameraMount, XArmBackend, XArmParams
from spar.open.program import Waypoint
from spar_real.open_real import ROBOT_NOTE, STAGE_NOTE, RealOpenAgent

DOWN = np.diag([1.0, -1.0, -1.0])


def wp(name, xyz, gripper="open", precision="fine", **kw):
    return Waypoint(name, list(xyz), [0, 0, -1], [0, 1, 0], gripper, precision, R=DOWN, **kw)


def agent(arm, enabled=True):
    arm.get_is_moving = lambda: False
    arm.set_servo_angle = lambda **kw: arm.calls.append(("set_servo_angle", kw)) or 0
    b = XArmBackend(arm, {"side": CameraMount(FakeCamera(), "base", np.eye(4))},
                    XArmParams(tcp_in_flange_m=[0, 0, 0.172]), {"x": [0, 1], "y": [-1, 1], "z": [-0.1, 1]})
    if enabled:
        b.enable_motion()
    a = RealOpenAgent.__new__(RealOpenAgent)
    a.robot, a.q_home = b, [0.1, 0.2, -0.7, 0.0, -0.9, 0.1]
    return a


def program():
    return [wp("above", [0.4, 0.0, 0.2], precision="coarse"), wp("pre", [0.4, 0.0, 0.1], precision="coarse"),
            wp("grasp", [0.4, 0.0, 0.02], "closed", must_hold=True), wp("lift", [0.4, 0.0, 0.2], "closed", "coarse"),
            wp("over", [0.3, 0.3, 0.2], "closed", "coarse"), wp("release", [0.3, 0.3, 0.1], "open"),
            wp("clear", [0.3, 0.3, 0.2], "open", "coarse")]


def test_coarse_waypoints_are_blended_and_the_log_keeps_the_open_agent_format():
    arm = FakeArm()
    arm.holding_pulse = 300
    a = agent(arm)
    log, ex, closed = a.run_program(a.robot, program())
    sets = [c[2] for c in arm.calls if c[0] == "set_position"]
    assert [s["wait"] for s in sets] == [False, False, True, False, False, True, True]
    assert log[0] == {"name": "above", "reached": True, "blended": True, "gripper_during_move": "open"}
    g = log[2]
    assert g["reached"] and g["gripper_now"] == "closed" and g["something_between_fingers"] is True
    assert log[5]["finger_gap_on_arrival_m"] > 0.004 and log[5]["gripper_now"] == "open" and not closed
    assert arm.calls[-1][0] == "set_servo_angle" and arm.calls[-1][1]["angle"] == a.q_home


def test_must_hold_on_an_empty_grasp_aborts_the_rest():
    arm = FakeArm()
    a = agent(arm)
    log, ex, closed = a.run_program(a.robot, program())
    assert log[2]["something_between_fingers"] is False
    assert all("skipped" in e for e in log[3:])


def test_until_blocked_stops_at_the_given_point_and_says_so():
    arm = FakeArm()
    a = agent(arm)
    log, _, _ = a.run_program(a.robot, [wp("push", [0.5, 0.0, 0.1], until_blocked=True)])
    assert log[0]["until_blocked"] and log[0]["stopped_by_resistance"] is False and "cannot feel" in log[0]["note"]


def test_nothing_moves_when_motion_is_not_enabled():
    arm = FakeArm()
    a = agent(arm, enabled=False)
    log, _, _ = a.run_program(a.robot, program())
    assert not [c for c in arm.calls if c[0] in ("set_position", "set_servo_angle", "set_gripper_position")]
    assert log[0]["reached"] is False and all("skipped" in e for e in log[1:])


def test_prompt_describes_this_robot(monkeypatch):
    from spar.open.agent import OpenAgent
    monkeypatch.setattr(OpenAgent, "_system", lambda self, g, s: "The robot is a 7-joint arm with a gripper.")
    a = RealOpenAgent.__new__(RealOpenAgent)
    a.opt = {}
    text = RealOpenAgent._system(a, (1280, 720), 100)
    assert "6-joint" in text and "7-joint" not in text and text.endswith(ROBOT_NOTE)
    a.opt = {"stage_by_stage": True}
    assert RealOpenAgent._system(a, (1280, 720), 100).endswith(STAGE_NOTE)
