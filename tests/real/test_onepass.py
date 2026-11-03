"""One-pass execution: the waypoint program and how it is sent to the arm."""
import numpy as np
from fakes import FakeArm, FakeCamera

from spar.backends.xarm import CameraMount, XArmBackend, XArmParams
from spar.geometry import make_T
from spar_real.onepass import OnePassAgent, build_program

DOWN = np.diag([1.0, -1.0, -1.0])


def T(x, y, z):
    return make_T(DOWN, [x, y, z])


def moves(n=2):
    return [{"pick": T(0.4, 0.1 * k, 0.01), "place": T(0.3, 0.3 + 0.1 * k, 0.09), "approach_clearance_m": 0.1,
             "transport_clearance_m": 0.12, "empty_grasp_width_m": 0.004, "step": k} for k in range(n)]


def test_program_stops_only_where_the_gripper_acts_and_ends_home():
    prog = build_program(moves(2), T(0.33, 0.1, 0.37))
    names = [p[1] for p in prog]
    assert names[:9] == ["above", "pre_grasp", "grasp", "close", "lift", "carry", "lower", "release", "retreat"]
    assert names[-1] == "home" and names.count("close") == 2
    stops = [p[1] for p in prog if p[0] == "move" and p[4]]
    assert stops == ["grasp", "lower", "grasp", "lower", "home"]
    lift, carry = prog[4][3], prog[5][3]
    assert lift[2, 3] == carry[2, 3] == 0.09 + 0.12  # carry height above the higher of pick and release
    above_next = prog[9][3]
    assert above_next[2, 3] == 0.21 and np.allclose(above_next[:2, 3], [0.4, 0.1])  # transit at carry height


def agent(arm):
    b = XArmBackend(arm, {"side": CameraMount(FakeCamera(), "base", np.eye(4))},
                    XArmParams(tcp_in_flange_m=[0, 0, 0.172]), {"x": [0, 1], "y": [-1, 1], "z": [-0.1, 1]})
    b.enable_motion()
    a = OnePassAgent.__new__(OnePassAgent)  # only the execution part: no planner, no config
    a.robot = b
    return a


def test_blended_waypoints_are_queued_and_stops_wait():
    arm = FakeArm()
    arm.holding_pulse = 300  # every grasp closes on an object
    arm.get_is_moving = lambda: False
    a = agent(arm)
    m = moves(2)
    events, held, aborted = a._execute(build_program(m, T(0.33, 0.1, 0.37)), m)
    assert aborted is None and held == {0: True, 1: True}
    sets = [c[2] for c in arm.calls if c[0] == "set_position"]
    assert [s["wait"] for s in sets] == [False, False, True, False, False, True,
                                         False, False, False, True, False, False, True, False, True]
    assert all(s["radius"] == 20.0 for s in sets if not s["wait"]) and all(s["radius"] is None for s in sets if s["wait"])
    grips = [c for c in arm.calls if c[0] == "set_gripper_position"]
    assert len(grips) == 4  # the open gripper is not opened again before the first grasp


def test_home_is_a_joint_move_to_the_start_joints():
    arm = FakeArm()
    arm.holding_pulse = 300
    arm.get_is_moving = lambda: False
    arm.set_servo_angle = lambda **kw: arm.calls.append(("set_servo_angle", kw)) or 0
    a = agent(arm)
    a.q_home = [0.1, 0.2, -0.7, 0.0, -0.9, 0.1]
    m = moves(1)
    a._execute(build_program(m, T(0.33, 0.1, 0.37)), m)
    assert arm.calls[-1][0] == "set_servo_angle" and arm.calls[-1][1]["angle"] == a.q_home


def test_empty_grasp_skips_that_move_and_goes_on():
    arm = FakeArm()
    arm.get_is_moving = lambda: False
    a = agent(arm)
    m = moves(2)
    events, held, aborted = a._execute(build_program(m, T(0.33, 0.1, 0.37)), m)
    assert aborted is None and held == {0: False, 1: False}
    names = [e["name"] for e in events]
    assert names.count("empty_grasp") == 2 and "carry" not in names and names[-1] == "home"


def test_controller_error_aborts_the_program():
    arm = FakeArm()
    arm.holding_pulse = 300
    arm.get_is_moving = lambda: False
    a = agent(arm)
    m = moves(1)
    prog = build_program(m, T(0.33, 0.1, 0.37))
    arm.fail_next_move = 31  # collision: latches a fault
    events, held, aborted = a._execute(prog, m)
    assert aborted and a.robot.fault and len([c for c in arm.calls if c[0] == "set_position"]) == 1


def test_a_closed_gripper_is_opened_before_the_first_descent():
    arm = FakeArm()
    arm.gripper = 0  # left closed by a previous run
    arm.holding_pulse = 300
    arm.get_is_moving = lambda: False
    a = agent(arm)
    m = moves(1)
    a._execute(build_program(m, T(0.33, 0.1, 0.37)), m)
    first_grip = next(i for i, c in enumerate(arm.calls) if c[0] == "set_gripper_position")
    first_move = next(i for i, c in enumerate(arm.calls) if c[0] == "set_position")
    assert first_grip < first_move and arm.calls[first_grip][1] == 850


def test_without_acting_on_checks_an_empty_grasp_does_not_skip_the_move():
    arm = FakeArm()  # nothing between the fingers
    arm.get_is_moving = lambda: False
    a = agent(arm)
    a.act_on_checks = False
    m = moves(1)
    events, held, aborted = a._execute(build_program(m, T(0.33, 0.1, 0.37)), m)
    names = [e["name"] for e in events]
    assert held == {0: False} and "empty_grasp" in names and "carry" in names and "lower" in names
