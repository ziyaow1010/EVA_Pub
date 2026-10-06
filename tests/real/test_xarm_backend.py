"""XArmBackend against a fake arm: frames and units, refusals, and what happens after controller errors."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from spar.backends.xarm import CameraMount, XArmBackend, XArmParams, T_to_pose_mm, pose_to_T_mm
from spar.geometry import make_T
from spar.types import CameraStatus

from fakes import FakeArm, FakeCamera

DOWN = Rotation.from_euler("xyz", [np.pi, 0, 0]).as_matrix()
WS = {"x": [0.1, 0.9], "y": [-0.6, 0.6], "z": [-0.05, 0.8]}


def backend(arm=None, **params):
    arm = arm or FakeArm()
    cam_side = make_T(Rotation.from_euler("xyz", [np.pi, 0, 0]).as_matrix(), [0.4, 0.0, 0.5])  # looking down
    mounts = {"side": CameraMount(FakeCamera(), "base", cam_side, "cal_test"),
              "wrist": CameraMount(FakeCamera(depth=0.3), "flange", make_T(np.eye(3), [0.07, 0.0, 0.02]))}
    b = XArmBackend(arm, mounts, XArmParams(settle_s=0.0, **params), WS)
    return b, arm


def test_pose_conversion_matches_the_controller_convention():
    # read from the UFACTORY 850: the same pose as roll/pitch/yaw and as axis-angle
    rpy = [394.13406, 100.7238, 479.14084, 3.07258, 0.01882, -0.03546]
    aa = [3.07231, -0.05347, -0.03078]
    T = pose_to_T_mm(rpy)
    assert np.allclose(T[:3, 3], [0.39413406, 0.1007238, 0.47914084])
    assert Rotation.from_matrix(T[:3, :3].T @ Rotation.from_rotvec(aa).as_matrix()).magnitude() < 1e-4
    assert np.allclose(pose_to_T_mm(T_to_pose_mm(T)), T)


def test_tcp_is_the_fingertip_point_below_the_flange():
    b, arm = backend()
    assert np.allclose(b.flange_T_base()[:3, 3], [0.4, 0.0, 0.4])
    assert np.allclose(b.tcp_T_base()[:3, 3], [0.4, 0.0, 0.4 - 0.172])  # tool z points down
    assert np.allclose(b.tcp_T_base()[:3, :3], DOWN)


def test_a_tcp_offset_set_on_the_controller_is_accounted_for():
    # the controller already reports a point 100 mm along the tool axis: the flange is 100 mm behind it
    arm = FakeArm(pose=(400.0, 0.0, 300.0, np.pi, 0.0, 0.0), tcp_offset=(0, 0, 100.0, 0, 0, 0))
    b, _ = backend(arm)
    assert np.allclose(b.flange_T_base()[:3, 3], [0.4, 0.0, 0.4])
    assert np.allclose(b.tcp_T_base()[:3, 3], [0.4, 0.0, 0.228])
    b.enable_motion()
    target = make_T(DOWN, [0.5, 0.1, 0.1])
    ok, _ = b.servo_to(target, 0.005, 0.05, 100, False)
    assert ok and np.allclose(b.tcp_T_base(), target, atol=1e-9)
    assert np.allclose(arm.pose[:3], [500.0, 100.0, 100.0 + 72.0])  # controller point is 72 mm above the TCP


def test_servo_moves_in_mm_and_reports_arrival():
    b, arm = backend()
    b.enable_motion()
    target = make_T(Rotation.from_euler("xyz", [np.pi, 0, 0.5]).as_matrix(), [0.5, -0.2, 0.05])
    ok, steps = b.servo_to(target, 0.005, 0.05, 150, False)
    assert ok and steps >= 0
    name, (x, y, z, *_), kw = [c for c in arm.calls if c[0] == "set_position"][-1]
    assert np.allclose([x, y, z], [500.0, -200.0, 50.0 + 172.0])
    assert kw["is_radian"] is True and kw["wait"] is True and kw["speed"] == 100.0
    assert kw["timeout"] == pytest.approx(15.0)  # 150 steps of 0.1 s


def test_nothing_moves_before_motion_is_enabled():
    b, arm = backend()
    ok, _ = b.servo_to(make_T(DOWN, [0.5, 0.0, 0.2]), 0.005, 0.05, 100, False)
    assert not ok and not [c for c in arm.calls if c[0] == "set_position"]
    assert b.actuate_gripper(True, 15) == 0 and arm.gripper == 850


def test_targets_outside_the_workspace_are_refused():
    b, arm = backend()
    b.enable_motion()
    ok, _ = b.servo_to(make_T(DOWN, [0.5, 0.0, -0.2]), 0.005, 0.05, 100, False)
    assert not ok and not [c for c in arm.calls if c[0] == "set_position"]
    assert b.fault is None  # a refused pose is not a fault


def test_unreachable_pose_is_cleared_and_other_errors_latch():
    b, arm = backend()
    b.enable_motion()
    arm.fail_next_move = 23  # joint limit: nothing moved, safe to continue
    ok, _ = b.servo_to(make_T(DOWN, [0.5, 0.0, 0.2]), 0.005, 0.05, 100, False)
    assert not ok and b.fault is None and arm.error_code == 0 and not b.budget_exhausted()
    assert b.servo_to(make_T(DOWN, [0.5, 0.0, 0.2]), 0.005, 0.05, 100, False)[0]
    arm.fail_next_move = 31  # collision: a person must look
    ok, _ = b.servo_to(make_T(DOWN, [0.5, 0.0, 0.3]), 0.005, 0.05, 100, False)
    assert not ok and "31" in b.fault and b.budget_exhausted()
    n = len([c for c in arm.calls if c[0] == "set_position"])
    assert not b.servo_to(make_T(DOWN, [0.5, 0.0, 0.2]), 0.005, 0.05, 100, False)[0]
    assert len([c for c in arm.calls if c[0] == "set_position"]) == n  # no further command was sent


def test_operator_refusal_stops_the_episode():
    b, arm = backend()
    b.enable_motion()
    b.motion_gate = lambda kind, T: False
    assert not b.servo_to(make_T(DOWN, [0.5, 0.0, 0.2]), 0.005, 0.05, 100, False)[0]
    assert b.fault and b.budget_exhausted()


def test_gripper_width_tells_holding_from_empty():
    b, arm = backend()
    b.enable_motion()
    assert b.gripper_width_m() == pytest.approx(0.085)
    b.actuate_gripper(True, 15)
    assert b.gripper_width_m() == pytest.approx(0.0)
    b.actuate_gripper(False, 15)
    arm.holding_pulse = 420  # a 42 mm object stops the fingers
    b.actuate_gripper(True, 15)
    assert b.gripper_width_m() == pytest.approx(0.042) and b.fault is None


def test_observation_places_cameras_from_their_mounts():
    b, arm = backend()
    obs = b.observe()
    side, wrist = obs.cameras["side"], obs.cameras["wrist"]
    assert side.status == CameraStatus.AVAILABLE and side.calibration_id == "cal_test"
    assert np.allclose(side.T_base_camera[:3, 3], [0.4, 0.0, 0.5])
    assert np.allclose(wrist.T_base_camera, b.flange_T_base() @ make_T(np.eye(3), [0.07, 0.0, 0.02]))
    assert side.rgb_hires is not None and side.rgb_hires.shape[0] == 2 * side.rgb.shape[0]
    assert np.allclose(obs.robot.tcp_pose.position_m, [0.4, 0.0, 0.228])
    assert obs.robot.gripper_width_m == pytest.approx(0.085) and not obs.robot.gripper_closed
    arm.pose[0] = 500.0  # the wrist camera moves with the arm, the side camera does not
    obs2 = b.observe()
    assert np.allclose(obs2.cameras["side"].T_base_camera, side.T_base_camera)
    assert obs2.cameras["wrist"].T_base_camera[0, 3] == pytest.approx(wrist.T_base_camera[0, 3] + 0.1)
    assert obs2.observation_id != obs.observation_id


def test_fixed_camera_depth_on_the_gripper_and_outside_the_scene_is_invalid():
    # side camera 0.5 m above the table looking down; the fake depth is a plane at z = 0
    arm = FakeArm(pose=(400.0, 0.0, 180.0, np.pi, 0.0, 0.0))  # fingertips 8 mm above the plane, under the camera
    b, _ = backend(arm, scene_bounds_m={"x": [0.38, 1.0], "y": [-1.0, 1.0], "z": [-0.1, 0.5]},
                   self_filter_radius_m=0.02)
    cam = b.observe().cameras["side"]
    K = cam.rgb_intrinsics
    vv, uu = np.mgrid[0:K.height, 0:K.width]
    x = 0.4 + (uu - K.cx) / K.fx * 0.5  # base x of every pixel's point (camera x = base x)
    y = -(vv - K.cy) / K.fy * 0.5
    near_tool = np.hypot(x - 0.4, y) < 0.02
    expected_valid = (x >= 0.38) & ~near_tool
    assert near_tool.any() and (x < 0.38).any()
    assert np.array_equal(cam.validity_mask, expected_valid)
    assert np.isnan(cam.depth_m[~expected_valid]).all() and np.isfinite(cam.depth_m[expected_valid]).all()
    wrist = b.observe().cameras["wrist"]
    assert wrist.validity_mask.all()  # the filter is for fixed cameras only


def test_measured_depth_bias_is_subtracted_from_the_depth_image():
    b, arm = backend()
    b.mounts["wrist"].depth_bias_m = 0.004
    assert np.allclose(b.observe().cameras["wrist"].depth_m, 0.3 - 0.004)


def test_budget_counts_time_since_motion_was_enabled():
    b, arm = backend(max_duration_s=1000.0)
    b.enable_motion()
    assert not b.budget_exhausted() and 0 < b.steps_left() <= 10000
    b._t0 -= 2000.0
    assert b.budget_exhausted() and b.steps_left() == 0
    assert not b.servo_to(make_T(DOWN, [0.5, 0.0, 0.2]), 0.005, 0.05, 100, False)[0]


def test_operator_gate_modes():
    from spar_real.runner import operator_gate
    T = make_T(DOWN, [0.5, 0.0, 0.2])
    asked = []
    ask = lambda q: asked.append(q) or True  # noqa: E731
    assert operator_gate("none", ask) is None
    first = operator_gate("first", ask)
    assert first("open gripper", None) and not asked  # the gripper alone does not need a question
    assert first("move", T) and len(asked) == 1 and "0.5" in asked[0]
    assert first("move", T) and first("close gripper", None) and len(asked) == 1
    step = operator_gate("step", ask)
    assert step("open gripper", None) and step("move", T) and step("move", T) and len(asked) == 4
    assert operator_gate("step", lambda q: False)("move", T) is False
