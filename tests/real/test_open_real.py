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


def test_the_real_cells_knowledge_joins_the_library_during_a_run():
    import spar.open.agent as oa
    import spar.open.knowledge as ok
    from spar_real.open_real import real_library
    real_library.cache_clear()  # the first call may come during a run, with the module's name swapped
    seen = {}

    a = RealOpenAgent.__new__(RealOpenAgent)
    a.robot = type("R", (), {"arm": type("A", (), {"get_servo_angle": staticmethod(lambda **k: (0, [0.0] * 7))})()})()

    def fake_run(self, *args):
        seen["catalog"] = ok.catalog()
        seen["enum"] = oa.step_schema(True)["properties"]["request_knowledge"]["items"]["enum"]
        seen["measure"] = oa.measure_point
        seen["lib"] = ok.load_library()
        return {}

    import spar.open as so
    orig = so.OpenAgent.run
    so.OpenAgent.run = fake_run
    try:
        a.run("pour")
    finally:
        so.OpenAgent.run = orig
    lib = seen["lib"]
    assert {"pouring", "hanging_by_a_loop", "held_object_points", "thin_or_transparent"} <= set(lib)
    assert set(ok.load_library()) < set(lib)  # the open agent's own entries are all there, unchanged
    assert all(e.title and e.use_when and e.body for e in lib.values())
    assert "pouring:" in seen["catalog"] and "pouring" in seen["enum"]
    assert seen["measure"].__name__ == "real_measure_point"
    assert oa.measure_point.__name__ == "measure_point" and "pouring" not in ok.load_library()  # restored


def test_measurement_extras_locate_glass_on_the_table_and_thin_parts_in_front():
    from types import SimpleNamespace
    from spar.geometry import make_T
    from spar.types import CameraIntrinsics
    from spar_real.measure import real_measure_point
    import spar_real.measure as M
    K = CameraIntrinsics(fx=300.0, fy=300.0, cx=31.5, cy=23.5, width=64, height=48)
    R = np.column_stack([[0, -1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)
    cam = SimpleNamespace(rgb_intrinsics=K, depth_intrinsics=K, T_base_camera=make_T(R, [1.4, 0.0, 0.0]))
    obs = SimpleNamespace(cameras={"side": cam})
    pb = np.full((48, 64, 3), np.nan)
    pb[:, :] = [0.40, 0.0, 0.0]          # a wall 1 m away
    pb[20:28, 28:36] = [0.43, 0.0, 0.0]  # a thin part 3 cm in front of it
    M.measure_point = lambda *a, **k: {"xyz_m": [0.40, 0.0, 0.0]}
    M._base_points_image = lambda c: pb
    try:
        out = real_measure_point(obs, (31.5, 23.5), -0.1)
    finally:
        import importlib
        importlib.reload(M)
    assert np.allclose(out["nearest_surface_xyz_m"], [0.43, 0.0, 0.0])
    assert np.allclose(out["xyz_m"], [0.43, 0.0, 0.0])  # the thin part, not the wall behind it
    assert np.allclose(out["background_xyz_m"], [0.40, 0.0, 0.0])
    assert "ray_at_table_m" not in out  # this ray runs level with the camera: it never meets the table below


def test_a_pinched_thin_wall_counts_as_held():
    arm = FakeArm()
    arm.holding_pulse = 30  # 3 mm between the fingers
    a = agent(arm)
    log, _, closed = a.run_program(a.robot, program())
    assert log[2]["something_between_fingers"] is True and not any("skipped" in e for e in log)


def test_one_pass_ends_after_the_program_without_another_model_call():
    a = RealOpenAgent.__new__(RealOpenAgent)
    a.opt = {"one_pass": True}
    tr = {}
    step, program = a._plan_round("x", None, None, {"step": {}}, {"round": 1}, tr)
    assert step["task_done"] and program is None and tr["one_pass_ended"]
    a.opt = {"one_pass": True, "stage_by_stage": False}
    import spar.open.agent as oa
    orig = oa.OpenAgent._system
    oa.OpenAgent._system = lambda self, g, s: "The robot is a 7-joint arm."
    try:
        from spar_real.open_real import ONE_PASS_NOTE
        assert RealOpenAgent._system(a, (1280, 720), 100).endswith(ONE_PASS_NOTE)
    finally:
        oa.OpenAgent._system = orig


def test_one_pass_runs_the_whole_program_even_when_a_check_fails():
    arm = FakeArm()  # nothing ends up between the fingers: every must_hold check fails
    a = agent(arm)
    a.opt = {"one_pass": True}
    log, _, _ = a.run_program(a.robot, program())
    assert log[2]["something_between_fingers"] is False and not any("skipped" in e for e in log)
    assert [e.get("gripper_now") for e in log if "gripper_now" in e] == ["closed", "open"]  # it still releases
    a.opt = {}
    log, _, _ = a.run_program(a.robot, program())
    assert all("skipped" in e for e in log[3:])  # the staged / multi-round mode still acts on the check


def test_a_squeezed_rim_still_counts_as_held():
    arm = FakeArm()
    arm.holding_pulse = 10  # 1 mm between the fingers
    a = agent(arm)
    log, _, _ = a.run_program(a.robot, program())
    assert log[2]["something_between_fingers"] is True and not any("skipped" in e for e in log)


def test_a_gripper_left_closed_on_nothing_is_opened_before_the_program():
    arm = FakeArm()
    arm.gripper = 0  # an earlier empty grasp or an interrupted run left the fingers closed
    arm.holding_pulse = 300
    a = agent(arm)
    log, _, _ = a.run_program(a.robot, program())
    first_move = next(i for i, c in enumerate(arm.calls) if c[0] == "set_position")
    opens = [i for i, c in enumerate(arm.calls) if c[0] == "set_gripper_position" and c[1] > 0]
    assert opens and opens[0] < first_move
    assert log[0]["name"] == "open gripper before the program"
    assert log[3]["something_between_fingers"] is True


def test_an_open_gripper_is_not_touched_before_the_program():
    arm = FakeArm()
    arm.holding_pulse = 300
    a = agent(arm)
    log, _, _ = a.run_program(a.robot, program())
    first_move = next(i for i, c in enumerate(arm.calls) if c[0] == "set_position")
    assert not [c for c in arm.calls[:first_move] if c[0] == "set_gripper_position"]
    assert log[0]["name"] == "above"
