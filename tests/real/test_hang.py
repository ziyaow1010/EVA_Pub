"""Hanging an object by a loop: the loop opening is brought across the peg, threaded past its tip, lowered onto it."""
import numpy as np

from spar_real.hang import PARAMS, hang_program

R_NOM = np.diag([1.0, -1.0, -1.0])


def setup(loop_dir=(0.0, 1.0)):
    """A mug-like object: grasped on its rim opposite the loop, fingers closing toward its centre."""
    c = np.array([0.45, 0.0, 0.10])
    h = np.r_[loop_dir, 0.0] / np.linalg.norm(loop_dir)
    grasp = c - 0.04 * h
    loop_outer = c + 0.075 * h - np.array([0, 0, 0.04])
    return grasp, c, loop_outer, np.array([0.30, 0.20, 0.22]), np.array([0.25, 0.30, 0.19])


def opening_at(T, d, grasp, loop_outer):
    T_g = d["grasp"]
    h = (loop_outer[:2] - grasp[:2]) / np.linalg.norm(loop_outer[:2] - grasp[:2])
    O = np.r_[loop_outer[:2] - PARAMS["loop_hole_inset_m"] * h, loop_outer[2]]
    return T[:3, :3] @ T_g[:3, :3].T @ (O - T_g[:3, 3]) + T[:3, 3]


def test_grasp_from_above_with_the_fingers_along_the_given_line():
    g, ca, lo, tip, root = setup()
    d = dict(hang_program(g, ca, lo, tip, root, R_NOM, PARAMS)[0])
    T = d["grasp"]
    assert np.allclose(T[:3, 3], g - [0, 0, PARAMS["grasp_depth_m"]]) and np.allclose(T[:3, 2], [0, 0, -1])
    assert abs(abs(T[:3, 1] @ [0, 1, 0]) - 1) < 1e-9


def test_closing_direction_is_independent_of_the_loop_direction():
    g, _, lo, tip, root = setup()
    d = dict(hang_program(g, g + [0.03, 0.0, 0.0], lo, tip, root, R_NOM, PARAMS)[0])  # close along x, loop along y
    assert abs(abs(d["grasp"][:3, 1] @ [1, 0, 0]) - 1) < 1e-9


def test_loop_ends_up_across_the_peg_and_the_opening_follows_the_peg_axis():
    for ld in ((0.0, 1.0), (1.0, 0.3), (-0.7, -0.7)):
        g, ca, lo, tip, root = setup(ld)
        wps, info = hang_program(g, ca, lo, tip, root, R_NOM, PARAMS)
        d = dict(wps)
        u = (root - tip) / np.linalg.norm(root - tip)
        lift = np.array([0, 0, PARAMS["above_peg_m"]])
        assert np.allclose(opening_at(d["align"], d, g, lo), tip - PARAMS["outside_tip_m"] * u + lift, atol=1e-9)
        assert np.allclose(opening_at(d["thread"], d, g, lo), tip + PARAMS["past_tip_m"] * u + lift, atol=1e-9)
        h_new = d["thread"][:3, :3] @ d["grasp"][:3, :3].T @ np.r_[np.asarray(ld) / np.linalg.norm(ld), 0]
        assert abs(h_new @ np.r_[u[:2] / np.linalg.norm(u[:2]), 0]) < 1e-9 and abs(info["turn_deg"]) <= 90


def test_release_leaves_straight_up():
    g, ca, lo, tip, root = setup()
    d = dict(hang_program(g, ca, lo, tip, root, R_NOM, PARAMS)[0])
    assert np.allclose(d["release_up"][:2, 3], d["lower"][:2, 3])
    assert np.isclose(d["release_up"][2, 3] - d["lower"][2, 3], PARAMS["release_up_m"])


def test_a_thin_part_is_measured_on_its_own_layer_not_the_background():
    from spar_real.measure import foreground_point
    pb = np.zeros((40, 40, 3))
    pb[..., 0] = 0.40
    pb[..., 2] = 0.0                     # table behind, 1 m from the camera at x = 1.4
    pb[:, 18:22, 0], pb[:, 18:22, 2] = 0.40, 0.05   # a 4-pixel-wide handle 5 cm up, nearer the camera
    cam = np.array([1.4, 0.0, 0.05])
    pb_near = pb.copy()
    pb_near[:, 18:22, 0] = 0.43
    p = foreground_point(pb_near, cam, (20, 20))
    assert np.isclose(p[2], 0.05) and np.isclose(p[0], 0.43)


def test_implausible_points_are_reported_for_the_model_to_correct():
    from spar_real.hang import point_problems
    good = {"grasp": np.array([0.42, 0.06, 0.07]), "loop_outer": np.array([0.38, 0.16, 0.03]),
            "peg_tip": np.array([0.39, 0.27, 0.13]), "peg_root": np.array([0.39, 0.34, 0.12])}
    assert point_problems(good, PARAMS) == []
    bad = dict(good, peg_tip=np.array([0.22, 0.51, 0.06]))  # fell on the bowls behind the peg
    assert any("background" in p for p in point_problems(bad, PARAMS))


def _agent(rounds_out, enabled=True):
    from types import SimpleNamespace
    from spar_real.hang import HangAgent
    a = HangAgent.__new__(HangAgent)
    a.params = dict(PARAMS, max_rounds=3)
    a.rec = SimpleNamespace(save_observation=lambda *x, **k: None)
    a.robot = SimpleNamespace(_motion_enabled=enabled, tcp_T_base=lambda: np.eye(4), now=lambda: 0.0,
                              arm=SimpleNamespace(get_servo_angle=lambda **k: (0, [0.0] * 7)))
    a._observe_for_planner = lambda: None
    seen = []
    a._round = lambda n, *rest: (seen.append(n), rounds_out(n))[1]
    return a, seen


def test_rounds_continue_until_the_model_says_it_hangs():
    a, seen = _agent(lambda n: ("done",) if n == 2 else ("next", "fell"))
    tr = a.run("hang the cup")
    assert seen == [0, 1, 2] and tr["claimed_success"] is True


def test_a_stop_ends_the_rounds_and_a_dry_run_plans_one():
    a, seen = _agent(lambda n: ("stop", False, "manipulation_pose_error", "not hanging after 3 rounds"))
    assert a.run("x")["claimed_success"] is False and seen == [0]
    a, seen = _agent(lambda n: ("next", "planned"), enabled=False)
    assert a.run("x")["claimed_success"] is None and seen == [0]
