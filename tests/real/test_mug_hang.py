"""Hanging a mug: the handle opening is brought across the peg, threaded past its tip and lowered onto it."""
import numpy as np

from spar_real.mug_hang import PARAMS, hang_program

R_NOM = np.diag([1.0, -1.0, -1.0])


def setup(handle_dir=(0.0, 1.0)):
    c = np.array([0.45, 0.0, 0.10])  # rim top centre of a mug of radius 4 cm
    h = np.r_[handle_dir, 0.0] / np.linalg.norm(handle_dir)
    rim = c - 0.04 * h
    handle_outer = c + 0.075 * h - np.array([0, 0, 0.04])
    tip, root = np.array([0.30, 0.20, 0.22]), np.array([0.25, 0.30, 0.19])
    return rim, handle_outer, tip, root


def opening_at(T, wps, rim, handle_outer):
    """Where the handle opening is when the tool is at T (rigid with the grasp)."""
    T_grasp = dict(wps)["grasp_rim"]
    h = (handle_outer[:2] - rim[:2]) / np.linalg.norm(handle_outer[:2] - rim[:2])
    O = np.r_[handle_outer[:2] - PARAMS["handle_hole_inset_m"] * h, handle_outer[2]]
    return T[:3, :3] @ T_grasp[:3, :3].T @ (O - T_grasp[:3, 3]) + T[:3, 3]


def test_grasp_is_on_the_rim_with_the_fingers_across_the_wall():
    rim, ho, tip, root = setup()
    wps, info = hang_program(rim, ho, tip, root, R_NOM, PARAMS)
    T = dict(wps)["grasp_rim"]
    assert np.allclose(T[:3, 3], rim - [0, 0, PARAMS["rim_grasp_depth_m"]])
    assert np.allclose(T[:3, 2], [0, 0, -1]) and abs(abs(T[:3, 1] @ [0, 1, 0]) - 1) < 1e-9


def test_handle_ends_up_across_the_peg_and_the_opening_follows_the_peg_axis():
    for hd in ((0.0, 1.0), (1.0, 0.3), (-0.7, -0.7)):
        rim, ho, tip, root = setup(hd)
        wps, info = hang_program(rim, ho, tip, root, R_NOM, PARAMS)
        d = dict(wps)
        u = (root - tip) / np.linalg.norm(root - tip)
        lift = np.array([0, 0, PARAMS["above_peg_m"]])
        assert np.allclose(opening_at(d["align"], wps, rim, ho), tip - PARAMS["outside_tip_m"] * u + lift, atol=1e-9)
        assert np.allclose(opening_at(d["thread"], wps, rim, ho), tip + PARAMS["past_tip_m"] * u + lift, atol=1e-9)
        low = opening_at(d["lower"], wps, rim, ho)
        assert np.isclose(low[2], tip[2] + PARAMS["past_tip_m"] * u[2] + PARAMS["above_peg_m"] - PARAMS["drop_m"])
        # the handle direction after the turn is horizontal and perpendicular to the peg
        h_new = d["thread"][:3, :3] @ d["grasp_rim"][:3, :3].T @ np.r_[np.asarray(hd) / np.linalg.norm(hd), 0]
        assert abs(h_new @ np.r_[u[:2] / np.linalg.norm(u[:2]), 0]) < 1e-9 and abs(info["turn_deg"]) <= 90


def test_release_leaves_straight_up():
    rim, ho, tip, root = setup()
    d = dict(hang_program(rim, ho, tip, root, R_NOM, PARAMS)[0])
    assert np.allclose(d["release_up"][:2, 3], d["lower"][:2, 3])
    assert np.isclose(d["release_up"][2, 3] - d["lower"][2, 3], PARAMS["release_up_m"])
