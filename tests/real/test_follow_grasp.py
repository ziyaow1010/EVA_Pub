from types import SimpleNamespace

import numpy as np

from spar_real.open_real import RealOpenAgent


def _wp(name, xyz):
    return SimpleNamespace(name=name, position_m=list(xyz))


def test_the_lift_follows_a_corrected_grasp_and_the_place_stays():
    wps = [_wp("hover", (0.47, -0.122, -0.06)), _wp("grip", (0.481, -0.164, -0.19)),
           _wp("lift", (0.46, -0.122, -0.05)), _wp("over", (0.445, -0.032, -0.05)), _wp("lower", (0.445, -0.032, -0.12))]
    moved = RealOpenAgent._follow_corrected_grasp(wps, 1, np.array([0.47, -0.122]))
    assert moved == ["lift"]
    assert np.allclose(wps[2].position_m, [0.471, -0.164, -0.05])
    assert np.allclose(wps[3].position_m, [0.445, -0.032, -0.05]) and np.allclose(wps[4].position_m[:2], [0.445, -0.032])


def test_the_place_follows_the_grasps_correction_up_to_the_next_grasp():
    def wp(name, xyz, g=None):
        return SimpleNamespace(name=name, position_m=list(xyz), gripper_after_arrival=g)
    wps = [wp("hover", (0.47, -0.122, -0.06)), wp("grip", (0.441, -0.122, -0.19), "closed"),
           wp("lift", (0.441, -0.122, -0.05)), wp("over", (0.40, -0.06, -0.05)), wp("lower", (0.40, -0.06, -0.15), "open"),
           wp("up", (0.40, -0.06, -0.05)), wp("next_grip", (0.30, 0.1, -0.19), "closed"), wp("after", (0.30, 0.1, -0.05))]
    moved = RealOpenAgent._carry_correction_to_place(wps, 1, np.array([0.47, -0.122]), ["lift"])
    assert moved == ["over", "lower", "up"]
    assert np.allclose(wps[4].position_m, [0.371, -0.06, -0.15])
    assert np.allclose(wps[6].position_m[:2], [0.30, 0.1]) and np.allclose(wps[2].position_m[:2], [0.441, -0.122])


def test_the_cell_knowledge_dirs_join_the_library():
    from spar_real.open_real import real_library
    lib = real_library(("x5_cell/skills",))
    assert "stacking_bowls" in lib and "open_containers" in lib
    assert "stacking_bowls" not in real_library(())


def test_the_robot_note_is_the_cells():
    from spar.config import SparConfig
    from spar_real.open_real import robot_note
    cfg = SparConfig.from_yaml("configs/experiments/tm004_x5_open_onepass_claude_code.yaml")
    P = SimpleNamespace(gripper_open_pulse=850.0, gripper_closed_pulse=0.0, gripper_m_per_pulse=1.1176e-4)
    T = np.eye(4)
    T[2, 3] = 0.185
    note = robot_note(cfg, SimpleNamespace(P=P, T_flange_tcp=T))
    assert "TM004-850-X5" in note and "7 joints" in note and "95 mm" in note and "18.5 cm" in note
    assert "UFACTORY" not in note


def test_a_place_centres_on_the_top_under_it_and_ignores_what_is_held():
    from spar_real.look import centre_on_top
    rng = np.random.default_rng(0)
    table = np.c_[rng.uniform(0.3, 0.6, (4000, 2)), np.full(4000, -0.244)]
    brick = np.c_[rng.uniform([0.44, -0.10], [0.50, -0.07], (800, 2)), np.full(800, -0.20)]       # top of a brick
    other = np.c_[rng.uniform([0.40, -0.04], [0.43, -0.01], (400, 2)), np.full(400, -0.205)]     # a neighbour
    held = np.c_[rng.uniform([0.45, -0.09], [0.49, -0.06], (300, 2)), np.full(300, -0.10)]        # in the hand
    new, info = centre_on_top(np.vstack([table, brick, other, held]), (0.49, -0.06, -0.17), -0.244, below_z=-0.165)
    assert info["found"] and np.allclose(new[:2], [0.47, -0.085], atol=0.004) and new[2] == -0.17
    new, info = centre_on_top(table, (0.49, -0.06, -0.17), -0.244, below_z=-0.165)
    assert not info["found"] and np.allclose(new, [0.49, -0.06, -0.17])


def test_shift_near_moves_the_place_its_hover_and_retreat_only():
    def wp(name, xyz, g=None):
        return SimpleNamespace(name=name, position_m=list(xyz), gripper_after_arrival=g)
    wps = [wp("hover", (0.34, -0.1, -0.1)), wp("grip", (0.34, -0.1, -0.215), "closed"), wp("lift", (0.34, -0.1, -0.08)),
           wp("over", (0.49, -0.075, -0.08)), wp("place", (0.49, -0.075, -0.172), "open"), wp("up", (0.49, -0.075, -0.06)),
           wp("grip2", (0.49, -0.075, -0.2), "closed")]
    moved = RealOpenAgent._shift_near(wps, 2, (0.49, -0.075), np.array([-0.02, -0.01]))
    assert moved == ["over", "place", "up"]
    assert np.allclose(wps[4].position_m, [0.47, -0.085, -0.172]) and np.allclose(wps[6].position_m[:2], [0.49, -0.075])
