"""Pouring edge to edge: the source comes beside the target, its lip just over the near rim, and tips about it."""
import numpy as np
from types import SimpleNamespace

from spar.geometry import make_T
from spar.types import CameraIntrinsics
from spar_real.pour import PARAMS, pour_program, rim_height_above

R_NOM = np.diag([1.0, -1.0, -1.0])
TABLE = 0.0


def program(lip=(0.45, 0.04, 0.085)):
    grasp = np.array([0.45, -0.08, 0.07])          # handle side
    close_along = grasp + [0.03, 0.0, 0.0]
    lip = np.array(lip)                              # rim opposite the handle
    target, rim_near = np.array([0.40, 0.25]), np.array([0.40, 0.215])  # 3.5 cm radius, near edge toward -y
    return pour_program(grasp, close_along, lip, rim_near, target, 0.145, TABLE, R_NOM, PARAMS), grasp, lip


def at(T, d, grasp, p):
    T_g = d["grasp"]
    return T[:3, :3] @ T_g[:3, :3].T @ (p - T_g[:3, 3]) + T[:3, 3]


def test_the_lip_comes_across_to_the_rim_edge_and_stays_there_while_tipping():
    (prog, info), grasp, lip = program()
    d = {n: T for n, T, _ in prog}
    edge = np.array([0.40, 0.215 + PARAMS["lip_over_rim_m"], 0.145 + PARAMS["lip_above_rim_m"]])
    for n in [n for n, _, _ in prog if "tilt_" in n] + ["to_edge", "upright"]:
        assert np.allclose(at(d[n], d, grasp, lip), edge, atol=1e-9)
    beside = at(d["beside"], d, grasp, lip)
    assert np.isclose(beside[2], edge[2]) and np.isclose(beside[1], 0.215 - PARAMS["beside_m"])  # level, outside


def test_the_source_never_comes_over_the_target_except_the_lip():
    (prog, _), grasp, lip = program()
    d = {n: T for n, T, _ in prog}
    centre = np.array([0.45, -0.02, 0.0425])  # a point inside the source, between handle and lip, low down
    for n in ["beside", "to_edge"] + [n for n, _, _ in prog if n.startswith("tilt_")]:
        p = at(d[n], d, grasp, centre)
        assert p[1] < 0.215 or p[2] > 0.145  # outside the target's near edge, or above its rim


def test_a_short_target_raises_the_lip_so_the_source_clears_the_table():
    grasp, lip = np.array([0.45, -0.08, 0.07]), np.array([0.45, 0.04, 0.085])
    prog, info = pour_program(grasp, grasp + [0.03, 0, 0], lip, np.array([0.40, 0.215]), np.array([0.40, 0.25]),
                              0.04, TABLE, R_NOM, PARAMS)
    assert np.isclose(info["lip_z_m"], round(0.085 + PARAMS["table_clear_m"], 3))


def test_actions_and_return():
    (prog, _), grasp, lip = program()
    acts = [(n, a) for n, _, a in prog if a]
    assert acts == [("grasp", "close"), ("tilt_105", "hold"), ("set_down", "open")]


def test_rim_height_from_a_ray_without_depth():
    K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=180.0, width=640, height=360)
    R = np.column_stack([[0, -1, 0], [0, 0, -1], [-1, 0, 0]]).astype(float)  # camera axes in the base frame
    cam = SimpleNamespace(rgb_intrinsics=K, T_base_camera=make_T(R, [1.4, 0.0, 0.5]))
    p = np.array([0.4, 0.0, 0.15])
    pc = R.T @ (p - [1.4, 0.0, 0.5])
    uv = (K.fx * pc[0] / pc[2] + K.cx, K.fy * pc[1] / pc[2] + K.cy)
    assert np.isclose(rim_height_above(cam, uv, [0.4, 0.0]), 0.15)
