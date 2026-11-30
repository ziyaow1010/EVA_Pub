import numpy as np
from scipy.spatial.transform import Rotation

from spar.geometry import make_T
from spar_real.robot_target import candidates, pick, solve, table_frame, target_points

H, W = 240, 320
TABLE_Z = -0.006


def _cam():
    """A fixed camera across the table, 0.35 m up, looking back at the robot and 15 deg down."""
    R = Rotation.from_euler("xyz", [-90 - 15, 0, 90], degrees=True).as_matrix()
    return make_T(R, [0.95, -0.18, TABLE_Z + 0.35])


def _scene(T_bc, tip_xyz, rng):
    """Point image in camera frame: a table grid (z = TABLE_Z) with a closed-fingertip block hanging from tip_xyz
    (2 cm square, 4 cm tall) and a link block above it; pixels keep their identity across captures."""
    xs, ys = np.meshgrid(np.linspace(0.1, 0.8, W), np.linspace(-0.45, 0.35, H))
    P = np.stack([xs, ys, np.full_like(xs, TABLE_Z)], -1)
    for (dx, z0, z1) in [(0.01, 0.0, 0.04), (0.03, 0.10, 0.25)]:
        m = (np.abs(xs - tip_xyz[0]) < dx) & (np.abs(ys - tip_xyz[1]) < dx)
        P[m, 2] = tip_xyz[2] + rng.uniform(z0, z1, m.sum())  # stands in for the arm at that pixel
    Ti = np.linalg.inv(T_bc)
    Pc = P.reshape(-1, 3) @ Ti[:3, :3].T + Ti[:3, 3]
    # the "camera" sees nearer points where the arm is: depth decreases there, as for a real occluder
    return Pc.reshape(H, W, 3)


def _occluding(T_bc, tip, rng):
    Pc = _scene(T_bc, tip, rng)
    bg = _scene(T_bc, np.array([9.0, 9.0, 0.0]), rng)
    moved = np.linalg.norm(Pc - bg, axis=-1) > 1e-9
    # make arm pixels nearer than the background by pulling them towards the camera
    Pc[moved] = Pc[moved] * 0.8
    return Pc


def test_solve_recovers_planar_motion():
    rng = np.random.default_rng(0)
    tcp = [np.array([0.35 + 0.05 * i, -0.05 * i, 0.15 + 0.08 * (i % 2)]) for i in range(5)]
    ang, t = 0.7, np.array([0.2, -0.3])
    c, s = np.cos(-ang), np.sin(-ang)
    seen = [np.r_[np.array([[c, -s], [s, c]]) @ (p[:2] - t), p[2] - 0.4] + rng.normal(0, 0.001, 3) for p in tcp]
    a2, t2, z2, res = solve(seen, tcp)
    assert abs(a2 - ang) < 0.01 and np.allclose(t2, t, atol=0.005) and abs(z2 - 0.4) < 0.003
    assert res.max() < 0.006


def test_target_points_grid_at_one_height():
    T = make_T(np.eye(3), [0.4, 0.0, 0.15])
    pts = np.array([P[:3, 3] for P in target_points(T)])
    assert len(pts) == 9 and np.allclose(pts[:, 2], 0.15) and np.allclose(pts[0], [0.4, 0.0, 0.15])
    assert np.isclose(np.ptp(pts[:, 0]), 0.10) and np.isclose(np.ptp(pts[:, 1]), 0.10)


def _person(P_cam, T_bc, xy, rng):
    """A person walking past: a tall block standing on the table-frame grid at xy."""
    xs, ys = np.meshgrid(np.linspace(0.1, 0.8, W), np.linspace(-0.45, 0.35, H))
    m = (np.abs(xs - xy[0]) < 0.04) & (np.abs(ys - xy[1]) < 0.04)
    P = np.stack([xs, ys, TABLE_Z + rng.uniform(0.02, 0.4, xs.shape)], -1)
    Ti = np.linalg.inv(T_bc)
    Pc = (P.reshape(-1, 3) @ Ti[:3, :3].T + Ti[:3, 3]).reshape(H, W, 3)
    P_cam[m] = Pc[m]
    return P_cam


TIPS = [np.array([0.40, -0.05, 0.15]), np.array([0.45, 0.0, 0.15]), np.array([0.45, -0.10, 0.15]),
        np.array([0.35, -0.10, 0.15]), np.array([0.35, 0.0, 0.15])]


def test_fingertips_are_the_lowest_moving_points():
    rng = np.random.default_rng(1)
    T_bc = _cam()
    caps = [_scene(T_bc, p, rng) for p in TIPS]
    R0, d = table_frame(caps[0])
    seen, rms = pick(candidates(caps, R0, d), TIPS)
    assert all(s is not None for s in seen) and rms < 0.015


def test_a_person_walking_past_is_not_taken_for_the_fingertips():
    rng = np.random.default_rng(2)
    T_bc = _cam()
    walk = [(0.15, 0.30), (0.2, 0.25), (0.75, -0.4), (0.15, -0.4), (0.7, 0.3)]
    caps = [_person(_scene(T_bc, p, rng), T_bc, w, rng) for p, w in zip(TIPS, walk)]
    R0, d = table_frame(caps[0])
    seen, rms = pick(candidates(caps, R0, d), TIPS)
    assert sum(s is not None for s in seen) >= 4 and rms < 0.015
