import numpy as np

from spar_real.look import MAX_SHIFT_M, relocate_grasp

TABLE = -0.01


def _scene(boxes, n=3000, seed=0):
    """Points of a flat table plus boxes (cx, cy, half_x, half_y, top_z)."""
    rng = np.random.default_rng(seed)
    t = np.c_[rng.uniform(0, 0.6, n), rng.uniform(-0.3, 0.3, n), np.full(n, TABLE)]
    pts = [t]
    for cx, cy, hx, hy, top in boxes:
        m = 800
        pts.append(np.c_[rng.uniform(cx - hx, cx + hx, m), rng.uniform(cy - hy, cy + hy, m), np.full(m, top)])
    return np.concatenate(pts)


def test_object_still_there_keeps_xy_and_depth_in_range():
    new, info = relocate_grasp(_scene([(0.3, 0.0, 0.05, 0.03, 0.04)]), [0.3, 0.0, 0.02], TABLE)
    assert info["found"] and not info["moved_xy"]
    assert np.allclose(new[:2], [0.3, 0.0])
    assert 0.04 - 0.03 - 1e-9 <= new[2] <= 0.04 - 0.01 + 1e-9


def test_moved_object_is_followed():
    new, info = relocate_grasp(_scene([(0.35, 0.04, 0.02, 0.02, 0.04)]), [0.3, 0.0, 0.02], TABLE)
    assert info["moved_xy"]
    assert np.linalg.norm(new[:2] - [0.35, 0.04]) < 0.02


def test_shift_is_capped():
    new, _ = relocate_grasp(_scene([(0.39, 0.0, 0.01, 0.01, 0.04)]), [0.3, 0.0, 0.02], TABLE)
    assert np.linalg.norm(new[:2] - [0.3, 0.0]) <= MAX_SHIFT_M + 1e-9


def test_raised_object_lifts_the_grasp_and_collapsed_one_lowers_it():
    up, _ = relocate_grasp(_scene([(0.3, 0.0, 0.05, 0.03, 0.09)]), [0.3, 0.0, 0.02], TABLE)
    assert up[2] >= 0.09 - 0.03 - 1e-9
    down, _ = relocate_grasp(_scene([(0.3, 0.0, 0.05, 0.03, 0.015)]), [0.3, 0.0, 0.05], TABLE)
    assert down[2] <= 0.015 - 0.01 + 1e-9 and down[2] >= TABLE + 0.008 - 1e-9


def test_nothing_near_keeps_the_plan():
    new, info = relocate_grasp(_scene([]), [0.3, 0.0, 0.02], TABLE)
    assert not info["found"] and np.allclose(new, [0.3, 0.0, 0.02])


def _rim_and_walls(x, y, rim_z, n_rim=50, n_wall=700, seed=1):
    """Around a grasp point on a thin bowl rim, what the wrist camera returned on 2026-12-04: a few points on the
    3 mm rim and many on the walls below it (inside and the near outside), mostly low down: their 80th percentile
    was 3.4 cm below the rim."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.25, 0.25, n_rim)  # the rim crosses the point along y (radius 6.8 cm, centre at +x)
    r = rng.uniform(0.065, 0.068, n_rim)
    rim = np.c_[x + 0.0665 - r * np.cos(a), y + r * np.sin(a), np.full(n_rim, rim_z)]
    wall = np.c_[x + rng.uniform(-0.012, 0.012, n_wall), y + rng.uniform(-0.012, 0.012, n_wall),
                 rng.uniform(TABLE + 0.013, rim_z - 0.025, n_wall)]
    return np.concatenate([rim, wall])


def test_a_thin_rim_keeps_the_planned_depth_below_it():
    """The grasp 1.8 cm below a bowl's rim was moved 2.6 cm deeper (2026-12-04): the walls around the rim were
    taken for the surface. The rim is the top of what is under the fingers."""
    rim_z = TABLE + 0.063
    planned = [0.374, 0.0, rim_z - 0.018]
    new, info = relocate_grasp(np.concatenate([_scene([]), _rim_and_walls(0.374, 0.0, rim_z)]), planned, TABLE)
    assert info["found"] and not info["moved_xy"]
    assert abs(info["surface_z_m"] - rim_z) < 0.003, info
    assert abs(new[2] - planned[2]) < 1e-9, (new, info)


def test_a_few_stray_points_above_the_top_do_not_lift_the_grasp():
    rng = np.random.default_rng(3)
    stray = np.c_[0.3 + rng.uniform(-0.01, 0.01, 4), rng.uniform(-0.01, 0.01, 4), np.full(4, 0.12)]
    new, info = relocate_grasp(np.concatenate([_scene([(0.3, 0.0, 0.05, 0.03, 0.04)]), stray]), [0.3, 0.0, 0.02],
                               TABLE)
    assert abs(info["surface_z_m"] - 0.04) < 0.002 and abs(new[2] - 0.02) < 1e-9, info
