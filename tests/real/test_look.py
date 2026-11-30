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
