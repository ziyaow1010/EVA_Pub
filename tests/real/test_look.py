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


def _bowl(cx, cy, rim_z, r=0.071, floor_h=0.018, seed=4):
    """A bowl seen from above: its rim (3 mm wide), its inside wall sloping down to a floor floor_h above the table."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, 3000)
    rr = rng.uniform(r - 0.003, r, 3000)
    rim = np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a), np.full(3000, rim_z)]
    t = rng.uniform(0, 1, 6000)
    b = rng.uniform(0, 2 * np.pi, 6000)
    rad = 0.035 + t * (r - 0.006 - 0.035)
    wall = np.c_[cx + rad * np.cos(b), cy + rad * np.sin(b), TABLE + floor_h + t * (rim_z - TABLE - floor_h)]
    fl = rng.uniform(0, 0.035, 2000)
    c = rng.uniform(0, 2 * np.pi, 2000)
    floor = np.c_[cx + fl * np.cos(c), cy + fl * np.sin(c), np.full(2000, TABLE + floor_h)]
    return np.concatenate([rim, wall, floor])


def test_a_rim_grasp_planned_inside_the_bowl_goes_to_the_rim_not_the_floor():
    """2026-12-05, X5: a rim grasp planned 4 cm inside the rim (y from the fixed camera's depth) was taken down to the
    bowl's floor and the fingers met the table. The look finds the rim beside the hollow."""
    rim_z = TABLE + 0.065
    cx, cy = 0.46, -0.095
    planned = [0.47, -0.122, rim_z + 0.002]
    new, info = relocate_grasp(np.concatenate([_scene([]), _bowl(cx, cy, rim_z)]), planned, TABLE)
    assert info["to_edge"], info
    assert 0.058 < np.linalg.norm(new[:2] - [cx, cy]) < 0.075, (new, info)   # at the rim (within 1 cm)
    assert rim_z - 0.03 - 1e-9 <= new[2] <= rim_z - 0.01 + 1e-9, (new, info)
    assert new[2] > TABLE + 0.03


def test_a_collapsed_object_still_lowers_the_grasp():
    """No edge at the planned height nearby: the object is lower now, the grasp follows it down."""
    down, info = relocate_grasp(_scene([(0.3, 0.0, 0.05, 0.03, 0.03)]), [0.3, 0.0, 0.07], TABLE)
    assert not info["to_edge"] and down[2] <= 0.03 - 0.01 + 1e-9


def _cup_with_pen(cx, cy, pen_xy, rim_h=0.09, pen_top_h=0.135, seed=5):
    """A cup (rim radius 3.5 cm, rim_h tall) seen from above, a marker (radius 8 mm) standing in it."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, 2500)
    rr = rng.uniform(0.032, 0.035, 2500)
    rim = np.c_[cx + rr * np.cos(a), cy + rr * np.sin(a), np.full(2500, TABLE + rim_h)]
    b = rng.uniform(0, 2 * np.pi, 600)
    r2 = 0.008 * np.sqrt(rng.uniform(0, 1, 600))
    top = np.c_[pen_xy[0] + r2 * np.cos(b), pen_xy[1] + r2 * np.sin(b), np.full(600, TABLE + pen_top_h)]
    side = np.c_[pen_xy[0] + 0.008 * np.cos(b[:300]), pen_xy[1] + 0.008 * np.sin(b[:300]),
                 TABLE + rng.uniform(rim_h, pen_top_h, 300)]
    return np.concatenate([rim, top, side])


def test_a_pen_in_a_cup_is_centred_on_and_gripped_below_its_top():
    """2026-12-05, X5: three marker grasps missed by about a centimetre across the closing line, and one look took
    the cup's rim for the top and lifted the cup. The look centres on the pen's top, below the top."""
    pen = (0.502, 0.012)
    planned = [0.495, -0.004, TABLE + 0.135 - 0.025]
    new, info = relocate_grasp(np.concatenate([_scene([]), _cup_with_pen(0.50, 0.0, pen)]), planned, TABLE)
    assert info["centred_on_thin_top"], info
    assert np.linalg.norm(new[:2] - pen) < 0.003, (new, info)
    assert abs(info["surface_z_m"] - (TABLE + 0.135)) < 0.002
    assert TABLE + 0.135 - 0.03 - 1e-9 <= new[2] <= TABLE + 0.135 - 0.01 + 1e-9


def test_the_fingers_pass_above_the_cups_rim():
    """2026-12-05, X5: the cup's rim was 1.2 cm higher than the fixed camera said; the grasp was 2 mm below it and
    the closing fingers came down on the rim. With the closing axis, the fingertips stay 1.5 cm above the rim."""
    pen = (0.50, 0.0)
    rim_h, top_h = 0.092, 0.124
    planned = [0.50, 0.0, TABLE + rim_h - 0.002]
    pts = np.concatenate([_scene([]), _cup_with_pen(0.50, 0.0, pen, rim_h=rim_h, pen_top_h=top_h)])
    new, info = relocate_grasp(pts, planned, TABLE, closing_axis=[0.28, -0.96, 0.0])
    assert info["centred_on_thin_top"] and abs(info["swept_top_z_m"] - (TABLE + rim_h)) < 0.002, info
    assert new[2] >= TABLE + rim_h + 0.015 - 1e-9, (new, info)
    assert new[2] <= TABLE + top_h - 0.005, (new, info)
