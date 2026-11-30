"""The parcel skill's geometry: grasp orientation from the alignment line, depth, set-down places."""
import numpy as np

from spar_real.parcels import PARAMS, SCHEMA, closing_axis, free_spots, grasp_pose, local_surface

R_NOM = np.diag([1.0, -1.0, -1.0])


def test_fingers_close_across_the_alignment_line():
    for d in ([1, 0], [0.6, 0.8], [-0.3, 1.0]):
        c = closing_axis(np.array(d, float))
        assert abs(c @ np.r_[d, 0] / np.linalg.norm(d)) < 1e-9 and abs(c[2]) < 1e-12
        T = grasp_pose([0.4, 0.1, 0.12], np.array(d, float), 0.0, R_NOM, 0.03, 0.016)
        assert np.allclose(T[:3, 2], [0, 0, -1])                    # straight down
        assert abs(abs(T[:3, 1] @ c) - 1) < 1e-9                    # tool y = finger closing axis
        assert np.isclose(T[2, 3], 0.09)                           # 3 cm below the surface


def test_grasp_never_goes_below_the_finger_clearance():
    T = grasp_pose([0.4, 0.1, 0.03], np.array([1.0, 0.0]), -0.01, R_NOM, 0.03, 0.016)
    assert np.isclose(T[2, 3], 0.006)


def test_set_down_places_spread_out_from_the_centre():
    spots = free_spots([0.4, -0.3], 0.12)
    assert np.allclose(spots[0], [0.4, -0.3]) and len(spots) == 25
    d = [np.linalg.norm(s - spots[0]) for s in spots[1:9]]
    assert np.allclose(d, 0.12)


def test_schema_asks_for_the_ends_of_each_parcel_not_a_grasp_point():
    item = SCHEMA["properties"]["parcels_to_pick"]["items"]
    assert "ends" in item["required"] and "grasp_point" not in item["properties"]


def test_grasp_is_in_the_middle_between_the_ends_and_lined_up_with_them():
    from types import SimpleNamespace
    from spar_real.parcels import ParcelAgent
    v, u = np.mgrid[0:60, 0:80]
    pb = np.stack([0.3 + 0.002 * u, 0.002 * (v - 30), 0.06 - 0.0005 * np.abs(u - 40)], -1).astype(float)
    a = ParcelAgent.__new__(ParcelAgent)
    a.cfg = SimpleNamespace(perception=SimpleNamespace(finger_table_clearance_m=0.016))
    T, why = a._grasp(pb, {"id": "p", "ends": [[20, 30], [60, 30]]}, 1.0, 0.0, R_NOM)
    assert not why and np.allclose(T[:2, 3], [0.38, 0.0]) and np.isclose(T[2, 3], 0.06 - PARAMS["grasp_depth_m"], atol=1e-3)
    assert abs(T[:3, 1] @ [1, 0, 0]) < 1e-9  # fingers close across the length


def test_local_surface_finds_the_point_and_the_long_direction():
    v, u = np.mgrid[0:60, 0:80]
    pb = np.stack([0.4 + 0.002 * (u - 40), 0.002 * (v - 30), np.full(u.shape, 0.05)], -1).astype(float)
    pb[np.abs(v - 30) > 3] = np.nan  # a strip 1.4 cm wide along x
    m = local_surface(pb, (40, 30))
    assert np.allclose(m["xyz_m"], [0.4, 0.0, 0.05]) and abs(abs(m["long_xy"][0]) - 1) < 1e-6
    assert local_surface(pb, (40, 50)) is None



def test_drops_into_the_box_spread_a_little_around_the_point():
    from spar_real.parcels import ParcelAgent
    a = ParcelAgent.__new__(ParcelAgent)
    used = []
    for _ in range(3):
        used.append(a._spot(None, [0.3, 0.1], 0.0, used, into_box=True))
    assert np.allclose(used[0], [0.3, 0.1])
    assert all(np.isclose(np.linalg.norm(u - [0.3, 0.1]), 0.04) for u in used[1:]) and not np.allclose(used[1], used[2])


def test_pixel_rays_land_on_the_table_plane():
    from types import SimpleNamespace
    from spar.geometry import make_T
    from spar.types import CameraIntrinsics
    from spar_real.parcels import pixel_on_table
    K = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=180.0, width=640, height=360)
    cam = SimpleNamespace(rgb_intrinsics=K, T_base_camera=make_T(np.diag([1.0, -1.0, -1.0]), [0.4, 0.0, 1.0]))
    assert np.allclose(pixel_on_table(cam, (320, 180), 0.0), [0.4, 0.0])
    assert np.allclose(pixel_on_table(cam, (420, 180), 0.0), [0.6, 0.0])


def test_one_pass_asks_for_every_parcel_and_runs_one_round():
    from spar_real.parcels import ParcelAgent, ONE_PASS_NOTE, SYSTEM
    assert "EVERY parcel" in ONE_PASS_NOTE and "At most {max_per_round}" in SYSTEM
    a = ParcelAgent.__new__(ParcelAgent)
    assert a.one_pass is False and a.act_on_checks is True
