import numpy as np
from scipy.spatial.transform import Rotation

from spar.geometry import (apply_T, backproject, invert_T, look_at_T_base_camera, make_T, project,
                                  quat_xyzw_to_R, R_to_quat_xyzw, resample_mask, scale_intrinsics)
from spar.perception.grounding import yaw_align
from spar.types import CameraIntrinsics


def test_transform_roundtrip_and_convention():
    R = Rotation.from_euler("xyz", [0.1, -0.4, 1.2]).as_matrix()
    T_ab = make_T(R, [0.3, -0.2, 0.5])
    p_b = np.random.RandomState(0).randn(10, 3)
    p_a = apply_T(T_ab, p_b)  # T_a_b maps b-coordinates into a
    assert np.allclose(apply_T(invert_T(T_ab), p_a), p_b)
    assert np.allclose(p_a[0], R @ p_b[0] + [0.3, -0.2, 0.5])


def test_quaternion_is_xyzw():
    q = R_to_quat_xyzw(Rotation.from_euler("z", np.pi / 2).as_matrix())
    assert np.allclose(q, [0, 0, np.sqrt(0.5), np.sqrt(0.5)])
    assert np.allclose(quat_xyzw_to_R([0, 0, 0, 1]), np.eye(3))


def test_backproject_project_roundtrip():
    K = CameraIntrinsics(fx=300, fy=310, cx=159.5, cy=119.5, width=320, height=240)
    depth = np.full((240, 320), 1.5, np.float32)
    pts, uv = backproject(depth, K)
    assert np.allclose(project(pts, K), uv, atol=1e-6)
    assert np.allclose(pts[:, 2], 1.5)


def test_rgb_depth_resolution_alignment():
    K_rgb = CameraIntrinsics(fx=600, fy=600, cx=319.5, cy=239.5, width=640, height=480)
    K_d = scale_intrinsics(K_rgb, 320, 240)
    mask = np.zeros((480, 640), bool)
    mask[200:280, 300:340] = True  # mask in RGB pixels
    md = resample_mask(mask, K_rgb, K_d)
    vs, us = np.nonzero(md)
    assert 100 <= vs.min() and vs.max() < 140 and 150 <= us.min() and us.max() < 170
    # a 3D point projects to consistent locations in both images
    p = np.array([[0.1, -0.05, 1.2]])
    assert np.allclose(project(p, K_rgb) / 2, project(p, K_d) + 0.25, atol=1e-9)


def test_look_at_is_optical_frame():
    T = look_at_T_base_camera([0, 0, 1], [1, 0, 1])
    assert np.allclose(T[:3, 2], [1, 0, 0])  # z forward
    assert np.allclose(T[:3, 1], [0, 0, -1])  # y down


def test_yaw_align_mod_pi():
    R0 = np.diag([1.0, -1, -1])
    R, d = yaw_align(R0, np.array([0, 1.0, 0]), np.array([1.0, 0]))
    assert abs(abs(d) - np.pi / 2) < 1e-9
    R, d = yaw_align(R0, np.array([0, 1.0, 0]), np.array([0, -1.0]))  # anti-parallel => no rotation
    assert abs(d) < 1e-9


def test_gripper_collision_check_sees_neighbour_under_hand_but_not_table():
    from spar.perception.grounding import _gripper_collisions
    occ = dict(hand_half_length_along_closing_m=0.105, hand_half_width_m=0.035, hand_bottom_above_tcp_m=0.045,
               finger_half_width_m=0.012, finger_thickness_m=0.022, finger_bottom_below_tcp_m=0.01)
    table = np.stack(np.meshgrid(np.linspace(-0.2, 0.2, 40), np.linspace(-0.2, 0.2, 40)), -1).reshape(-1, 2)
    table = np.c_[table, np.zeros(len(table))]
    can = np.c_[np.full(50, 0.08), np.linspace(-0.01, 0.01, 50), np.linspace(0.0, 0.10, 50)]  # tall, 8 cm along x
    scene = np.vstack([table, can])
    c = np.zeros(2)
    assert _gripper_collisions(table, c, np.array([1.0, 0]), 0.01, 0.0, occ) == 0
    assert _gripper_collisions(scene, c, np.array([1.0, 0]), 0.01, 0.0, occ) > 0  # hand sweeps over the can
    assert _gripper_collisions(scene, c, np.array([0, 1.0]), 0.01, 0.0, occ) == 0  # rotated 90 deg: clear


def test_min_area_rect_axes_aligns_with_box_faces_for_square_footprints():
    from spar.perception.grounding import min_area_rect_axes
    rng = np.random.RandomState(0)
    sq = rng.uniform(-0.025, 0.025, size=(400, 2))
    th = np.deg2rad(30)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    short, long_ = min_area_rect_axes(sq @ R.T)
    ang = np.rad2deg(np.arctan2(short[1], short[0])) % 90
    assert min(abs(ang - 30), abs(ang - 30 + 90), abs(ang - 30 - 90)) < 4  # a face normal, not a diagonal


def test_fit_circle_xy_recovers_centre_and_radius_from_a_partial_arc():
    from spar.perception.grounding import fit_circle_xy
    t = np.deg2rad(np.arange(-100, 130, 5))  # only part of the rim is observed
    xy = np.c_[0.5 + 0.07 * np.cos(t), -0.1 + 0.07 * np.sin(t)] + np.random.RandomState(0).normal(0, 5e-4, (len(t), 2))
    c, r = fit_circle_xy(xy)
    assert np.allclose(c, [0.5, -0.1], atol=2e-3) and abs(r - 0.07) < 2e-3


def test_rim_grasp_offset_keeps_object_centre_over_the_target():
    from spar.skills.pick_place import release_pose
    from spar.types import GeometryType, GroundingRequest, GroundingResult, GroundingStatus, SkillRequirements
    place = GroundingResult(GroundingStatus.OK, GroundingRequest("plate", GeometryType.SUPPORT_REGION,
                                                                 SkillRequirements(0.08)))
    place.region = {"center_xy_m": [0.6, 0.2], "rim_z_m": 0.02}
    p = release_pose(place, [1, 0, 0, 0], 0.04, 0.03, grasp_offset_xy_m=(0.07, 0.0))
    assert np.allclose(p.position_m, [0.67, 0.2, 0.09])  # TCP sits on the rim; the bowl centre is over the plate


def test_grasp_orientation_is_vertical_even_when_the_start_pose_is_tilted():
    from spar.geometry import level_tool, tool_tilt_deg
    R_down = np.diag([1.0, -1.0, -1.0])
    for tilt_deg, axis in ((0.0, "x"), (4.0, "y"), (25.0, "x"), (40.0, "y")):
        R_start = Rotation.from_euler(axis, np.deg2rad(tilt_deg)).as_matrix() @ R_down
        assert abs(tool_tilt_deg(R_start) - tilt_deg) < 1e-6
        closing = R_start[:, 1]
        R, d = yaw_align(R_start, closing, np.array([1.0, 0.0]))
        assert tool_tilt_deg(R) < 1e-6  # approach axis straight down
        c = R[:, 1]
        assert abs(c[2]) < 1e-9 and abs(abs(c[0]) - 1.0) < 1e-6  # closing axis horizontal and along the target
        assert tool_tilt_deg(level_tool(R_start)[0]) < 1e-6
