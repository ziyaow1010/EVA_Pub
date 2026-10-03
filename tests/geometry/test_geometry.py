import numpy as np
from scipy.spatial.transform import Rotation

from robot_agent.geometry import (apply_T, backproject, invert_T, look_at_T_base_camera, make_T, project,
                                  quat_xyzw_to_R, R_to_quat_xyzw, resample_mask, scale_intrinsics)
from robot_agent.grounding import yaw_align
from robot_agent.schemas import CameraIntrinsics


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
