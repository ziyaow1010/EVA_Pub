"""Hand-eye calibration on synthetic cells with a known answer, board detection on rendered images, and the
image pooling used for real depth."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from spar.backends.realsense import downsample_rgbd, fuse_depth
from spar.geometry import apply_T, invert_T, make_T
from spar.types import CameraIntrinsics
from spar_real import handeye
from spar_real.board import MarkerBoard, average_detections
from spar_real.calibrate import VIEW_SPECS, deproject, view_camera_pose

cv2 = pytest.importorskip("cv2")

K = CameraIntrinsics(fx=923.3, fy=923.7, cx=649.6, cy=373.2, width=1280, height=720)
BOARD = MarkerBoard()
# the camera bracket's nominal pose and a "true" one a few mm / degrees away from it
X_NOMINAL = make_T(Rotation.from_euler("xyz", [0.0, 0.0, np.pi / 2]).as_matrix(), [0.067, -0.031, 0.022])
X_TRUE = make_T(Rotation.from_euler("xyz", [0.02, -0.015, np.pi / 2 + 0.03]).as_matrix(), [0.071, -0.027, 0.025])
# board flat on the table: x of the sheet along base -y, z into the table
W_TRUE = make_T(Rotation.from_euler("xyz", [np.pi, 0.0, 0.3]).as_matrix(), [0.55, 0.14, -0.012])


def synthetic_views(noise_px=0.15, seed=0, specs=VIEW_SPECS):
    rng = np.random.default_rng(seed)
    centre = apply_T(W_TRUE, BOARD.centre[None])[0]
    T_cam0 = make_T(Rotation.from_euler("xyz", [np.pi, 0, 0]).as_matrix(), centre + [0.01, -0.02, 0.40])
    obj = np.concatenate([BOARD.marker_corners(i) for i in range(6)])
    flange, views = [], []
    for tilt, az, roll, rs in [(0, 0, 0, 1.0), *specs]:
        T_base_cam = view_camera_pose(centre, np.array([0, 0, 1.0]), T_cam0, 0.40 * rs, tilt, az, roll)
        uv = handeye.project_points(invert_T(T_base_cam) @ W_TRUE, obj, K)
        seen = (uv[:, 0] > 0) & (uv[:, 0] < K.width) & (uv[:, 1] > 0) & (uv[:, 1] < K.height)
        seen = np.repeat(seen.reshape(-1, 4).all(1), 4)  # a marker is detected only when all of it is in the image
        if seen.sum() < 8:
            continue
        flange.append(T_base_cam @ invert_T(X_TRUE))
        views.append((obj[seen], uv[seen] + rng.normal(0, noise_px, (int(seen.sum()), 2))))
    return flange, views


def pose_error(T, T_ref):
    return (1000 * np.linalg.norm(T[:3, 3] - T_ref[:3, 3]),
            np.degrees(Rotation.from_matrix(T[:3, :3].T @ T_ref[:3, :3]).magnitude()))


def test_ax_xb_recovers_a_known_transform():
    rng = np.random.default_rng(1)
    X = make_T(Rotation.random(random_state=2).as_matrix(), [0.05, -0.02, 0.1])
    A = [make_T(Rotation.from_rotvec(rng.normal(0, 0.4, 3)).as_matrix(), rng.normal(0, 0.2, 3)) for _ in range(8)]
    B = [invert_T(X) @ a @ X for a in A]
    assert np.allclose(handeye.solve_ax_xb(A, B), X, atol=1e-9)


def test_eye_in_hand_recovers_camera_and_board_from_noisy_views():
    flange, views = synthetic_views()
    assert len(views) >= 12
    X, W, st = handeye.calibrate_eye_in_hand(flange, views, K, X0=X_NOMINAL)
    dx, rx = pose_error(X, X_TRUE)
    dw, rw = pose_error(W, W_TRUE)
    assert dx < 1.0 and rx < 0.1, (dx, rx)  # mm, deg
    assert dw < 1.0 and rw < 0.1, (dw, rw)
    assert st["rms_px"] < 0.3 and st["board_origin_scatter_mm"] < 2.0 and st["second_axis_deg"] > 8


def test_the_first_small_views_already_improve_on_the_nominal_pose():
    flange, views = synthetic_views(specs=VIEW_SPECS[:6])
    X, W, st = handeye.calibrate_eye_in_hand(flange, views, K, X0=X_NOMINAL)
    assert pose_error(X, X_TRUE)[0] < 3.0 < pose_error(X_NOMINAL, X_TRUE)[0]


def test_views_about_one_axis_are_rejected_without_a_prior():
    flange, views = synthetic_views(specs=[(0, 0, r, 1.0) for r in (-20, -10, 10, 20)])
    with pytest.raises(ValueError, match="one axis"):
        handeye.calibrate_eye_in_hand(flange, views, K)


def test_fixed_camera_from_the_calibrated_board():
    Ks = CameraIntrinsics(fx=908.7, fy=908.9, cx=636.8, cy=382.1, width=1280, height=720)
    T_true = make_T(Rotation.from_euler("xyz", [np.radians(-125), 0, np.radians(90)]).as_matrix(), [1.25, 0.05, 0.45])
    obj = np.concatenate([BOARD.marker_corners(i) for i in range(6)])
    uv = handeye.project_points(invert_T(T_true) @ W_TRUE, obj, Ks)
    assert (uv[:, 0] > 0).all() and (uv[:, 0] < 1280).all() and (uv[:, 1] > 0).all() and (uv[:, 1] < 720).all()
    T, st = handeye.fixed_camera_pose(W_TRUE, obj, uv + np.random.default_rng(3).normal(0, 0.1, uv.shape), Ks)
    d, r = pose_error(T, T_true)
    assert d < 4.0 and r < 0.3, (d, r)
    # what matters for grasping: where the camera puts a point on the table near the board
    p = np.array([[0.45, 0.0, 0.0]])
    assert np.linalg.norm(apply_T(T, apply_T(invert_T(T_true), p)) - p) < 0.0015


def test_depth_bias_is_measured_and_removed():
    T_cam_board = make_T(Rotation.from_euler("xyz", [0.3, 0.1, 0.2]).as_matrix(), [-0.12, -0.08, 0.5])
    obj = np.concatenate([BOARD.marker_corners(i) for i in range(6)])
    uv = handeye.project_points(T_cam_board, obj, K)
    # depth image of the board plane, reading 4 mm too far
    n, p0 = T_cam_board[:3, 2], T_cam_board[:3, 3]
    vv, uu = np.mgrid[0:K.height, 0:K.width]
    rays = np.stack([(uu - K.cx) / K.fx, (vv - K.cy) / K.fy, np.ones_like(uu, float)], -1)
    depth = (n @ p0) / (rays @ n) + 0.004
    b = handeye.depth_bias(T_cam_board, obj, uv, depth.astype(np.float32), np.ones(depth.shape, bool))
    assert b["bias_m"] == pytest.approx(0.004, abs=2e-4) and b["corners"] == 24
    # subtracting it from the depth image puts every corner back, also the ones far from the image centre
    ok = np.ones(depth.shape, bool)
    q_true = apply_T(T_cam_board, obj)
    assert np.abs(deproject(uv, (depth - b["bias_m"]).astype(np.float32), ok, K) - q_true).max() < 3e-4
    assert np.linalg.norm(deproject(uv, depth.astype(np.float32), ok, K) - q_true, axis=1).min() > 0.0035


def test_plane_fit_ignores_objects_on_the_table():
    rng = np.random.default_rng(0)
    table = np.c_[rng.uniform(0.2, 0.8, 4000), rng.uniform(-0.3, 0.3, 4000), np.zeros(4000)]
    table[:, 2] = -0.011 + 0.01 * table[:, 0] + rng.normal(0, 0.001, 4000)  # tilted by 0.57 deg
    objects = np.c_[rng.uniform(0.4, 0.5, 600), rng.uniform(0, 0.1, 600), rng.uniform(0.01, 0.08, 600)]
    n, d, inl = handeye.fit_plane(np.r_[table, objects])
    assert np.degrees(np.arccos(n[2])) == pytest.approx(0.573, abs=0.05)
    assert inl[:4000].mean() > 0.95 and inl[4000:].mean() < 0.05


def render(board, T_cam_board, K_):
    """Image of the printed sheet seen by a camera (white table, the sheet warped by its homography)."""
    dpi = 150
    sheet = np.asarray(board.render(dpi))
    px = lambda mm: mm / 25.4 * dpi  # noqa: E731
    w, h = (1000 * v for v in board.size_m)
    ox, oy = (297.0 - w) / 2, (210.0 - h) / 2 - 4
    corners_mm = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    src = np.array([[px(ox + x), px(oy + y)] for x, y in corners_mm], np.float32)
    dst = handeye.project_points(T_cam_board, np.c_[corners_mm / 1000.0, np.zeros(4)], K_).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    img = cv2.warpPerspective(sheet, H, (K_.width, K_.height), flags=cv2.INTER_AREA, borderValue=235)
    return cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0.6), cv2.COLOR_GRAY2RGB)


def test_board_is_found_and_located_from_above_and_from_the_side():
    # wrist camera: 40 cm above, slightly tilted
    T_w = make_T(Rotation.from_euler("xyz", [0.25, -0.15, 0.3]).as_matrix(), [-0.14, -0.06, 0.42])
    # fixed camera: a metre away, looking 35 deg below the horizontal
    T_s = make_T(Rotation.from_euler("xyz", [np.radians(55), 0.0, 0.1]).as_matrix(), [-0.10, 0.05, 0.95])
    for T_true, tol_mm in ((T_w, 1.5), (T_s, 6.0)):
        det = BOARD.detect(render(BOARD, T_true, K))
        assert len(det) == 6, len(det)
        T, rms = handeye.board_pose(*BOARD.correspondences(det), K)
        d, r = pose_error(T, T_true)
        assert d < tol_mm and r < 0.5 and rms < 1.0, (d, r, rms)


def test_board_printed_at_another_scale():
    b = BOARD.scaled(0.076)  # "fit to page" shrank the print by 5 %
    assert b.size_m[0] == pytest.approx(0.272 * 0.95)
    T_true = make_T(Rotation.from_euler("xyz", [0.2, 0.1, 0.0]).as_matrix(), [-0.13, -0.08, 0.40])
    obj, uv = b.correspondences({i: handeye.project_points(T_true, b.marker_corners(i), K) for i in range(6)})
    assert pose_error(handeye.board_pose(obj, uv, K)[0], T_true)[0] < 0.01
    wrong = handeye.board_pose(BOARD.correspondences({i: uv[4 * i:4 * i + 4] for i in range(6)})[0], uv, K)[0]
    assert pose_error(wrong, T_true)[0] > 15  # assuming 80 mm would misplace the board by centimetres


def test_average_detections_keeps_markers_seen_in_most_images():
    a = {0: np.zeros((4, 2)), 1: np.ones((4, 2))}
    b = {0: np.full((4, 2), 2.0)}
    out = average_detections([a, b, b])
    assert set(out) == {0} and np.allclose(out[0], 4 / 3)


def test_view_poses_look_at_the_board_centre():
    c = np.array([0.5, 0.1, 0.0])
    T0 = make_T(Rotation.from_euler("xyz", [np.pi, 0, 0.4]).as_matrix(), c + [0.02, 0.0, 0.4])
    for tilt, az, roll, rs in VIEW_SPECS:
        T = view_camera_pose(c, np.array([0, 0, 1.0]), T0, 0.4 * rs, tilt, az, roll)
        assert np.linalg.norm(T[:3, 3] - c) == pytest.approx(0.4 * rs)
        assert np.allclose(T[:3, 2], (c - T[:3, 3]) / (0.4 * rs), atol=1e-9)  # optical axis through the centre
        assert T[2, 3] > 0.3 and np.isclose(np.linalg.det(T[:3, :3]), 1.0)


def test_depth_fusion_and_pooling():
    stack = np.full((5, 4, 6), 0.8, np.float32)
    stack[0] += 0.05  # one noisy frame
    stack[:3, 0, 0] = 0.0  # a pixel measured in 2 of 5 frames only
    stack[:, 1, 1] = 3.0  # background beyond max depth
    d, valid = fuse_depth(stack, 0.2, 2.0)
    assert d[2, 2] == pytest.approx(0.8) and not valid[0, 0] and not valid[1, 1] and np.isnan(d[0, 0])
    rgb = np.zeros((4, 6, 3), np.uint8)
    rgb[:2, :2] = [10, 20, 30]
    depth = np.full((4, 6), 1.0, np.float32)
    depth[:2, 2:4] = [[1.0, 0.5], [0.5, 0.5]]  # a depth edge inside a block: the block takes one side
    v = np.ones((4, 6), bool)
    v[2:, :2] = [[True, False], [False, False]]  # mostly invalid block
    rgb_s, d_s, v_s = downsample_rgbd(rgb, depth, v, 2)
    assert rgb_s.shape == (2, 3, 3) and tuple(rgb_s[0, 0]) == (10, 20, 30)
    assert d_s[0, 1] == pytest.approx(0.5) and d_s[0, 2] == pytest.approx(1.0)
    assert not v_s[1, 0] and np.isnan(d_s[1, 0]) and v_s[0, 0]
