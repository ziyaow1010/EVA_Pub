"""Hand-eye calibration: where each camera is, measured with the robot itself.

The cell has no ground-truth camera pose, so it is derived from one printed board lying still on the table:

1. Wrist camera (eye-in-hand). The arm shows the board to the wrist camera from several poses. For every view i
   the chain  base -> flange_i -> camera -> board  must end at the same board pose:

       T_base_flange_i . X . T_cam_board_i = T_base_board        (X = T_flange_camera, unknown)

   A closed-form AX = XB solution (Park and Martin) initialises X; then X and T_base_board are refined together
   by minimising the reprojection error of every detected corner in every view.
2. Fixed camera (eye-to-hand). The board's pose in the base frame is now known, so one detection of the same
   board by the fixed camera gives  T_base_camera = T_base_board . inv(T_cam_board).
3. Depth bias. Grasp geometry is measured with the depth sensor, whose range can be off by a few millimetres.
   The depth read at the board's corners is compared with their distance from the colour-image pose; the median
   difference is stored, and the backend subtracts it from that camera's depth images.

Transforms are 4x4, T_target_source, metres. Only numpy, scipy and cv2.solvePnP are used.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from spar.geometry import apply_T, invert_T, make_T
from spar.types import CameraIntrinsics


def _vec_to_T(v) -> np.ndarray:
    return make_T(Rotation.from_rotvec(v[:3]).as_matrix(), v[3:6])


def _T_to_vec(T: np.ndarray) -> np.ndarray:
    return np.r_[Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3]]


def project_points(T_cam_obj: np.ndarray, pts_obj: np.ndarray, K: CameraIntrinsics) -> np.ndarray:
    p = apply_T(T_cam_obj, pts_obj)
    return np.stack([p[:, 0] / p[:, 2] * K.fx + K.cx, p[:, 1] / p[:, 2] * K.fy + K.cy], axis=1)


def board_pose(obj_pts: np.ndarray, img_pts: np.ndarray, K: CameraIntrinsics) -> Tuple[np.ndarray, float]:
    """T_cam_board from point correspondences on a planar board, and its reprojection RMS in pixels."""
    import cv2
    if len(obj_pts) < 4:
        raise ValueError("at least one marker (4 corners) is needed")
    ok, rvec, tvec = cv2.solvePnP(obj_pts.astype(np.float64), img_pts.astype(np.float64), K.K(), None,
                                  flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise ValueError("solvePnP failed")
    T = _vec_to_T(np.r_[np.ravel(rvec), np.ravel(tvec)])
    res = least_squares(lambda v: (project_points(_vec_to_T(v), obj_pts, K) - img_pts).ravel(), _T_to_vec(T))
    T = _vec_to_T(res.x)
    return T, float(np.sqrt(np.mean((project_points(T, obj_pts, K) - img_pts) ** 2) * 2))


def solve_ax_xb(A: Sequence[np.ndarray], B: Sequence[np.ndarray]) -> np.ndarray:
    """X with A_k X = X B_k for all k (Park and Martin, 1994): rotation from the rotation axes, then translation
    by linear least squares."""
    alpha = np.array([Rotation.from_matrix(a[:3, :3]).as_rotvec() for a in A])
    beta = np.array([Rotation.from_matrix(b[:3, :3]).as_rotvec() for b in B])
    R = Rotation.align_vectors(alpha, beta)[0].as_matrix()  # alpha_k = R beta_k
    M = np.concatenate([a[:3, :3] - np.eye(3) for a in A])
    v = np.concatenate([R @ b[:3, 3] - a[:3, 3] for a, b in zip(A, B)])
    t = np.linalg.lstsq(M, v, rcond=None)[0]
    return make_T(R, t)


def rotation_spread(T_base_flange: Sequence[np.ndarray]) -> Dict[str, float]:
    """How well the views constrain the solution: rotation between views must be about at least two different
    axes. Returns the largest rotation and the second singular value of the rotation vectors, in degrees."""
    rv = np.array([Rotation.from_matrix(T_base_flange[0][:3, :3].T @ T[:3, :3]).as_rotvec()
                   for T in T_base_flange[1:]])
    if len(rv) == 0:
        return {"max_rotation_deg": 0.0, "second_axis_deg": 0.0}
    s = np.linalg.svd(rv, compute_uv=False)
    return {"max_rotation_deg": float(np.degrees(np.linalg.norm(rv, axis=1).max())),
            "second_axis_deg": float(np.degrees(s[1] / np.sqrt(len(rv)))) if len(s) > 1 else 0.0}


def calibrate_eye_in_hand(T_base_flange: Sequence[np.ndarray], views: Sequence[Tuple[np.ndarray, np.ndarray]],
                          K: CameraIntrinsics, X0: Optional[np.ndarray] = None
                          ) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Solve X = T_flange_camera and W = T_base_board from views of a static board.

    Args:
        T_base_flange: flange pose at each view.
        views: per view (Nx3 board points, Nx2 pixels) of the detected corners.
        K: intrinsics of the images the pixels refer to.
        X0: used as the starting point when the closed-form solution is not possible (fewer than 3 views).
    Returns (X, W, stats); stats has the reprojection RMS and how far the board appears to move between views.
    """
    n = len(views)
    if n != len(T_base_flange) or n < 3:
        raise ValueError("need the flange pose and a detection for at least 3 views")
    C = [board_pose(o, p, K)[0] for o, p in views]
    spread = rotation_spread(T_base_flange)
    if spread["second_axis_deg"] < 3.0:
        if X0 is None:
            raise ValueError(f"views rotate about one axis only ({spread}); tilt the camera in two directions")
        X = X0
    else:
        A, B = [], []
        for i in range(n):
            for j in range(i + 1, n):
                A.append(invert_T(T_base_flange[j]) @ T_base_flange[i])
                B.append(C[j] @ invert_T(C[i]))
        X = solve_ax_xb(A, B)
    W = [F @ X @ c for F, c in zip(T_base_flange, C)]
    W0 = make_T(Rotation.from_matrix([w[:3, :3] for w in W]).mean().as_matrix(), np.mean([w[:3, 3] for w in W], 0))

    def residuals(v):
        X_, W_ = _vec_to_T(v[:6]), _vec_to_T(v[6:])
        return np.concatenate([(project_points(invert_T(F @ X_) @ W_, o, K) - p).ravel()
                               for F, (o, p) in zip(T_base_flange, views)])

    sol = least_squares(residuals, np.r_[_T_to_vec(X), _T_to_vec(W0)], loss="huber", f_scale=1.0)
    X, W = _vec_to_T(sol.x[:6]), _vec_to_T(sol.x[6:])
    r = residuals(sol.x).reshape(-1, 2)
    per_view, k = [], 0
    for o, _ in views:
        per_view.append(float(np.sqrt(np.mean(np.sum(r[k:k + len(o)] ** 2, axis=1)))))
        k += len(o)
    origins = np.array([(F @ X @ c)[:3, 3] for F, c in zip(T_base_flange, C)])
    stats = {"views": n, "corners": int(len(r)), "rms_px": float(np.sqrt(np.mean(np.sum(r ** 2, axis=1)))),
             "per_view_rms_px": per_view, "board_origin_scatter_mm": float(1000 * np.linalg.norm(origins.std(0))),
             **spread}
    return X, W, stats


def fixed_camera_pose(T_base_board: np.ndarray, obj_pts: np.ndarray, img_pts: np.ndarray, K: CameraIntrinsics
                      ) -> Tuple[np.ndarray, Dict]:
    """T_base_camera of a fixed camera that sees the board whose base pose is known."""
    T_cam_board, rms = board_pose(obj_pts, img_pts, K)
    return T_base_board @ invert_T(T_cam_board), {"corners": int(len(obj_pts)), "rms_px": rms,
                                                   "board_distance_m": float(np.linalg.norm(T_cam_board[:3, 3]))}


def depth_bias(T_cam_board: np.ndarray, obj_pts: np.ndarray, img_pts: np.ndarray, depth_m: np.ndarray,
               valid: np.ndarray, window: int = 2) -> Optional[Dict[str, float]]:
    """Median of (depth read at the board's corners - their optical z from the colour-image pose), in metres.
    `depth_m` must be registered to the image the pixels refer to. None when too few corners have depth."""
    z_model = apply_T(T_cam_board, obj_pts)[:, 2]
    diffs = []
    h, w = depth_m.shape
    for (u, v), zm in zip(img_pts, z_model):
        u, v = int(round(u)), int(round(v))
        if not (window <= u < w - window and window <= v < h - window):
            continue
        d = depth_m[v - window:v + window + 1, u - window:u + window + 1]
        ok = valid[v - window:v + window + 1, u - window:u + window + 1]
        if ok.sum() * 2 > ok.size:
            diffs.append(float(np.median(d[ok])) - zm)
    if len(diffs) < 8:
        return None
    return {"bias_m": float(np.median(diffs)), "spread_m": float(np.std(diffs)), "corners": len(diffs),
            "distance_m": float(np.median(z_model))}


def fit_plane(pts: np.ndarray, tol_m: float = 0.004, iters: int = 200, seed: int = 0
              ) -> Tuple[np.ndarray, float, np.ndarray]:
    """Dominant plane of a point cloud by RANSAC + least squares. Returns (unit normal with nz >= 0, d, inlier
    mask) with n . p = d on the plane."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        inl = np.abs((pts - a) @ n) < tol_m
        if best is None or inl.sum() > best.sum():
            best = inl
    p = pts[best]
    c = p.mean(0)
    n = np.linalg.svd(p - c)[2][2]
    n = n if n[2] >= 0 else -n
    return n, float(n @ c), np.abs((pts - c) @ n) < tol_m
