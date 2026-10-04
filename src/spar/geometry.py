"""Geometry utilities: rigid transforms (T_target_source), quaternions (xyzw), camera projection."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.types import CameraIntrinsics, Pose


# ---------------------------------------------------------------- transforms
def make_T(R: np.ndarray, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply_T(T_target_source: np.ndarray, pts_source: np.ndarray) -> np.ndarray:
    """Map Nx3 points from source to target frame."""
    pts = np.asarray(pts_source, dtype=float).reshape(-1, 3)
    return pts @ T_target_source[:3, :3].T + T_target_source[:3, 3]


def quat_xyzw_to_R(q) -> np.ndarray:
    return Rotation.from_quat(np.asarray(q, dtype=float)).as_matrix()  # scipy uses xyzw


def R_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(R).as_quat()
    return q if q[3] >= 0 else -q  # canonical sign


def pose_to_T(p: Pose) -> np.ndarray:
    return make_T(quat_xyzw_to_R(p.quaternion_xyzw), p.position_m)


def T_to_pose(T: np.ndarray, frame: str = "base") -> Pose:
    return Pose(position_m=T[:3, 3].tolist(), quaternion_xyzw=R_to_quat_xyzw(T[:3, :3]).tolist(), frame=frame)


def top_down_quat_xyzw(yaw_rad: float = 0.0) -> np.ndarray:
    """TCP orientation pointing straight down (tool z = -base z), rotated by yaw about base z.

    Tool frame convention: z = approach direction, y = finger closing axis.
    """
    R_down = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    R_yaw = Rotation.from_euler("z", yaw_rad).as_matrix()
    return R_to_quat_xyzw(R_yaw @ R_down)


def level_tool(R_tcp: np.ndarray):
    """Smallest rotation that makes the tool approach axis (tool z) point straight down (-z of the base).
    Returns (R_fix @ R_tcp, R_fix). The robot's start pose is not assumed to be vertical."""
    z = R_tcp[:, 2]
    target = np.array([0.0, 0.0, -1.0])
    v = np.cross(z, target)
    s, c = float(np.linalg.norm(v)), float(np.dot(z, target))
    if s < 1e-9:
        R_fix = np.eye(3) if c > 0 else Rotation.from_rotvec(np.pi * R_tcp[:, 0]).as_matrix()
    else:
        R_fix = Rotation.from_rotvec(v / s * np.arctan2(s, c)).as_matrix()
    return R_fix @ R_tcp, R_fix


def grasp_frame(approach, closing_axis, R_nominal: np.ndarray) -> np.ndarray:
    """Tool orientation for a grasp, built from task geometry only (never from the robot's current pose).

    Tool convention: z = approach direction, y = finger closing axis. The closing axis is symmetric, so there
    are two valid frames (wrist turned by 180 deg); the one closer to the robot's nominal tool orientation
    (a constant from the robot config) is returned."""
    z = np.asarray(approach, float)
    z = z / np.linalg.norm(z)
    y = np.asarray(closing_axis, float)
    if y.shape[0] == 2:
        y = np.array([y[0], y[1], 0.0])
    y = y - z * float(y @ z)  # make the closing axis perpendicular to the approach
    n = np.linalg.norm(y)
    if n < 1e-9:
        raise ValueError("closing axis is parallel to the approach direction")
    y = y / n
    cands = []
    for yy in (y, -y):
        R = np.stack([np.cross(yy, z), yy, z], axis=1)
        ang = Rotation.from_matrix(R_nominal.T @ R).magnitude()
        # tie (closing axis perpendicular to the nominal one): prefer the closing axis along the nominal tool x
        cands.append((round(float(ang), 6), -float(yy @ R_nominal[:, 0]), R))
    return min(cands, key=lambda c: c[:2])[2]


def tilted_approach(radial_xy, tilt_rad: float) -> np.ndarray:
    """Approach direction tilted by `tilt_rad` from vertical in the vertical plane through the robot base and
    the target: the tool points down and away from the base, so the wrist sits closer to the robot."""
    r = np.asarray(radial_xy, float)
    n = np.linalg.norm(r)
    r = r / n if n > 1e-9 else np.array([1.0, 0.0])
    return np.array([np.sin(tilt_rad) * r[0], np.sin(tilt_rad) * r[1], -np.cos(tilt_rad)])


def tool_tilt_deg(R_tcp: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(-R_tcp[2, 2], -1.0, 1.0))))


def rotation_angle_between(qa, qb) -> float:
    Ra, Rb = Rotation.from_quat(qa), Rotation.from_quat(qb)
    return float((Ra.inv() * Rb).magnitude())


# ---------------------------------------------------------------- camera
def scale_intrinsics(K: CameraIntrinsics, width: int, height: int) -> CameraIntrinsics:
    """Intrinsics of the same optical frame resampled to (width, height) (pixel-centre convention)."""
    sx, sy = width / K.width, height / K.height
    return CameraIntrinsics(fx=K.fx * sx, fy=K.fy * sy,
                            cx=(K.cx + 0.5) * sx - 0.5, cy=(K.cy + 0.5) * sy - 0.5,
                            width=width, height=height, distortion_model=K.distortion_model,
                            distortion_coeffs=list(K.distortion_coeffs))


def map_pixels(uv: np.ndarray, src: CameraIntrinsics, dst: CameraIntrinsics) -> np.ndarray:
    """Map pixel coordinates between two rectified images of the same optical frame."""
    uv = np.asarray(uv, dtype=float).reshape(-1, 2)
    x = (uv[:, 0] - src.cx) / src.fx
    y = (uv[:, 1] - src.cy) / src.fy
    return np.stack([x * dst.fx + dst.cx, y * dst.fy + dst.cy], axis=1)


def resample_mask(mask: np.ndarray, src: CameraIntrinsics, dst: CameraIntrinsics) -> np.ndarray:
    """Nearest-neighbour resample of an RGB-frame mask onto the depth pixel grid."""
    if src.distortion_model != "none" or dst.distortion_model != "none":
        raise ValueError("resample_mask expects rectified images; undistort first")
    vv, uu = np.mgrid[0:dst.height, 0:dst.width]
    uv_dst = np.stack([uu.ravel(), vv.ravel()], axis=1).astype(float)
    uv_src = map_pixels(uv_dst, dst, src)
    us = np.clip(np.round(uv_src[:, 0]).astype(int), 0, src.width - 1)
    vs = np.clip(np.round(uv_src[:, 1]).astype(int), 0, src.height - 1)
    inside = (uv_src[:, 0] > -0.5) & (uv_src[:, 0] < src.width - 0.5) & \
             (uv_src[:, 1] > -0.5) & (uv_src[:, 1] < src.height - 0.5)
    out = mask[vs, us] & inside
    return out.reshape(dst.height, dst.width)


def backproject(depth_m: np.ndarray, K: CameraIntrinsics, mask: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """Back-project depth pixels (depth = optical z) to Nx3 camera-frame points.

    Returns (points_camera, pixel_uv). `depth_m` must match K's resolution.
    """
    if depth_m.shape != (K.height, K.width):
        raise ValueError(f"depth shape {depth_m.shape} does not match intrinsics {(K.height, K.width)}")
    if K.distortion_model != "none":
        raise ValueError("backproject expects rectified depth; undistort first")
    vv, uu = np.mgrid[0:K.height, 0:K.width]
    sel = np.isfinite(depth_m) & (depth_m > 0)
    if mask is not None:
        sel &= mask
    z = depth_m[sel]
    u, v = uu[sel].astype(float), vv[sel].astype(float)
    pts = np.stack([(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z], axis=1)
    return pts, np.stack([u, v], axis=1)


def project(pts_camera: np.ndarray, K: CameraIntrinsics) -> np.ndarray:
    p = np.asarray(pts_camera, dtype=float).reshape(-1, 3)
    return np.stack([p[:, 0] / p[:, 2] * K.fx + K.cx, p[:, 1] / p[:, 2] * K.fy + K.cy], axis=1)


def look_at_T_base_camera(eye, target, up=(0, 0, 1.0)) -> np.ndarray:
    """Camera optical frame (x right, y down, z forward) looking from eye to target."""
    eye, target, up = map(lambda a: np.asarray(a, float), (eye, target, up))
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.stack([x, y, z], axis=1), eye)
