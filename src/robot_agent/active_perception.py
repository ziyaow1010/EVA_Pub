"""Active perception before grasping (plan G2/G3): when the side view is unreliable for a grasp, move the arm
to look at the target from above with the wrist camera and re-estimate the grasp there.

Inputs are legal only: side RGB-D, the wrist RGB-D taken at the observation pose, and robot kinematics.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage

from robot_agent.geometry import apply_T, invert_T, project, resample_mask
from robot_agent.schemas import GroundingResult, GroundingStatus, Observation


def needs_closer_look(g: GroundingResult, side_mask: Optional[np.ndarray], obs: Observation, cfg: Dict) -> List[str]:
    """Reasons the side-view grasp estimate should not be trusted (empty list = grasp from the side estimate)."""
    if cfg.get("mode", "on_demand") == "always":
        return ["always"]
    if cfg.get("mode") == "off":
        return []
    reasons = []
    q = g.quality_features
    if g.status == GroundingStatus.UNSUPPORTED:
        reasons.append("side_view_unsupported")
    if q.get("height_m", 0.0) > cfg.get("tall_object_m", 0.08):
        reasons.append("tall_object_view_bias")
    if side_mask is not None and occluded_fraction(side_mask, obs) > cfg.get("occluded_boundary_frac", 0.15):
        reasons.append("occluded_in_side_view")
    return reasons


def occluded_fraction(mask_rgb: np.ndarray, obs: Observation, jump_m: float = 0.02) -> float:
    """Share of the mask boundary where the neighbouring pixel is clearly closer to the camera (an occluder)."""
    cam = obs.cameras["side"]
    m = resample_mask(mask_rgb, cam.rgb_intrinsics, cam.depth_intrinsics)
    z = np.where(np.isfinite(cam.depth_m), cam.depth_m, np.inf)
    boundary = m & ~ndimage.binary_erosion(m)
    ring = ndimage.binary_dilation(m, iterations=2) & ~m
    if boundary.sum() == 0:
        return 0.0
    zin = np.where(m, z, np.inf)
    near_in = ndimage.minimum_filter(zin, size=5)
    zring = np.where(ring, z, np.inf)
    nearest_out = ndimage.minimum_filter(zring, size=5)
    occl = boundary & (nearest_out < near_in - jump_m)
    return float(occl.sum() / boundary.sum())


def observation_pose(target_xyz: np.ndarray, T_tcp_now: np.ndarray, height_above_top_m: float) -> np.ndarray:
    """TCP pose above the target, keeping the current (downward) orientation."""
    T = T_tcp_now.copy()
    T[:3, 3] = [target_xyz[0], target_xyz[1], target_xyz[2] + height_above_top_m]
    return T


def wrist_seed_pixel(obs: Observation, target_xyz: np.ndarray) -> Optional[Tuple[float, float]]:
    cam = obs.cameras.get("wrist")
    if cam is None or cam.depth_m is None:
        return None
    pc = apply_T(invert_T(cam.T_base_camera), np.asarray(target_xyz)[None])
    if pc[0, 2] <= 0:
        return None
    u, v = project(pc, cam.rgb_intrinsics)[0]
    if not (0 <= u < cam.rgb_intrinsics.width and 0 <= v < cam.rgb_intrinsics.height):
        return None
    return float(u), float(v)
