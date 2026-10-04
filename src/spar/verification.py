"""Method-side verification from sensor observations only (the benchmark evaluator decides official success).

The check compares 3D evidence before and after the skill, in the robot base frame:
- the container / support gained points above its floor  -> success claimed;
- the object is still at the pick site                   -> failure claimed (retry);
- neither                                                -> unverified (None), no retry.
It never re-uses a 2D prompt after the scene changed: a stale pixel shows whatever stands there now.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from spar.geometry import apply_T, backproject
from spar.types import ExecutionResult, ExecutionStatus, Observation, VerificationResult


def _side_points(obs: Observation) -> np.ndarray:
    cam = obs.cameras["side"]
    return apply_T(cam.T_base_camera, backproject(cam.depth_m, cam.depth_intrinsics, cam.validity_mask)[0])


def _count_in_box(pts: np.ndarray, lo, hi) -> int:
    return int(np.sum(np.all((pts >= np.asarray(lo)) & (pts <= np.asarray(hi)), axis=1)))


def verify_pick_place(obs_before: Observation, obs_after: Observation, pick_xyz, pick_height_m: Optional[float],
                      table_z: float, place_region: Dict, result: ExecutionResult,
                      params: Optional[Dict] = None) -> VerificationResult:
    """pick_xyz: grasp location with z = object top; place_region: the support-region grounding's region."""
    p = params or {}
    checks: Dict = {"execution_status": result.status.value, "error": result.terminal_error_code.value}
    if result.status != ExecutionStatus.SUCCEEDED:
        return VerificationResult(False, checks, "execution did not succeed")
    before, after = _side_points(obs_before), _side_points(obs_after)

    # 1) is the object still standing at the pick site?
    r = p.get("pick_site_radius_m", 0.03)
    h = pick_height_m or 0.05
    lo = [pick_xyz[0] - r, pick_xyz[1] - r, table_z + 0.01]
    hi = [pick_xyz[0] + r, pick_xyz[1] + r, table_z + h + 0.01]
    n0, n1 = _count_in_box(before, lo, hi), _count_in_box(after, lo, hi)
    checks.update({"pick_site_points_before": n0, "pick_site_points_after": n1})
    still_there = n0 >= p.get("min_site_points", 15) and n1 > p.get("still_there_frac", 0.5) * n0

    # 2) did the container / support gain content?
    (x0, y0), (x1, y1) = place_region["aabb_xy_m"]
    m = p.get("container_margin_m", 0.015)
    floor = place_region.get("inner_floor_z_est_m", place_region.get("rim_z_m", table_z))
    top = place_region.get("rim_z_m", floor) + h + 0.02
    clo, chi = [x0 + m, y0 + m, floor + 0.012], [x1 - m, y1 - m, top]
    c0, c1 = _count_in_box(before, clo, chi), _count_in_box(after, clo, chi)
    gained = c1 - c0
    checks.update({"container_points_before": c0, "container_points_after": c1, "container_gain": gained})
    placed = gained >= p.get("min_container_gain", 25)

    if placed and not still_there:
        return VerificationResult(True, checks, "container gained content and the pick site is empty")
    if still_there:
        return VerificationResult(False, checks, "object still at the pick site")
    return VerificationResult(None, checks, "pick site empty but no visible gain in the container; unverified")
