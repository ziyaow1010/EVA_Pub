"""Metric 3D grounding from a 2D mask + registered depth.

The mask source is pluggable (oracle segmentation for ablations, VLM pointing, open-vocabulary
segmenters). Geometry is computed only from legal inputs: RGB-D, intrinsics, extrinsics and the
robot's own gripper kinematics.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from robot_agent.geometry import apply_T, backproject, resample_mask, R_to_quat_xyzw
from robot_agent.schemas import (CameraFrame, CameraStatus, GeometryType, GroundingRequest, GroundingResult,
                                 GroundingStatus, Observation, Pose)

# A segmenter maps (query, camera_id, observation) -> (mask in RGB pixels or None, info dict)
Segmenter = Callable[[GroundingRequest, str, Observation], Tuple[Optional[np.ndarray], Dict]]


class GeometricGrounder:
    def __init__(self, segmenter: Segmenter, segmenter_source: str, params: Dict, now: Callable[[], float],
                 closing_axis_fn: Callable[[], np.ndarray], tcp_R_fn: Callable[[], np.ndarray]):
        self.segment = segmenter
        self.source = segmenter_source
        self.p = params
        self.now = now
        self.closing_axis_fn = closing_axis_fn
        self.tcp_R_fn = tcp_R_fn

    # ------------------------------------------------------------------ public
    def ground(self, req: GroundingRequest, obs: Observation) -> GroundingResult:
        res = GroundingResult(status=GroundingStatus.OK, request=req, observation_id=obs.observation_id)
        cam_id = next((c for c in req.view_preference if c in obs.cameras
                       and obs.cameras[c].status == CameraStatus.AVAILABLE), None)
        if cam_id is None:
            return self._fail(res, GroundingStatus.OCCLUDED, "no preferred camera available")
        cam = obs.cameras[cam_id]
        res.camera_id, res.timestamp, res.calibration_id = cam_id, cam.timestamp, cam.calibration_id
        age = self.now() - cam.timestamp
        res.quality_features["observation_age_s"] = age
        if age > req.max_observation_age_s:
            return self._fail(res, GroundingStatus.STALE, f"observation age {age:.2f}s > {req.max_observation_age_s}s")

        mask_rgb, info = self.segment(req, cam_id, obs)
        res.evidence_refs["segmenter"] = self.source
        res.quality_features.update({k: v for k, v in info.items() if isinstance(v, (int, float, bool))})
        res.message = str(info.get("error", ""))
        if mask_rgb is None or mask_rgb.sum() == 0:
            return self._fail(res, GroundingStatus.NOT_FOUND, res.message or "empty mask")
        if info.get("ambiguous"):
            return self._fail(res, GroundingStatus.AMBIGUOUS, f"multiple matches: {info.get('matched_instances')}")

        pts, table_z, q = self._object_points(mask_rgb, cam)
        res.quality_features.update(q)
        if pts is None:
            return self._fail(res, GroundingStatus.INSUFFICIENT_DEPTH, "too few valid depth points")
        res.region = {"points_base_summary": {"n": int(len(pts)), "min": pts.min(0).tolist(),
                                               "max": pts.max(0).tolist()},
                      "table_z_m": table_z}
        if req.geometry_type == GeometryType.GRASP_POSE:
            return self._grasp_pose(res, pts, table_z)
        if req.geometry_type == GeometryType.SUPPORT_REGION:
            return self._support_region(res, pts, table_z)
        return self._fail(res, GroundingStatus.UNSUPPORTED, f"geometry_type {req.geometry_type} not implemented in v1")

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _fail(res: GroundingResult, status: GroundingStatus, msg: str) -> GroundingResult:
        res.status, res.message = status, msg
        return res

    def _object_points(self, mask_rgb: np.ndarray, cam: CameraFrame):
        p = self.p
        mask_d = resample_mask(mask_rgb, cam.rgb_intrinsics, cam.depth_intrinsics)
        # drop boundary pixels: depth there mixes object and background
        core = ndimage.binary_erosion(mask_d, iterations=p.get("mask_erosion_px", 1))
        if core.sum() < p.get("min_points", 20):
            core = mask_d
        valid = cam.validity_mask if cam.validity_mask is not None else np.isfinite(cam.depth_m)
        sel = core & valid
        q = {"mask_px": float(mask_d.sum()), "core_px": float(core.sum()),
             "valid_depth_ratio": float(sel.sum() / max(core.sum(), 1))}
        if sel.sum() < p.get("min_points", 20):
            return None, None, q
        pts_c, _ = backproject(cam.depth_m, cam.depth_intrinsics, sel)
        pts = apply_T(cam.T_base_camera, pts_c)
        # outlier rejection on height and distance from the median
        med = np.median(pts, axis=0)
        d = np.linalg.norm(pts - med, axis=1)
        keep = d < np.percentile(d, 98) + 1e-6
        q["outlier_ratio"] = float(1 - keep.mean())
        pts = pts[keep]
        # local support height from a ring of pixels around the object (sensor-based, no privileged table z)
        ring = ndimage.binary_dilation(mask_d, iterations=p.get("ring_px", 6)) & \
            ~ndimage.binary_dilation(mask_d, iterations=2) & valid
        table_z = None
        if ring.sum() > 10:
            rp = apply_T(cam.T_base_camera, backproject(cam.depth_m, cam.depth_intrinsics, ring)[0])
            table_z = float(np.percentile(rp[:, 2], 30))
            q["ring_z_std_m"] = float(np.std(rp[:, 2]))
        return pts, table_z, q

    def _grasp_pose(self, res: GroundingResult, pts: np.ndarray, table_z: Optional[float]) -> GroundingResult:
        p = self.p
        top_z = float(np.percentile(pts[:, 2], 95))
        if table_z is None or top_z - table_z < 0.005:
            table_z = float(np.percentile(pts[:, 2], 2))
        height = top_z - table_z
        # Use only a thin band at the top surface: side faces visible to an oblique camera bias the
        # centre toward the camera (P0 measurement: +8.9 mm along the viewing direction).
        band = max(p.get("top_band_min_m", 0.008), p.get("top_band_frac", 0.25) * height)
        upper = pts[pts[:, 2] > top_z - band]
        res.quality_features["top_band_points"] = float(len(upper))
        if len(upper) < 10:
            upper = pts
        xy = upper[:, :2]
        lo, hi = np.percentile(xy, 5, axis=0), np.percentile(xy, 95, axis=0)
        center_xy = (lo + hi) / 2
        # principal axes of the visible footprint: close the fingers across the minor axis
        cov = np.cov((xy - xy.mean(0)).T)
        evals, evecs = np.linalg.eigh(cov)
        minor = evecs[:, 0]
        proj = (xy - center_xy) @ minor
        minor_extent = float(np.percentile(proj, 97) - np.percentile(proj, 3))
        major_extent = float(np.ptp((xy - center_xy) @ evecs[:, 1]))
        res.quality_features.update({"top_z_m": top_z, "table_z_m": table_z, "height_m": height,
                                     "minor_extent_m": minor_extent, "major_extent_m": major_extent,
                                     "elongation": float(np.sqrt(evals[1] / max(evals[0], 1e-12)))})
        max_w = res.request.skill_requirements.gripper_max_width_m
        if minor_extent > max_w - p.get("width_margin_m", 0.005):
            return self._fail(res, GroundingStatus.UNSUPPORTED,
                              f"visible minor extent {minor_extent:.3f}m exceeds gripper width {max_w:.3f}m")
        grasp_depth = min(p.get("grasp_depth_m", 0.03), 0.6 * height)
        tcp_z = max(top_z - grasp_depth, table_z + p.get("finger_table_clearance_m", 0.01))
        # orientation: tool z down; closing axis (from robot kinematics) aligned with the object's minor axis
        R, dyaw = yaw_align(self.tcp_R_fn(), self.closing_axis_fn(), minor)
        res.quality_features["grasp_yaw_change_rad"] = dyaw
        res.pose = Pose(position_m=[float(center_xy[0]), float(center_xy[1]), float(tcp_z)],
                        quaternion_xyzw=R_to_quat_xyzw(R).tolist())
        res.region["object_bottom_below_tcp_m"] = float(tcp_z - table_z)
        res.quality_score_uncalibrated = float(np.clip(res.quality_features.get("valid_depth_ratio", 0), 0, 1))
        return res

    def _support_region(self, res: GroundingResult, pts: np.ndarray, table_z: Optional[float]) -> GroundingResult:
        rim_z = float(np.percentile(pts[:, 2], 95))
        xy = pts[:, :2]
        lo, hi = np.percentile(xy, 5, axis=0), np.percentile(xy, 95, axis=0)
        center = (lo + hi) / 2
        inner_floor_z = float(np.percentile(pts[:, 2], 10))
        res.region.update({"type": "container_opening", "center_xy_m": center.tolist(), "rim_z_m": rim_z,
                           "inner_floor_z_est_m": inner_floor_z, "aabb_xy_m": [lo.tolist(), hi.tolist()]})
        res.quality_features.update({"rim_z_m": rim_z, "opening_x_m": float(hi[0] - lo[0]),
                                     "opening_y_m": float(hi[1] - lo[1])})
        res.pose = Pose(position_m=[float(center[0]), float(center[1]), rim_z], quaternion_xyzw=[0, 0, 0, 1.0])
        res.quality_score_uncalibrated = float(np.clip(res.quality_features.get("valid_depth_ratio", 0), 0, 1))
        return res


def yaw_align(R_tcp: np.ndarray, closing_axis: np.ndarray, target_axis_xy: np.ndarray):
    """Rotate the current TCP orientation about base z by the smallest angle that aligns the finger
    closing axis with target_axis_xy (closing axis is symmetric, so angles are taken mod pi)."""
    from scipy.spatial.transform import Rotation
    a = np.arctan2(closing_axis[1], closing_axis[0])
    b = np.arctan2(target_axis_xy[1], target_axis_xy[0])
    d = (b - a + np.pi / 2) % np.pi - np.pi / 2
    return Rotation.from_euler("z", d).as_matrix() @ R_tcp, float(d)
