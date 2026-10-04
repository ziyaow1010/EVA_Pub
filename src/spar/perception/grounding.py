"""Metric 3D grounding from a 2D mask + registered depth.

The mask source is pluggable (oracle segmentation for ablations, VLM pointing, open-vocabulary
segmenters). Geometry is computed only from legal inputs: RGB-D, intrinsics, extrinsics and the
robot's own gripper kinematics.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from spar.geometry import (R_to_quat_xyzw, apply_T, backproject, grasp_frame, quat_xyzw_to_R, resample_mask,
                           tilted_approach)
from spar.types import (CameraFrame, CameraStatus, GeometryType, GroundingRequest, GroundingResult,
                                 GroundingStatus, Observation, Pose)

# A segmenter maps (query, camera_id, observation) -> (mask in RGB pixels or None, info dict)
Segmenter = Callable[[GroundingRequest, str, Observation], Tuple[Optional[np.ndarray], Dict]]


class GeometricGrounder:
    """Grasp poses and support regions from a mask + registered depth.

    Poses depend only on scene geometry, the gripper model and the robot's nominal tool orientation and reach
    (all from the robot config) - never on where the arm currently is."""

    def __init__(self, segmenter: Segmenter, segmenter_source: str, params: Dict, now: Callable[[], float],
                 closing_axis_fn: Optional[Callable] = None, tcp_R_fn: Optional[Callable] = None):
        # closing_axis_fn / tcp_R_fn are accepted for backwards compatibility and ignored
        self.segment = segmenter
        self.source = segmenter_source
        self.p = params
        self.now = now
        self.R_nominal = quat_xyzw_to_R(params.get("nominal_tool_quat_xyzw", [1.0, 0.0, 0.0, 0.0]))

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

        pts, table_z, q, scene_pts = self._object_points(mask_rgb, cam)
        res.quality_features.update(q)
        if pts is None:
            return self._fail(res, GroundingStatus.INSUFFICIENT_DEPTH, "too few valid depth points")
        res.region = {"points_base_summary": {"n": int(len(pts)), "min": pts.min(0).tolist(),
                                               "max": pts.max(0).tolist()},
                      "table_z_m": table_z}
        if req.geometry_type == GeometryType.GRASP_POSE:
            strategy = (req.skill_requirements.extra or {}).get("grasp_strategy", "top_down_center")
            res.quality_features["grasp_strategy_rim"] = float(strategy == "top_down_rim")
            res.evidence_refs["grasp_strategy"] = strategy
            if strategy == "top_down_rim":
                return self._rim_grasp(res, pts, table_z, scene_pts, cam,
                                       (req.skill_requirements.extra or {}).get("grasp_point_px"))
            return self._grasp_pose(res, pts, table_z, scene_pts)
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
            return None, None, q, None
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
        # everything else the camera sees (obstacles for collision filtering); target dilated out
        others = valid & ~ndimage.binary_dilation(mask_d, iterations=p.get("obstacle_exclusion_px", 3))
        scene_pts = apply_T(cam.T_base_camera, backproject(cam.depth_m, cam.depth_intrinsics, others)[0])
        return pts, table_z, q, scene_pts

    def _grasp_pose(self, res: GroundingResult, pts: np.ndarray, table_z: Optional[float],
                    scene_pts: Optional[np.ndarray] = None) -> GroundingResult:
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
        # Widths must be measured where the fingers close (grasp band), not only at the top surface:
        # gable-top cartons and bottles are narrower at the top than at the grasp height.
        band_lo = tcp_z_nominal(top_z, table_z, height, p) - p.get("grasp_band_below_tcp_m", 0.01)
        gxy = pts[pts[:, 2] >= band_lo][:, :2]
        gxy = gxy if len(gxy) >= 10 else xy

        # Face-aligned axes from the minimum-area rectangle of the grasp-band footprint. PCA axes are arbitrary
        # for square footprints, which makes the fingers close across a box's diagonal.
        rect = min_area_rect_axes(gxy)
        if rect is not None:
            minor, major_axis = rect
            evecs = np.stack([minor, major_axis], axis=1)

        def extent(axis):
            pr = (gxy - center_xy) @ axis
            return float(np.percentile(pr, 98) - np.percentile(pr, 2))
        minor_extent, major_extent = extent(minor), extent(evecs[:, 1])
        res.quality_features.update({"top_z_m": top_z, "table_z_m": table_z, "height_m": height,
                                     "minor_extent_m": minor_extent, "major_extent_m": major_extent,
                                     "elongation": float(np.sqrt(evals[1] / max(evals[0], 1e-12)))})
        max_w = res.request.skill_requirements.gripper_max_width_m
        if minor_extent > max_w - p.get("width_margin_m", 0.005):
            return self._fail(res, GroundingStatus.UNSUPPORTED,
                              f"visible minor extent {minor_extent:.3f}m exceeds gripper width {max_w:.3f}m")
        tcp_z = tcp_z_nominal(top_z, table_z, height, p)
        # orientation: tool z down; closing axis (from robot kinematics) aligned with the object's minor axis
        # candidate closing directions: minor axis (+/- small offsets), major axis if it fits the opening
        major = evecs[:, 1]
        # Per-side finger clearance must exceed the expected centre error along the closing axis.
        # Error model from P0 (scripts/calibrate): larger along the camera's horizontal viewing direction.
        view = np.asarray(self.p.get("view_dir_xy", [-1.0, 0.0]), float)
        view /= np.linalg.norm(view) + 1e-12
        s_view, s_lat = self.p.get("center_sigma_view_m", 0.01), self.p.get("center_sigma_lateral_m", 0.003)

        def clearance_ok(axis, need):
            err = abs(axis @ view) * s_view + abs(axis @ np.array([-view[1], view[0]])) * s_lat
            return (max_w - need) / 2 - err >= p.get("min_finger_clearance_m", 0.003)

        cands, rejected_clearance = [], 0
        for off in (0.0, np.deg2rad(15), -np.deg2rad(15), np.deg2rad(30), -np.deg2rad(30)):
            need = abs(np.cos(off)) * minor_extent + abs(np.sin(off)) * major_extent
            c, s_ = np.cos(off), np.sin(off)
            axis = np.array([c * minor[0] - s_ * minor[1], s_ * minor[0] + c * minor[1]])
            if clearance_ok(axis, need):
                cands.append((abs(off), axis))
            else:
                rejected_clearance += 1
        # Prefer vertical faces: if the object is narrower at the top of the finger band than at the bottom
        # along one axis (sloped faces, e.g. a gable-top carton), fingers closing along that axis sit on slopes
        # and the object slips. Compare the taper of both axes and close along the less tapered one.
        band = pts[pts[:, 2] >= band_lo]
        taper_minor = taper_major = 0.0
        if len(band) >= 30:
            z_mid = (band_lo + top_z) / 2
            up, low = band[band[:, 2] >= z_mid][:, :2], band[band[:, 2] < z_mid][:, :2]

            def ext(xy_, axis):
                pr = (xy_ - center_xy) @ axis
                return float(np.percentile(pr, 98) - np.percentile(pr, 2))
            if len(up) >= 10 and len(low) >= 10:
                taper_minor = ext(low, minor) - ext(up, minor)
                taper_major = ext(low, major) - ext(up, major)
        res.quality_features.update({"taper_minor_m": taper_minor, "taper_major_m": taper_major})
        prefer_major = taper_minor - taper_major > p.get("taper_preference_m", 0.008)
        if clearance_ok(major, major_extent):
            cands.append((-1.0 if prefer_major else np.pi / 2, major))
        res.quality_features["closing_on_vertical_faces_preferred"] = float(prefer_major)
        res.quality_features["grasp_rejected_by_clearance"] = float(rejected_clearance)
        occ = self.p.get("gripper_occupancy")
        requested = (res.request.skill_requirements.extra or {}).get("approach") or "top_down"
        tilts = [25.0, 35.0, 15.0, 0.0] if requested == "angled_toward_robot" else [0.0, 20.0, 35.0]
        radial = center_xy / (np.linalg.norm(center_xy) + 1e-9)
        tangential = np.array([-radial[1], radial[0]])
        clear = p.get("approach_clearance_m", 0.10)
        chosen, n_coll, reach_log = None, {}, {}
        for tilt in tilts:
            approach = tilted_approach(radial, np.deg2rad(tilt))
            if tilt == 0.0:
                axes = [a for _, a in sorted(cands, key=lambda c: c[0])]
            else:
                # tilted: keep both fingers at the same height by closing across the tilt plane
                axes = [tangential] if clearance_ok(tangential, extent(tangential)) else []
            # fingers must clear the support surface when the tool is tilted
            z_t = max(tcp_z, table_z + p.get("finger_table_clearance_m", 0.01)
                      + (occ["finger_half_width_m"] * np.sin(np.deg2rad(tilt)) if occ else 0.0))
            tcp = np.array([center_xy[0], center_xy[1], z_t])
            margin = min(reach_margin(tcp, approach, p.get("reach")),
                         reach_margin(tcp - approach * clear, approach, p.get("reach")))
            reach_log[f"tilt{tilt:.0f}"] = round(float(margin), 4) if np.isfinite(margin) else None
            if margin < 0:
                continue
            for axis in axes:
                R = grasp_frame(approach, axis, self.R_nominal)
                det: Dict = {}
                hits = gripper_collisions(scene_pts, R, tcp, table_z, occ, det) if (occ and scene_pts is not None) else 0
                key = f"tilt{tilt:.0f}_axis{np.rad2deg(np.arctan2(axis[1], axis[0])):.0f}deg"
                n_coll[key] = hits
                if det:
                    res.region.setdefault("blocking_obstacles", {})[key] = det
                if hits < (occ.get("collision_point_threshold", 3) if occ else 1):
                    chosen = (R, tcp, tilt, margin)
                    break
            if chosen is not None:
                break
        res.quality_features["grasp_candidates"] = float(len(cands))
        res.region["grasp_candidate_collisions"] = n_coll
        res.region["approach"] = {"requested": requested, "reach_margin_m_by_tilt": reach_log}
        if chosen is None:
            why = "unreachable for every approach tilt" if not n_coll else "no collision-free grasp"
            return self._fail(res, GroundingStatus.UNSUPPORTED,
                              f"{why}: reach {reach_log}, collisions {n_coll}")
        R, tcp, tilt, margin = chosen
        res.region["approach"].update({"tilt_deg": tilt, "reach_margin_m": float(margin) if np.isfinite(margin) else None,
                                       "overridden": (tilt > 0) != (requested == "angled_toward_robot")})
        res.quality_features["approach_tilt_deg"] = float(tilt)
        res.pose = Pose(position_m=[float(tcp[0]), float(tcp[1]), float(tcp[2])],
                        quaternion_xyzw=R_to_quat_xyzw(R).tolist())
        res.region["object_bottom_below_tcp_m"] = float(tcp[2] - table_z)
        res.quality_score_uncalibrated = float(np.clip(res.quality_features.get("valid_depth_ratio", 0), 0, 1))
        return res

    def _rim_grasp(self, res: GroundingResult, pts: np.ndarray, table_z: Optional[float],
                   scene_pts: Optional[np.ndarray], cam: CameraFrame, grasp_point_px) -> GroundingResult:
        """Pinch the wall of an open container at its rim: closing axis radial, one finger inside and one
        outside. Candidates are rim points around the circle fitted to the rim, ordered by distance to the
        planner's grasp point (default: the side nearest the robot), filtered by observed collisions."""
        p = self.p
        occ = p.get("gripper_occupancy")
        top_z = float(np.percentile(pts[:, 2], 95))
        if table_z is None or top_z - table_z < 0.005:
            table_z = float(np.percentile(pts[:, 2], 2))
        height = top_z - table_z
        band = max(p.get("top_band_min_m", 0.008), 0.2 * height)
        rim = pts[pts[:, 2] > top_z - band]
        if len(rim) < 20:
            return self._fail(res, GroundingStatus.INSUFFICIENT_DEPTH, "too few rim points")
        centre, radius = fit_circle_xy(rim[:, :2])
        res.quality_features.update({"top_z_m": top_z, "table_z_m": table_z, "height_m": height,
                                     "rim_radius_m": radius, "rim_points": float(len(rim))})
        # preferred rim location: the planner's pixel (back-projected), else the side nearest the robot base
        want = None
        if grasp_point_px is not None:
            K = cam.depth_intrinsics
            u, v = int(round(grasp_point_px[0])), int(round(grasp_point_px[1]))
            if 0 <= u < K.width and 0 <= v < K.height and cam.validity_mask[v, u]:
                z = float(cam.depth_m[v, u])
                want = apply_T(cam.T_base_camera, np.array([[(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z]]))[0][:2]
        if want is None:
            want = centre - radius * centre / (np.linalg.norm(centre) + 1e-9)
        ang = np.arctan2(rim[:, 1] - centre[1], rim[:, 0] - centre[0])
        grasp_depth = min(p.get("rim_grasp_depth_m", 0.02), 0.6 * height)
        if occ:
            grasp_depth = min(grasp_depth, occ["hand_bottom_above_tcp_m"] - occ.get("hand_top_clearance_margin_m", 0.0))
        tcp_z = max(top_z - grasp_depth, table_z + p.get("finger_table_clearance_m", 0.01))
        cands = []
        for a in np.deg2rad(np.arange(-180, 180, 15)):
            near = np.abs((ang - a + np.pi) % (2 * np.pi) - np.pi) < np.deg2rad(10)
            if near.sum() < 5:
                continue  # this part of the rim is not observed
            q = np.median(rim[near, :2], axis=0)
            cands.append((float(np.linalg.norm(q - want)), q))
        res.quality_features["grasp_candidates"] = float(len(cands))
        n_coll, chosen = {}, None
        for _, q in sorted(cands, key=lambda c: c[0]):
            r = (q - centre) / (np.linalg.norm(q - centre) + 1e-9)
            det: Dict = {}
            Rq = grasp_frame([0.0, 0.0, -1.0], r, self.R_nominal)
            hits = gripper_collisions(scene_pts, Rq, np.array([q[0], q[1], tcp_z]), table_z, occ, det) \
                if (occ and scene_pts is not None) else 0
            key = f"{np.rad2deg(np.arctan2(r[1], r[0])):.0f}deg"
            n_coll[key] = hits
            if det:
                res.region.setdefault("blocking_obstacles", {})[key] = det
            if hits < (occ.get("collision_point_threshold", 3) if occ else 1):
                chosen = (q, r)
                break
        res.region["grasp_candidate_collisions"] = n_coll
        if chosen is None:
            return self._fail(res, GroundingStatus.UNSUPPORTED,
                              f"no collision-free rim grasp among {len(cands)} candidates: {n_coll}")
        q, r = chosen
        R = grasp_frame([0.0, 0.0, -1.0], r, self.R_nominal)
        res.quality_features["approach_tilt_deg"] = 0.0
        res.pose = Pose(position_m=[float(q[0]), float(q[1]), float(tcp_z)], quaternion_xyzw=R_to_quat_xyzw(R).tolist())
        res.region["object_bottom_below_tcp_m"] = float(tcp_z - table_z)
        res.region["grasp_offset_xy_m"] = (q - centre).tolist()  # TCP relative to the object's centre
        res.region["object_centre_xy_m"] = centre.tolist()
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


def fit_circle_xy(xy: np.ndarray):
    """Algebraic least-squares circle through 2D points. Returns (centre[2], radius)."""
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    cx, cy, c = np.linalg.lstsq(A, b, rcond=None)[0]
    return np.array([cx, cy]), float(np.sqrt(max(c + cx * cx + cy * cy, 0.0)))


def min_area_rect_axes(xy: np.ndarray):
    """(short_axis, long_axis) unit vectors of the minimum-area enclosing rectangle (rotating calipers over the
    convex hull's edge directions), using 2-98 percentile extents for robustness to stray points."""
    from scipy.spatial import ConvexHull, QhullError
    if len(xy) < 5:
        return None
    try:
        hull = xy[ConvexHull(xy).vertices]
    except (QhullError, ValueError):
        return None
    best = None
    for i in range(len(hull)):
        e = hull[(i + 1) % len(hull)] - hull[i]
        n = np.linalg.norm(e)
        if n < 1e-6:
            continue
        a = e / n
        b = np.array([-a[1], a[0]])
        pa, pb = xy @ a, xy @ b
        wa = np.percentile(pa, 98) - np.percentile(pa, 2)
        wb = np.percentile(pb, 98) - np.percentile(pb, 2)
        if best is None or wa * wb < best[0]:
            best = (wa * wb, (a, b) if wa <= wb else (b, a))
    return None if best is None else best[1]


def tcp_z_nominal(top_z: float, table_z: float, height: float, p: Dict) -> float:
    grasp_depth = min(p.get("grasp_depth_m", 0.03), 0.6 * height)
    occ = p.get("gripper_occupancy")
    if occ:  # the hand must stay above the target's top (measured hand bottom minus a margin)
        grasp_depth = min(grasp_depth, occ["hand_bottom_above_tcp_m"] - occ.get("hand_top_clearance_margin_m", 0.0))
    return max(top_z - grasp_depth, table_z + p.get("finger_table_clearance_m", 0.01))


def reach_margin(tcp_xyz, approach, reach: Optional[Dict]) -> float:
    """Distance left before the arm is fully stretched: max wrist distance minus the distance from the shoulder
    to the wrist centre (TCP moved back along the tool axis by the tool length). +inf without a reach model."""
    if not reach:
        return float("inf")
    wrist = np.asarray(tcp_xyz, float) - np.asarray(approach, float) * reach["tool_length_m"]
    return float(reach["max_wrist_distance_m"] - np.linalg.norm(wrist - np.asarray(reach["shoulder_xyz_m"], float)))


def gripper_collisions(scene_pts: np.ndarray, R_tool: np.ndarray, tcp_xyz, table_z: float, occ: Dict,
                       detail: Optional[Dict] = None) -> int:
    """Count observed scene points inside the gripper's volume (hand box + two open fingers) for a grasp with
    tool orientation R_tool (columns: x, closing axis y, approach z) at tcp_xyz. Evaluated in the tool frame, so
    it holds for any approach direction. Support-surface points are ignored."""
    pt = (scene_pts - np.asarray(tcp_xyz, float)) @ R_tool  # scene points in the tool frame
    x, y, z = pt[:, 0], pt[:, 1], pt[:, 2]  # z > 0: beyond the TCP along the approach
    above_table = scene_pts[:, 2] > table_z + 0.005
    top = occ.get("hand_top_above_tcp_m", np.inf)
    hand = (np.abs(y) <= occ["hand_half_length_along_closing_m"]) & (np.abs(x) <= occ["hand_half_width_m"]) & \
        (z <= -occ["hand_bottom_above_tcp_m"]) & (z >= -top)
    m = occ.get("occlusion_margin_m", 0.0)  # obstacles partly hidden behind the target are only partly observed
    f_in, f_out = 0.04, 0.04 + occ["finger_thickness_m"] + m  # open fingers at ~0.04 m from the centre
    fingers = (np.abs(y) >= f_in) & (np.abs(y) <= f_out) & (np.abs(x) <= occ["finger_half_width_m"] + m) & \
        (z <= occ["finger_bottom_below_tcp_m"]) & (z >= -top)
    hit = (hand | fingers) & above_table
    if detail is not None and hit.any():
        hp = scene_pts[hit]
        detail.update({"n": int(hit.sum()), "hand_hits": int((hand & above_table).sum()),
                       "finger_hits": int((fingers & above_table).sum()),
                       "centroid_m": hp.mean(0).round(4).tolist(), "max_z_m": float(hp[:, 2].max()),
                       "min_z_m": float(hp[:, 2].min())})
    return int(hit.sum())
