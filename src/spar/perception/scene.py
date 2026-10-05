"""Class-agnostic scene analysis from depth: support height, above-support depth regions selected by a point, a
box or blocking points, and free table space. Sensor data only; no object identity is needed."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage

from spar.geometry import apply_T, backproject, resample_mask
from spar.types import (GeometryType, GroundingRequest, GroundingResult, GroundingStatus, Observation, Pose,
                                 SkillRequirements)


def _base_points_image(cam):
    """Per-pixel base-frame points (h, w, 3) for the depth image; NaN where invalid."""
    K = cam.depth_intrinsics
    vv, uu = np.mgrid[0:K.height, 0:K.width]
    z = cam.depth_m
    pc = np.stack([(uu - K.cx) / K.fx * z, (vv - K.cy) / K.fy * z, z], -1).reshape(-1, 3)
    pb = apply_T(cam.T_base_camera, pc).reshape(K.height, K.width, 3)
    pb[~cam.validity_mask] = np.nan
    return pb


def _depth_components(cam, table_z: float, min_height_m: float, depth_edge_m: float, exclude=None):
    """Label connected above-support regions, cut along depth discontinuities so that objects overlapping in the
    image (one behind another) separate. Returns (labels, above-support mask, per-pixel base points)."""
    pb = _base_points_image(cam)
    above = np.nan_to_num(pb[..., 2], nan=-1) > table_z + min_height_m
    z = np.nan_to_num(cam.depth_m, nan=0.0)
    seed = above & (ndimage.maximum_filter(z, size=3) - ndimage.minimum_filter(z, size=3) < depth_edge_m)
    if exclude is not None:
        seed &= ~ndimage.binary_dilation(exclude, iterations=2)
    return ndimage.label(seed)[0], above, pb


def blocking_object_mask(obs: Observation, blocking: Dict, table_z: float, exclude_mask: Optional[np.ndarray],
                         min_height_m: float = 0.01, depth_edge_m: float = 0.015) -> Tuple[Optional[np.ndarray], Dict]:
    """Mask (depth/RGB grid; same resolution in LIBERO) of the above-table region containing the blocking centroid."""
    lab, above, pb = _depth_components(obs.cameras["side"], table_z, min_height_m, depth_edge_m, exclude_mask)
    if lab.max() == 0:
        return None, {"error": "no above-table regions"}
    c = np.asarray(blocking["centroid_m"])
    d = np.linalg.norm(np.nan_to_num(pb, nan=1e3) - c, axis=-1)
    d[lab == 0] = np.inf
    v, u = np.unravel_index(np.argmin(d), d.shape)
    if not np.isfinite(d[v, u]) or d[v, u] > 0.05:
        return None, {"error": "blocking centroid not on a visible above-table region"}
    mask = ndimage.binary_dilation(lab == lab[v, u], iterations=1) & above
    return mask, {"component_px": int(mask.sum()), "seed_px": [int(u), int(v)], "seed_dist_m": float(d[v, u])}


def free_table_spot(obs: Observation, table_z: float, avoid_xy: list, workspace: Dict, radius_m: float = 0.08,
                    min_dist_from_avoid_m: float = 0.18, prefer_xy=None) -> Optional[np.ndarray]:
    """A table location with no observed above-table points within radius_m, away from avoid_xy points."""
    cam = obs.cameras["side"]
    pb = _base_points_image(cam).reshape(-1, 3)
    pb = pb[np.isfinite(pb).all(1)]
    table = pb[np.abs(pb[:, 2] - table_z) < 0.005]
    obstacles = pb[pb[:, 2] > table_z + 0.01]
    if len(table) < 100:
        return None
    lo, hi = np.percentile(table[:, :2], 5, 0), np.percentile(table[:, :2], 95, 0)
    lo = np.maximum(lo, [workspace["x"][0] + 0.1, workspace["y"][0] + 0.1])
    hi = np.minimum(hi, [workspace["x"][1] - 0.1, workspace["y"][1] - 0.1])
    best, best_cost = None, np.inf
    for x in np.arange(lo[0], hi[0], 0.02):
        for y in np.arange(lo[1], hi[1], 0.02):
            p = np.array([x, y])
            if len(obstacles) and np.min(np.linalg.norm(obstacles[:, :2] - p, axis=1)) < radius_m:
                continue
            if any(np.linalg.norm(p - np.asarray(a)) < min_dist_from_avoid_m for a in avoid_xy):
                continue
            # must be visibly table (so we know the surface is there)
            if np.min(np.linalg.norm(table[:, :2] - p, axis=1)) > 0.01:
                continue
            cost = 0.0 if prefer_xy is None else float(np.linalg.norm(p - np.asarray(prefer_xy)))
            if cost < best_cost:
                best, best_cost = p, cost
    return best


def table_place_grounding(spot_xy: np.ndarray, table_z: float, obs: Observation) -> GroundingResult:
    req = GroundingRequest("free table spot", GeometryType.SUPPORT_REGION, SkillRequirements(0.08))
    g = GroundingResult(status=GroundingStatus.OK, request=req, observation_id=obs.observation_id,
                        timestamp=obs.cameras["side"].timestamp, camera_id="side")
    g.region = {"type": "table_free_spot", "center_xy_m": spot_xy.tolist(), "rim_z_m": table_z,
                "aabb_xy_m": [(spot_xy - 0.04).tolist(), (spot_xy + 0.04).tolist()]}
    g.pose = Pose(position_m=[float(spot_xy[0]), float(spot_xy[1]), table_z], quaternion_xyzw=[0, 0, 0, 1.0])
    return g


def estimate_table_z(obs: Observation) -> float:
    """Support-plane height as the mode of observed point heights (the table dominates the side view)."""
    pb = _base_points_image(obs.cameras["side"]).reshape(-1, 3)
    z = pb[np.isfinite(pb).all(1), 2]
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.004, 0.004))
    k = int(np.argmax(hist))
    return float(np.median(z[(z >= edges[k]) & (z < edges[k + 1])]))


def point_depth_component(obs: Observation, uv, table_z: Optional[float] = None, min_height_m: float = 0.01,
                          depth_edge_m: float = 0.015, camera_id: str = "side") -> Tuple[Optional[np.ndarray], Dict]:
    """Class-agnostic segmentation from a pointed pixel: the above-support depth region containing it."""
    if table_z is None:
        table_z = estimate_table_z(obs)
    lab, above, _ = _depth_components(obs.cameras[camera_id], table_z, min_height_m, depth_edge_m)
    u, v = int(round(uv[0])), int(round(uv[1]))
    # snap to the nearest labelled pixel within 4 px (points can land on an edge pixel)
    win = lab[max(v - 4, 0):v + 5, max(u - 4, 0):u + 5]
    if win.max() == 0:
        return None, {"error": f"point {uv} is not on an above-support region", "table_z_m": table_z}
    vals, counts = np.unique(win[win > 0], return_counts=True)
    comp = vals[np.argmax(counts)]
    mask = ndimage.binary_dilation(lab == comp, iterations=1) & above
    return mask, {"component_px": int(mask.sum()), "table_z_m": table_z}


def box_depth_components(obs: Observation, box, table_z: Optional[float] = None, min_height_m: float = 0.01,
                         depth_edge_m: float = 0.015, min_inside_frac: float = 0.7, joined_fallback: bool = False
                         ) -> Tuple[Optional[np.ndarray], Dict]:
    """Class-agnostic segmentation of a container/support from a box: the union of above-support depth components
    that lie mostly inside the box (front wall, liner and back wall of a basket are separate components). When the
    container's region is joined to a neighbour's (two bowls touching in the image), no component lies mostly
    inside; with `joined_fallback` the parts inside the box of the components that overlap it substantially are
    then used (real cell); without it the result is what LIBERO was evaluated with."""
    if table_z is None:
        table_z = estimate_table_z(obs)
    lab, above, _ = _depth_components(obs.cameras["side"], table_z, min_height_m, depth_edge_m)
    u0, v0, u1, v1 = [int(round(x)) for x in box]
    inbox = np.zeros_like(above)
    inbox[max(v0, 0):v1 + 1, max(u0, 0):u1 + 1] = True
    keep = np.zeros_like(above)
    kept = 0
    for c in np.unique(lab[inbox & (lab > 0)]):
        comp = lab == c
        if (comp & inbox).sum() / comp.sum() >= min_inside_frac:
            keep |= comp
            kept += 1
    clipped = False
    box_px = max(int((inbox & above).sum()), 1)
    if joined_fallback and (keep & inbox).sum() < 0.25 * box_px:  # only specks qualified: joined to a neighbour
        for c in np.unique(lab[inbox & (lab > 0)]):
            if ((lab == c) & inbox).sum() >= 0.25 * box_px:
                keep |= lab == c
                kept += 1
        clipped = kept > 0
    if kept == 0:
        return None, {"error": f"no above-support component inside box {box}", "table_z_m": table_z}
    mask = ndimage.binary_dilation(keep, iterations=1) & above & inbox
    info = {"component_px": int(mask.sum()), "components": kept, "table_z_m": table_z}
    if joined_fallback:
        info["clipped_to_box"] = clipped
    return mask, info


def backproject_mask(cam, mask: np.ndarray) -> np.ndarray:
    """Camera-frame points of a mask given in RGB pixels (resampled to the depth grid, valid depth only)."""
    m = resample_mask(mask, cam.rgb_intrinsics, cam.depth_intrinsics) & cam.validity_mask
    return backproject(cam.depth_m, cam.depth_intrinsics, m)[0]
