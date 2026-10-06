"""Measurements the open agent can ask for: what is in 3D at a pixel it marked.

The agent never guesses metric values from the image. It marks pixels; this module returns measured geometry in the
robot base frame (position, surface normal, local shape, and the object standing there if there is one), and the
agent computes its waypoints from those numbers.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from spar.geometry import apply_T, invert_T, project
from spar.perception.grounding import min_area_rect_axes
from spar.perception.scene import _base_points_image, _depth_components, estimate_table_z, point_depth_component
from spar.types import Observation


def _r(v, n=3):
    return [round(float(x), n) for x in np.asarray(v).ravel()]


def measure_point(obs: Observation, uv, table_z: float, camera: str = "side", patch_radius_m: float = 0.05) -> Dict[str, Any]:
    """Geometry at one marked pixel (camera pixels). Keys: xyz_m, normal, local_shape, object (optional), error."""
    cam = obs.cameras[camera]
    pb = _base_points_image(cam)
    h, w = pb.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return {"error": "point outside the image"}
    win = pb[max(v - 2, 0):v + 3, max(u - 2, 0):u + 3].reshape(-1, 3)
    win = win[np.isfinite(win).all(1)]
    if len(win) == 0:
        return {"error": "no valid depth at this pixel"}
    xyz = np.median(win, axis=0)
    out: Dict[str, Any] = {"xyz_m": _r(xyz), "height_above_table_m": round(float(xyz[2] - table_z), 3)}

    pts = pb.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    near = pts[np.linalg.norm(pts - xyz, axis=1) < 0.02]
    if len(near) >= 12:  # surface normal from a plane fit, pointing toward the camera
        c = near - near.mean(0)
        n = np.linalg.svd(c, full_matrices=False)[2][2]
        if n @ (cam.T_base_camera[:3, 3] - xyz) < 0:
            n = -n
        out["surface_normal"] = _r(n, 2)
    patch = pts[np.linalg.norm(pts - xyz, axis=1) < patch_radius_m]
    if len(patch) >= 20:  # principal directions of the visible surface around the point
        c = patch - patch.mean(0)
        _, s, vt = np.linalg.svd(c, full_matrices=False)
        ext = [float(np.percentile(c @ vt[i], 98) - np.percentile(c @ vt[i], 2)) for i in range(3)]
        out["local_shape"] = {"radius_m": patch_radius_m, "points": int(len(patch)),
                              "longest_direction": _r(vt[0], 2), "extent_along_it_m": round(ext[0], 3),
                              "second_direction": _r(vt[1], 2), "extent_along_second_m": round(ext[1], 3),
                              "thickness_m": round(ext[2], 3)}

    mask, _ = point_depth_component(obs, (u, v), table_z=table_z, camera_id=camera)
    if mask is not None and 30 <= mask.sum() <= 0.2 * h * w:  # a free-standing thing on the support, not a fixture
        obj = _object_geometry(pb[mask], table_z)
        if obj:
            out["object"] = obj
    return out


def _round_axis(op: np.ndarray, table_z: float) -> Optional[Dict[str, Any]]:
    """The vertical axis of a round thing (can, bottle, bowl, cup) from the part of its surface the camera sees.

    One view shows only the side facing the camera, so the middle of the visible points is not the middle of the
    object. On a surface of revolution every point of one height lies at one distance from the axis: the axis is
    the point that makes those distances most equal within thin height slices. Returns None when the visible
    surface is not round (a box face, an edge, too small an arc)."""
    from scipy.optimize import least_squares
    op = op[op[:, 2] > table_z + 0.008]
    if len(op) < 40:
        return None
    k = np.floor((op[:, 2] - op[:, 2].min()) / 0.006).astype(int)
    keep = np.isin(k, [i for i in np.unique(k) if (k == i).sum() >= 8])
    xy, k = op[keep, :2], k[keep]
    if len(xy) < 40:
        return None

    def spread(c, xy, k):  # each point's distance from the axis minus the median distance of its slice
        d = np.linalg.norm(xy - c, axis=1)
        return d - np.array([np.median(d[k == i]) for i in np.unique(k)])[np.searchsorted(np.unique(k), k)]

    c = xy.mean(0)
    for _ in range(3):  # fit, then drop the slices that are not rings (a lid or a rim seen from above) and refit
        if len(xy) < 40 or len(np.unique(k)) < 2:
            return None
        c = least_squares(spread, c, args=(xy, k), loss="soft_l1", f_scale=0.003).x
        res = spread(c, xy, k)
        bad = [i for i in np.unique(k) if np.sqrt(np.mean(res[k == i] ** 2)) > 0.004]
        if not bad:
            break
        ok = ~np.isin(k, bad)
        xy, k = xy[ok], k[ok]
    else:
        return None
    d = np.linalg.norm(xy - c, axis=1)
    ang = np.sort(np.arctan2(*(xy - c).T[::-1]))
    arc = 2 * np.pi - float(np.max(np.diff(np.concatenate([ang, ang[:1] + 2 * np.pi]))))
    radius = float(np.percentile(d, 95))
    if not (0.012 <= radius <= 0.13) or arc < np.radians(90) or np.sqrt(np.mean(res ** 2)) > 0.003:
        return None
    return {"centre": c, "radius": radius}


def _object_geometry(op: np.ndarray, table_z: float) -> Optional[Dict[str, Any]]:
    """Size and pose of one depth region standing on the support (its visible part; a round thing is completed
    about its axis)."""
    op = op[np.isfinite(op).all(1)]
    if len(op) < 25:
        return None
    top = float(np.percentile(op[:, 2], 95))
    band = op[op[:, 2] > top - max(0.008, 0.25 * (top - table_z))]
    xy = band[:, :2] if len(band) >= 10 else op[:, :2]
    lo, hi = np.percentile(xy, 5, 0), np.percentile(xy, 95, 0)
    obj = {"top_z_m": round(top, 3), "height_above_table_m": round(top - table_z, 3),
           "top_centre_xy_m": _r((lo + hi) / 2), "bounds_min_m": _r(np.percentile(op, 2, 0)),
           "bounds_max_m": _r(np.percentile(op, 98, 0))}
    rect = min_area_rect_axes(op[:, :2])
    if rect is not None:
        c0 = (lo + hi) / 2
        for name, ax in (("narrow", rect[0]), ("wide", rect[1])):
            pr = (op[:, :2] - c0) @ ax
            obj[f"{name}_axis_xy"] = _r(ax, 2)
            obj[f"{name}_width_m"] = round(float(np.percentile(pr, 98) - np.percentile(pr, 2)), 3)
    rnd = _round_axis(op, table_z)
    if rnd is not None:  # the axis is the centre; the bounds become those of the whole round body
        c, r = rnd["centre"], rnd["radius"]
        obj["top_centre_xy_m"] = _r(c)
        obj["round_diameter_m"] = round(2 * r, 3)
        obj["bounds_min_m"] = _r([c[0] - r, c[1] - r, obj["bounds_min_m"][2]])
        obj["bounds_max_m"] = _r([c[0] + r, c[1] + r, obj["bounds_max_m"][2]])
    return obj


def _same_round_thing(a: Dict[str, Any], b: Dict[str, Any], pa: np.ndarray, pb_: np.ndarray) -> bool:
    """Two depth regions belong to one round thing when both have the same axis, or when one has an axis and the
    other is a piece of wall on its surface (something lying inside a bowl is not on its wall and stays separate)."""
    ra, rb = "round_diameter_m" in a, "round_diameter_m" in b
    if ra and rb:
        return float(np.linalg.norm(np.subtract(a["top_centre_xy_m"], b["top_centre_xy_m"]))) < 0.015
    if ra == rb:
        return False
    rnd, pts = (a, pb_) if ra else (b, pa)
    pts = pts[np.isfinite(pts).all(1)]
    r = rnd["round_diameter_m"] / 2
    d = np.linalg.norm(pts[:, :2] - np.asarray(rnd["top_centre_xy_m"]), axis=1)
    on_wall = (d > 0.6 * r) & (d < r + 0.006) & (pts[:, 2] < rnd["top_z_m"] + 0.005)
    return bool(np.mean(on_wall) > 0.85)


def scene_objects(obs: Observation, table_z: float, camera: str = "side", max_objects: int = 14) -> list:
    """Everything that stands on the support as a separate depth region, largest first: a numbered table the agent
    gets for free (no identity: the agent matches the numbers drawn on the image to what it sees). Fixtures that
    fill a large part of the image and flat things thinner than 1 cm are not listed; the agent marks points on
    those itself. Depth regions that are parts of one round thing (the near wall and the far inner wall of a bowl
    or cup, cut apart at the rim) share its axis and are listed as one object."""
    cam = obs.cameras[camera]
    lab, _, pb = _depth_components(cam, table_z, 0.01, 0.015)
    h, w = lab.shape
    regions = []
    for c in range(1, int(lab.max()) + 1):
        mask = lab == c
        if 25 <= int(mask.sum()) <= 0.2 * h * w:
            geo = _object_geometry(pb[mask], table_z)
            if geo:
                regions.append([mask, geo])
    merged = True
    while merged:  # join regions around one axis and measure the union again
        merged = False
        for i in range(len(regions)):
            for j in range(i + 1, len(regions)):
                a, b = regions[i][1], regions[j][1]
                if _same_round_thing(a, b, pb[regions[i][0]], pb[regions[j][0]]):
                    mask = regions[i][0] | regions[j][0]
                    geo = _object_geometry(pb[mask], table_z)
                    if geo and "round_diameter_m" in geo:
                        regions[i] = [mask, geo]
                        del regions[j]
                        merged = True
                        break
            if merged:
                break
    found = []
    for mask, geo in regions:
        vs, us = np.nonzero(mask)
        found.append((int(mask.sum()), [float(us.mean()), float(vs.mean())], geo))
    found.sort(key=lambda f: -f[0])
    return [dict({"id": f"o{i + 1}", "pixel": px}, **geo) for i, (_, px, geo) in enumerate(found[:max_objects])]


def scene_summary(obs: Observation, robot_cfg, home_T: np.ndarray, camera: str = "side") -> Dict[str, Any]:
    """Facts about the frame, the robot and the camera that the agent needs to reason in base coordinates."""
    cam = obs.cameras[camera]
    table_z = estimate_table_z(obs)
    K = cam.rgb_intrinsics
    T_cb = invert_T(cam.T_base_camera)
    p0 = np.array([0.5, 0.0, table_z])
    o = project(apply_T(T_cb, p0[None]), K)[0]
    axes = {}
    for name, d in (("+x", [1, 0, 0]), ("+y", [0, 1, 0]), ("+z", [0, 0, 1])):
        e = project(apply_T(T_cb, (p0 + 0.2 * np.array(d, float))[None]), K)[0] - o
        e = e / (np.linalg.norm(e) + 1e-9)
        horiz = "right" if e[0] > 0 else "left"
        vert = "down" if e[1] > 0 else "up"
        axes[name] = f"mostly {horiz if abs(e[0]) > abs(e[1]) else vert} in the image (image direction [{e[0]:.2f}, {e[1]:.2f}])"
    occ = robot_cfg.gripper_occupancy
    return {
        "table_z_m": round(float(table_z), 3),
        "base_frame": "origin at the robot base; +x forward away from the robot, +y to the robot's left, +z up; metres",
        "axes_in_image": axes,
        "camera_position_m": _r(cam.T_base_camera[:3, 3]),
        "tool_start_position_m": _r(home_T[:3, 3]),
        "workspace_bounds_m": robot_cfg.workspace_bounds_m,
        "gripper": {"type": "parallel jaw", "max_opening_m": robot_cfg.gripper_max_width_m,
                    "tool_point": "midway between the two fingertip pads",
                    "fingers_extend_below_tool_point_m": occ.finger_bottom_below_tcp_m,
                    "palm_starts_above_tool_point_m": occ.hand_bottom_above_tcp_m,
                    "palm_half_length_along_closing_axis_m": occ.hand_half_length_along_closing_m,
                    "palm_half_width_m": occ.hand_half_width_m},
        "comfortable_reach": robot_cfg.reach or None,
    }


def table_height(obs: Observation) -> Optional[float]:
    return estimate_table_z(obs)
