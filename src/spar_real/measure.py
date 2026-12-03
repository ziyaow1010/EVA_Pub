"""Measurement extras for the real cell, offered to the open agent with every measured point.

The camera's depth sees through glass and misses thin dark parts, so a point marked on them can come back as the
background behind them. With each measurement the agent also gets:

    ray_at_table_m        : where the camera ray through the pixel meets the table plane (a transparent object's
                            base, or anything standing on the table, is located without its depth)
    nearest_surface_xyz_m : the nearest surface in a small window around the pixel, when it lies clearly in front
                            of the plain value (a thin part in front of its background)

When that nearer surface exists it is also the point's xyz_m (and height_above_table_m): a point marked on a thin
part (peg, handle, rod) measures the part, not the background seen past its edge. The plain value is kept as
background_xyz_m. Knowledge entry `thin_or_transparent` says how to read them.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from spar.open.measure import _base_points_image, measure_point
from spar_real.parcels import pixel_on_table

NEARER_BY_M = 0.015  # the nearest surface is reported when it is this much nearer the camera than the plain value


def foreground_point(pb: np.ndarray, cam_xyz: np.ndarray, uv, half: int = 4, layer_m: float = 0.015
                     ) -> Optional[np.ndarray]:
    """The surface point at a pixel on a thin part: of the points in a (2*half+1)^2 window, only those within
    layer_m of the one nearest the camera, so the background behind the part does not pull the point away."""
    h, w = pb.shape[:2]
    u, v = int(round(uv[0])), int(round(uv[1]))
    if not (0 <= u < w and 0 <= v < h):
        return None
    win = pb[max(v - half, 0):v + half + 1, max(u - half, 0):u + half + 1].reshape(-1, 3)
    win = win[np.isfinite(win).all(1)]
    if not len(win):
        return None
    r = np.linalg.norm(win - cam_xyz, axis=1)
    return np.median(win[r <= r.min() + layer_m], axis=0)


def real_measure_point(obs, uv, table_z: float, camera: str = "side", patch_radius_m: float = 0.05
                       ) -> Dict[str, Any]:
    """`spar.open.measure.measure_point` plus the two extras above."""
    out = measure_point(obs, uv, table_z, camera=camera, patch_radius_m=patch_radius_m)
    cam = obs.cameras[camera]
    xy = pixel_on_table(cam, uv, table_z)
    if xy is not None:
        out["ray_at_table_m"] = [round(float(xy[0]), 3), round(float(xy[1]), 3), round(float(table_z), 3)]
    o = cam.T_base_camera[:3, 3]
    near = foreground_point(_base_points_image(cam), o, uv)
    if near is not None:
        plain = out.get("xyz_m")
        if plain is None or np.linalg.norm(np.asarray(plain) - o) - np.linalg.norm(near - o) > NEARER_BY_M:
            out["nearest_surface_xyz_m"] = [round(float(c), 3) for c in near]
            if plain is not None:
                out["background_xyz_m"] = plain
            out["xyz_m"] = out["nearest_surface_xyz_m"]
            out["height_above_table_m"] = round(float(near[2] - table_z), 3)
            out.pop("error", None)
    return out
