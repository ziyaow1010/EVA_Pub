"""Look before a grasp (one pass): re-aim a top-down grasp at where the object is now.

A one-pass program grounds every grasp in the first image. Soft or touching objects move when a neighbour is
taken: a grasp then closes on nothing, or presses into a bag that has slid up and trips the collision protection.
Before each top-down grasp the arm stops above it, the wrist camera looks down, and the grasp point is moved to
the object found there now. Only measurement; the program's order, approach and closing axis are kept.

    xy : kept while the object is still under the planned point; otherwise moved to the nearest object found
         within SEARCH_R_M, at most MAX_SHIFT_M
    z  : kept within [surface - DEPTH_MAX_M, surface - DEPTH_MIN_M] of the surface seen there now, never closer
         than TABLE_CLEAR_M to the table. The surface is the top of what is under the fingers: the height that
         TOP_FRACTION of the points around it (at least TOP_MIN_POINTS) reach. At a thin rim most points around the
         point are the walls inside and outside it; their 80th percentile put a bowl's rim 3.4 cm low and moved
         its grasp 2.6 cm deeper (2026-12-04)
    thin: when the highest thing within CLUSTER_R_M is narrow (THIN_TOP_M: a pen in a cup), the grasp moves onto
         the middle of its top and its depth is taken below that top. A pen is missed by about a centimetre across
         the closing line; the fixed camera's estimate is not that good everywhere (2026-12-05: three misses).
         With the closing axis given, the closed fingertips are also kept SWEEP_CLEAR_M above what the fingers
         pass over (a holder's rim): 2026-12-05 the fixed camera put a cup's rim 1.2 cm low, the grasp was planned
         2 mm below it, and the fingers came down on the rim and stopped
    edge: when what is under the point is well below the planned grasp (a bowl's inside next to its rim), the
         program meant the edge beside it, not the hollow: the grasp moves to the nearest top of what stands at
         about the planned height within EDGE_R_M (the rim), and its depth is taken below that top. 2026-12-05,
         X5: a rim grasp planned 4 cm inside a bowl's rim (the fixed camera's depth direction) was taken down to
         the bowl's floor, 8 mm above the table, and the fingers met the table
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

MIN_H_M, MAX_H_M = 0.012, 0.25   # what stands on the table (same cut as the markerless calibration)
SEARCH_R_M = 0.10                # look for the object this far around the planned point
KEEP_R_M = 0.015                 # object points this close to the planned point: the object is still there
CLUSTER_R_M = 0.03               # a moved object's centre: points this close to its nearest point
MAX_SHIFT_M = 0.08
DEPTH_MIN_M, DEPTH_MAX_M = 0.01, 0.03
TABLE_CLEAR_M = 0.015            # 2026-12-05 (was 0.008): the X5's fingertip height is known to about 8 mm
THIN_TOP_M = 0.03                # a top narrower than this (a pen, a stick) is centred on: within ~1 cm it is missed
THIN_TOP_DROP_M = 0.01           # the top: points within this of the highest
SWEEP_CLEAR_M = 0.015            # closed fingertips above a rim they pass over (the X5's fingertip height: +-8 mm)
FINGER_HALF_W_M = 0.015          # half the fingers' width across the closing line, with a margin
OWN_TOP_R_M = 0.015              # the thin object's own points: this close to its axis
EDGE_R_M = 0.06                  # an edge (a rim) beside a hollow is looked for this far around the planned point
TOP_FRACTION, TOP_MIN_POINTS = 0.03, 5   # a few stray points above the top are ignored
MIN_POINTS = 40


def relocate_grasp(points_base: np.ndarray, planned_xyz, table_z: float, closing_axis=None,
                   open_half_m: float = 0.0475) -> Tuple[np.ndarray, Dict[str, Any]]:
    """New grasp point from base-frame points seen now around a planned top-down grasp. Returns (xyz, info).
    closing_axis (base frame) lets a grasp on a thin top keep the fingers' sweep clear of what is around it."""
    p = np.asarray(planned_xyz, float)
    pts = points_base.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    h = pts[:, 2] - table_z
    obj = pts[(h > MIN_H_M) & (h < MAX_H_M)]
    d = np.linalg.norm(obj[:, :2] - p[:2], axis=1)
    if (d < SEARCH_R_M).sum() < MIN_POINTS:
        return p, {"found": False, "note": "nothing standing on the table near the planned point: kept"}
    xy = p[:2].copy()
    moved = (d < KEEP_R_M).sum() < MIN_POINTS // 4
    if moved:
        p0 = obj[np.argmin(d), :2]
        c = obj[np.linalg.norm(obj[:, :2] - p0, axis=1) < CLUSTER_R_M, :2].mean(0)
        shift = c - p[:2]
        n = float(np.linalg.norm(shift))
        xy = p[:2] + (shift * min(1.0, MAX_SHIFT_M / n) if n > 0 else 0)
    local = obj[np.linalg.norm(obj[:, :2] - xy, axis=1) < KEEP_R_M, 2]
    if len(local) < 5:
        local = obj[np.linalg.norm(obj[:, :2] - xy, axis=1) < CLUSTER_R_M, 2]
    surface = _top(local)
    edge = centred = False
    around = obj[np.linalg.norm(obj[:, :2] - xy, axis=1) < CLUSTER_R_M]
    if len(around) >= TOP_MIN_POINTS:
        top_z = _top(around[:, 2])
        top = around[around[:, 2] > top_z - THIN_TOP_DROP_M]
        span = np.percentile(top[:, :2], 95, axis=0) - np.percentile(top[:, :2], 5, axis=0)
        # round or oval, not an arc of a rim: as wide one way as about the other
        if len(top) >= TOP_MIN_POINTS and span.max() <= THIN_TOP_M and span.min() >= 0.5 * span.max():
            # a thin top (a pen, a stick) is the highest thing near the point: the grasp goes onto its axis
            xy, surface, centred = top[:, :2].mean(0), top_z, True
    if not centred and surface < p[2] - DEPTH_MAX_M:
        # under the fingers is a hollow well below the grasp: the edge beside it that stands about as high as planned
        band = obj[(obj[:, 2] > p[2] - DEPTH_MAX_M) & (obj[:, 2] < p[2] + DEPTH_MAX_M + 0.02)]
        band = band[np.linalg.norm(band[:, :2] - p[:2], axis=1) < EDGE_R_M]
        if len(band) >= MIN_POINTS // 4:
            q = band[np.argmin(np.linalg.norm(band[:, :2] - p[:2], axis=1)), :2]
            near = band[np.linalg.norm(band[:, :2] - q, axis=1) < CLUSTER_R_M]
            surface = _top(near[:, 2])
            top = near[near[:, 2] > surface - 0.006]
            xy = top[np.argmin(np.linalg.norm(top[:, :2] - p[:2], axis=1)), :2]
            n = float(np.linalg.norm(xy - p[:2]))
            if n > MAX_SHIFT_M:
                xy = p[:2] + (xy - p[:2]) * MAX_SHIFT_M / n
            edge = True
    n = float(np.linalg.norm(xy - p[:2]))
    if n > MAX_SHIFT_M:
        xy = p[:2] + (xy - p[:2]) * MAX_SHIFT_M / n
    z = float(np.clip(p[2], surface - DEPTH_MAX_M, surface - DEPTH_MIN_M))
    z = max(z, table_z + TABLE_CLEAR_M)
    swept = None
    if centred and closing_axis is not None:
        swept = sweep_top(obj, xy, closing_axis, open_half_m)
        if swept is not None:
            z = max(z, swept + SWEEP_CLEAR_M)
    new = np.array([xy[0], xy[1], z])
    return new, {"found": True, "moved_xy": bool(moved or edge or centred), "to_edge": edge, "centred_on_thin_top": centred,
                 "surface_z_m": round(surface, 3), "swept_top_z_m": None if swept is None else round(swept, 3),
                 "shift_m": (new - p).round(3).tolist()}


def sweep_top(obj: np.ndarray, xy, closing_axis, open_half_m: float) -> "float | None":
    """The top of what the fingers pass over while they close on a thin object at xy (a holder's rim, a
    neighbour): points in the strip along the closing line, out to the open fingers, apart from the object's own
    top. None when nothing stands there."""
    c = np.asarray(closing_axis, float)[:2]
    if np.linalg.norm(c) < 1e-6:
        return None
    c = c / np.linalg.norm(c)
    n = np.array([-c[1], c[0]])
    d = obj[:, :2] - np.asarray(xy, float)
    along, across = d @ c, d @ n
    strip = obj[(np.abs(along) <= open_half_m + 0.01) & (np.abs(across) <= FINGER_HALF_W_M)
                & (np.linalg.norm(d, axis=1) > OWN_TOP_R_M)]
    return _top(strip[:, 2]) if len(strip) >= TOP_MIN_POINTS else None


def _top(z: np.ndarray) -> float:
    """The height TOP_FRACTION of the points reach (at least TOP_MIN_POINTS): the top, without a few stray points."""
    k = max(TOP_MIN_POINTS, int(np.ceil(TOP_FRACTION * len(z))))
    return float(np.sort(z)[-min(k, len(z))])


# ------------------------------------------------------------------------------------------------- place
PLACE_SEARCH_R_M = 0.05          # the object to place onto: looked for this far around the planned place point
PLACE_TOP_LAYER_M = 0.015        # its top: points within this of the highest there (a brick's studs and its top)
PLACE_GRID_M = 0.005             # the top's points joined on this grid: the part nearest the point is the object
PLACE_MAX_SHIFT_M = 0.05


def centre_on_top(points_base: np.ndarray, planned_xyz, table_z: float, below_z: float,
                  search_r_m: float = PLACE_SEARCH_R_M) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The place point moved over the middle of the top of the object under it, from points seen now (base frame,
    looking down from above it). Only points standing on the table and below `below_z` count. Returns (xyz, info);
    the height is kept.

    2026-12-05, X5: the fixed camera put a brick's middle 3 cm off (another piece hid part of it); bricks stacked
    there fell over beside it."""
    from scipy import ndimage
    p = np.asarray(planned_xyz, float)
    pts = points_base.reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    near = np.linalg.norm(pts[:, :2] - p[:2], axis=1) < search_r_m
    obj = pts[near & (pts[:, 2] - table_z > MIN_H_M) & (pts[:, 2] < below_z)]
    if len(obj) < MIN_POINTS:
        return p, {"found": False, "note": "nothing standing under the place point: kept"}
    top_z = float(np.percentile(obj[:, 2], 98))
    top = obj[obj[:, 2] > top_z - PLACE_TOP_LAYER_M]
    n = int(np.ceil(2 * search_r_m / PLACE_GRID_M)) + 1
    g = np.clip(np.floor((top[:, :2] - (p[:2] - search_r_m)) / PLACE_GRID_M).astype(int), 0, n - 1)
    occ = np.zeros((n, n), bool)
    occ[g[:, 0], g[:, 1]] = True
    lab, _ = ndimage.label(occ, structure=np.ones((3, 3), int))
    cells = lab[g[:, 0], g[:, 1]]
    mine = top[cells == cells[int(np.argmin(np.linalg.norm(top[:, :2] - p[:2], axis=1)))]]
    if len(mine) < MIN_POINTS // 4:
        return p, {"found": False, "note": "no top under the place point: kept"}
    c = 0.5 * (np.percentile(mine[:, :2], 5, axis=0) + np.percentile(mine[:, :2], 95, axis=0))
    shift = c - p[:2]
    d = float(np.linalg.norm(shift))
    if d > PLACE_MAX_SHIFT_M:
        shift *= PLACE_MAX_SHIFT_M / d
    span = np.percentile(mine[:, :2], 95, axis=0) - np.percentile(mine[:, :2], 5, axis=0)
    # a solid top (a block), not a ring (a bowl's rim): its own points around its middle
    solid = int((np.linalg.norm(mine[:, :2] - c, axis=1) < 0.01).sum()) >= 5
    return np.r_[p[:2] + shift, p[2]], {"found": True, "top_z_m": round(top_z, 3), "shift_m": shift.round(3).tolist(),
                                       "top_span_m": span.round(3).tolist(), "solid": solid}
