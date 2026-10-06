"""Camera poses without a printed board, without moving the arm.

The wrist camera sits on a bracket whose drawing gives its pose on the flange (`prior_xyz_m` / `prior_rpy_rad` in
the cell config), so what it sees is already in the robot base frame. The fixed camera is then located by
looking at the same table with both cameras:

1. the table plane seen by the fixed camera gives its height above the table and two of its three rotations;
2. the objects standing on the table, seen by both cameras, give the remaining rotation about the vertical and
   the horizontal position: the centres of their horizontal extents are matched by their layout (any objects,
   no colours or models) and fitted by least squares. The object points themselves are not aligned: the two
   cameras see different sides of each object, and aligning them pulled the result about 1 cm towards the fixed
   camera when tried on the cell (measured with the fingertip check below).

Needs at least three objects on the table that both cameras see, not in a straight evenly spaced row. Expect
about a centimetre for the fixed camera; that is enough when the grasp is confirmed from above by the wrist
camera (`agent.active_perception.mode: always`). The printed-board procedure in `calibrate.py` is the accurate one.
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from spar.config import SparConfig
from spar.geometry import apply_T, invert_T, make_T, project
from spar_real import handeye
from spar_real.cell import build_backend, default_calibration_path, prior_T, real_section, save_calibration

MIN_HEIGHT_M, MAX_HEIGHT_M = 0.012, 0.25  # what counts as an object standing on the table
MIN_OBJECT_PX = 150
DEPTH_EDGE_M = 0.015  # same cut as spar.perception.scene
MATCH_DIST_M, MATCH_HEIGHT_M = 0.035, 0.02


def _points_image(cap) -> np.ndarray:
    K = cap.K
    vv, uu = np.mgrid[0:K.height, 0:K.width]
    z = np.where(cap.valid, cap.depth_m, np.nan)
    return np.stack([(uu - K.cx) / K.fx * z, (vv - K.cy) / K.fy * z, z], -1)


def _objects(height: np.ndarray, pts: np.ndarray, depth_m: np.ndarray, drop_border: bool) -> List[Dict[str, Any]]:
    """Connected regions standing on the table: their points, the centre of their upper part, their height.
    Regions are cut along depth discontinuities, so one object in front of another stays separate."""
    above = (np.nan_to_num(height, nan=-1.0) > MIN_HEIGHT_M) & (np.nan_to_num(height, nan=9.0) < MAX_HEIGHT_M)
    z = np.nan_to_num(depth_m, nan=0.0)
    smooth = ndimage.maximum_filter(z, size=3) - ndimage.minimum_filter(z, size=3) < DEPTH_EDGE_M
    lab, n = ndimage.label(ndimage.binary_opening(above & smooth, iterations=1))
    out = []
    for i in range(1, n + 1):
        m = lab == i
        if m.sum() < MIN_OBJECT_PX:
            continue
        if drop_border and (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()):
            continue  # cut by the image edge: its centre is not the object's centre
        p, h = pts[m], height[m]
        top = p[h > np.percentile(h, 60)]
        out.append({"points": p, "centre": top.mean(0), "height": float(np.percentile(h, 98)), "pixels": int(m.sum())})
    return out


def _rigid_2d(A: np.ndarray, B: np.ndarray) -> Tuple[float, np.ndarray]:
    """Rotation angle and translation with B ~ Rz(angle) A + t (2D least squares)."""
    Ac, Bc = A - A.mean(0), B - B.mean(0)
    ang = float(np.arctan2((Ac[:, 0] * Bc[:, 1] - Ac[:, 1] * Bc[:, 0]).sum(), (Ac * Bc).sum()))
    c, s = np.cos(ang), np.sin(ang)
    return ang, B.mean(0) - np.array([[c, -s], [s, c]]) @ A.mean(0)


def _apply_2d(ang: float, t: np.ndarray, A: np.ndarray) -> np.ndarray:
    c, s = np.cos(ang), np.sin(ang)
    return A @ np.array([[c, -s], [s, c]]).T + t


def match_layouts(side: List[Dict], wrist: List[Dict]) -> Tuple[List[Tuple[int, int]], float, np.ndarray]:
    """Pairs (side index, wrist index) of the same objects, found from their arrangement on the table: every
    pair of pairs proposes a planar motion; the one that brings most objects onto a partner of the same height
    wins. Returns (pairs, angle, translation)."""
    A = np.array([o["centre"][:2] for o in side])
    B = np.array([o["centre"][:2] for o in wrist])
    hA, hB = np.array([o["height"] for o in side]), np.array([o["height"] for o in wrist])
    best: Tuple[int, float, List[Tuple[int, int]]] = (0, np.inf, [])
    for (a1, a2), (b1, b2) in itertools.product(itertools.permutations(range(len(A)), 2),
                                                itertools.combinations(range(len(B)), 2)):
        if abs(np.linalg.norm(A[a1] - A[a2]) - np.linalg.norm(B[b1] - B[b2])) > MATCH_DIST_M:
            continue
        ang, t = _rigid_2d(A[[a1, a2]], B[[b1, b2]])
        D = np.linalg.norm(_apply_2d(ang, t, A)[:, None] - B[None], axis=2)
        pairs, used, cost = [], set(), 0.0
        for i in np.argsort(D.min(1)):
            j = int(np.argmin(D[i]))
            if D[i, j] < MATCH_DIST_M and j not in used and abs(hA[i] - hB[j]) < MATCH_HEIGHT_M:
                pairs.append((int(i), j))
                used.add(j)
                cost += D[i, j]
        if (len(pairs), -cost) > (best[0], -best[1]):
            best = (len(pairs), cost, pairs)
    pairs = best[2]
    if len(pairs) < 3:
        raise RuntimeError(f"only {len(pairs)} objects could be matched between the two cameras (the fixed camera "
                           f"sees {len(side)}, the wrist camera {len(wrist)}); put at least three separate objects "
                           f"on the table under the wrist camera, in view of both")
    ang, t = _rigid_2d(A[[i for i, _ in pairs]], B[[j for _, j in pairs]])
    return pairs, ang, t


def _icp_planar(src: np.ndarray, dst: np.ndarray, ang: float, t: np.ndarray, iters: int = 25, keep: float = 0.6
                ) -> Tuple[float, np.ndarray, float]:
    """Refine a planar motion so that `src` points land on `dst` points (closest `keep` fraction of pairs)."""
    tree = cKDTree(dst)
    rms = np.inf
    for _ in range(iters):
        d, idx = tree.query(np.c_[_apply_2d(ang, t, src[:, :2]), src[:, 2]])
        sel = d <= np.quantile(d, keep)
        ang, t = _rigid_2d(src[sel, :2], dst[idx[sel], :2])
        new = float(np.sqrt(np.mean(d[sel] ** 2)))
        if abs(rms - new) < 1e-6:
            break
        rms = new
    return ang, t, rms


def locate_fixed_camera(side_cap, wrist_cap, T_base_wrist: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """T_base_camera of the fixed camera from one capture of each camera of the same table."""
    # wrist view, already in the base frame
    Pw = apply_T(T_base_wrist, _points_image(wrist_cap).reshape(-1, 3)).reshape(wrist_cap.depth_m.shape + (3,))
    zw = Pw[..., 2][np.isfinite(Pw[..., 2])]
    hist, edges = np.histogram(zw, bins=np.arange(zw.min(), zw.max() + 0.002, 0.002))
    k = int(np.argmax(hist))
    table_z = float(np.median(zw[(zw >= edges[k]) & (zw < edges[k + 1])]))
    wrist = _objects(Pw[..., 2] - table_z, Pw, wrist_cap.depth_m, drop_border=True)
    # fixed camera: its own table plane, with the normal pointing up (towards the camera)
    Ps = _points_image(side_cap)
    flat = Ps.reshape(-1, 3)
    flat = flat[np.isfinite(flat).all(1)]
    n, d, _ = handeye.fit_plane(flat[np.random.default_rng(0).choice(len(flat), min(len(flat), 20000), replace=False)],
                                tol_m=0.006)
    if d > 0:
        n, d = -n, -d
    R0 = Rotation.align_vectors([[0.0, 0.0, 1.0]], [n])[0].as_matrix()  # camera frame -> table-aligned frame
    Pl = (Ps.reshape(-1, 3) @ R0.T).reshape(Ps.shape)
    Pl[..., 2] += table_z - d  # table points now have base z
    side = _objects(Pl[..., 2] - table_z, Pl, side_cap.depth_m, drop_border=False)
    if len(wrist) < 3:
        raise RuntimeError(f"the wrist camera sees {len(wrist)} whole objects on the table; it needs at least three")
    pairs, ang, t = match_layouts(side, wrist)
    centre_res = np.linalg.norm(_apply_2d(ang, t, np.array([side[i]["centre"][:2] for i, _ in pairs]))
                                - np.array([wrist[j]["centre"][:2] for _, j in pairs]), axis=1)
    src = np.concatenate([side[i]["points"] for i, _ in pairs])
    dst = np.concatenate([wrist[j]["points"] for _, j in pairs])
    ang, t, _ = _icp_planar(src, dst, ang, t)
    Rz = Rotation.from_euler("z", ang).as_matrix()
    T = make_T(Rz @ R0, [t[0], t[1], table_z - d])
    stats = {"method": "markerless", "objects_fixed": len(side), "objects_wrist": len(wrist), "matched": len(pairs),
             "centre_residual_mm": (1000 * centre_res).round(1).tolist(),
             "table_z_m": table_z, "camera_height_above_table_m": float(-d)}
    return T, stats


def gripper_check(side_cap, T_base_side: np.ndarray, T_base_tcp: np.ndarray, radius_m: float = 0.09
                  ) -> Optional[Dict[str, Any]]:
    """Independent check with the robot itself: where the fixed camera sees the fingertips against where the
    arm says they are. Returns the offset (seen - expected) in mm, or None when the gripper is not in view."""
    P = apply_T(T_base_side, _points_image(side_cap).reshape(-1, 3))
    P = P[np.isfinite(P).all(1)]
    tcp, axis = T_base_tcp[:3, 3], T_base_tcp[:3, 2]
    rel = P - tcp
    along = rel @ axis
    near = (np.linalg.norm(rel - along[:, None] * axis, axis=1) < radius_m) & (along > -0.06) & (along < 0.03)
    if near.sum() < 30:
        return None
    tip = np.percentile(along[near], 98)  # the furthest points along the tool axis are the fingertip ends
    ends = rel[near][along[near] > tip - 0.012]
    lateral = ends - (ends @ axis)[:, None] * axis
    # the camera sees the near faces of the two fingers; their midpoint across the closing axis is the TCP
    y = lateral @ T_base_tcp[:3, 1]
    mid = lateral[y > 0].mean(0) / 2 + lateral[y <= 0].mean(0) / 2 if (y > 0).any() and (y <= 0).any() \
        else lateral.mean(0)
    off = mid + tip * axis
    return {"offset_mm": (1000 * off).round(1).tolist(), "distance_mm": float(1000 * np.linalg.norm(off)),
            "points": int(near.sum())}


def run_markerless(cfg: SparConfig, out_path=None, say: Callable[[str], None] = print) -> Dict[str, Any]:
    """Write a calibration file from the bracket's nominal pose and the two cameras' current views. Nothing moves."""
    specs = real_section(cfg)["cameras"]
    if "wrist" not in specs or prior_T(specs["wrist"]) is None:
        raise RuntimeError("the markerless calibration needs real.cameras.wrist with prior_xyz_m / prior_rpy_rad")
    backend, _ = build_backend(cfg, calibrated=False)
    try:
        X = backend.mounts["wrist"].T_parent_camera
        F = backend.flange_T_base()
        wrist_cam, side_cam = backend.mounts["wrist"].camera.start(), backend.mounts["side"].camera.start()
        wrist_cap, side_cap = wrist_cam.capture(), side_cam.capture()
        T, st = locate_fixed_camera(side_cap, wrist_cap, F @ X)
        st["gripper_check"] = gripper_check(side_cap, T, F @ backend.T_flange_tcp)
        tcp_px = project(apply_T(invert_T(T), (F @ backend.T_flange_tcp)[:3, 3][None]), side_cap.K)[0]
        st["tcp_pixel"] = tcp_px.round(1).tolist()
        cams = {"wrist": {"serial": wrist_cam.serial, "parent": "flange", "T_parent_camera": X, "depth_bias_m": 0.0,
                          "stats": {"method": "nominal bracket pose from the cell config"}},
                "side": {"serial": side_cam.serial, "parent": "base", "T_parent_camera": T, "depth_bias_m": 0.0,
                         "stats": st}}
        doc = save_calibration(out_path or default_calibration_path(cfg), cams,
                               {"method": "markerless", "table": {"z_m": st["table_z_m"]},
                                "arm_ip": real_section(cfg)["arm"]["ip"]})
    finally:
        backend.close()
    say(f"wrist camera: nominal bracket pose, xyz {np.round(X[:3, 3], 4).tolist()} m on the flange")
    say(f"fixed camera: {st['matched']} objects matched (it sees {st['objects_fixed']}, the wrist camera "
        f"{st['objects_wrist']}); centre residuals {st['centre_residual_mm']} mm")
    say(f"  T_base_camera xyz {np.round(T[:3, 3], 4).tolist()} m, looking along {np.round(T[:3, 2], 3).tolist()}; "
        f"table at z = {1000 * st['table_z_m']:+.1f} mm")
    g = st["gripper_check"]
    if g:
        say(f"check against the robot: the fixed camera sees the fingertips {g['distance_mm']:.0f} mm from where "
            f"the arm says they are (offset {g['offset_mm']} mm in x, y, z)")
        if g["distance_mm"] > 25:
            say("WARNING: that is more than 25 mm; look at `spar-real snapshot` before moving the arm")
    else:
        say("check against the robot: the gripper is not in the fixed camera's view")
    say(f"calibration {doc['calibration_id']} written (markerless: about 1 cm for the fixed camera)")
    return doc
