"""Calibrate the fixed camera with the robot itself as the target: `spar-real calibrate --robot`.

Nothing has to be put on the table. The arm carries its closed fingertips (or, better, a small white object held
between them: thin dark fingers in front of a dark background have no depth at a metre) through a few points above the table
(a 3x3 grid around where it starts, at its height); the fixed camera sees them at each point. Then:

    table plane in the fixed camera   -> the camera's height above the table and two of its rotations
    fingertips seen vs where the arm says they are (>= 4 points)
                                       -> the remaining rotation about the vertical, x, y and z

The fingertips are found without knowing the camera pose: they are what moves between the captures (a pixel's
median depth over all captures is the static scene), and of the moving points, the lowest ones above the table
are the fingertip ends. The residual of the fit says how well the points agree; a rejected or poor fit writes
nothing.
"""
from __future__ import annotations

import itertools
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from spar.geometry import make_T
from spar_real import handeye
from spar_real.cell import build_backend, default_calibration_path, real_section, resolve_path, save_calibration
from spar_real.markerless import _apply_2d, _points_image, _rigid_2d, gripper_check

GRID_M = 0.05              # the fingertips visit a 3x3 grid of this spacing around the start
MOVED_M = 0.03             # a pixel this much nearer than its median depth over all captures: something moved there
TIP_LAYER_M = 0.012        # the fingertip ends: moving points within this of the lowest moving points
MIN_ABOVE_TABLE_M = 0.015  # moving points below this are noise on the table
MAX_RANGE_M = 1.8          # moving points farther than this are people walking behind the cell
MIN_TIP_POINTS = 15
HELD_MIN_M, HELD_MAX_M = 0.003, 0.08  # a gap between these at the start: an object is held (kept closed)
MAX_CANDIDATES = 5         # moving things kept per capture (the lowest ones)
AGREE_M = 0.03             # candidates this close (across) to where the fit puts the fingertips are on the gripper
MAX_RMS_MM = 15.0          # a worse fit is not written
SPEED_MM_S = 100.0


def table_frame(Ps: np.ndarray) -> Tuple[np.ndarray, float]:
    """Rotation camera -> table-aligned frame (table normal to +z) and the table's height d in that frame."""
    flat = Ps.reshape(-1, 3)
    flat = flat[np.isfinite(flat).all(1)]
    sample = flat[np.random.default_rng(0).choice(len(flat), min(len(flat), 20000), replace=False)]
    n, d, _ = handeye.fit_plane(sample, tol_m=0.006)
    if d > 0:
        n, d = -n, -d
    R0 = Rotation.align_vectors([[0.0, 0.0, 1.0]], [n])[0].as_matrix()
    return R0, float(d)


def candidates(points: List[np.ndarray], R0: np.ndarray, d: float) -> List[List[np.ndarray]]:
    """For each capture (camera-frame point image HxWx3), the moving things in it (connected regions nearer than
    the pixel's median depth over all captures), each as the centre of its lowest points, in the table-aligned
    frame. The arm is among them; so are people walking past."""
    depth = np.stack([p[..., 2] for p in points])
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(np.isfinite(depth), depth, np.nan), axis=0)
    # no depth there in most captures (a dark screen behind the gripper): anything measured there is in front
    med = np.where(np.isfinite(med), med, np.inf)
    out: List[List[np.ndarray]] = []
    for p in points:
        z = p[..., 2]
        with np.errstate(invalid="ignore"):
            moved = np.isfinite(z) & (z < med - MOVED_M) & (z < MAX_RANGE_M)
        moved = ndimage.binary_opening(moved, iterations=1)  # specks of depth noise
        lab, n = ndimage.label(moved, structure=np.ones((3, 3)))
        found = []
        for i in range(1, n + 1):
            q = p[lab == i] @ R0.T
            q = q[q[:, 2] > d + MIN_ABOVE_TABLE_M]
            if len(q) < MIN_TIP_POINTS:
                continue
            found.append(q.mean(0))  # a held object's centre is the fingertips' centre
        found.sort(key=lambda c: c[2])
        out.append(found[:MAX_CANDIDATES])
    return out


def pick(cands: List[List[np.ndarray]], tcp: List[np.ndarray]) -> Tuple[List[Optional[np.ndarray]], float]:
    """One candidate per capture, the ones that move the way the arm moved: every pair of candidates from two
    captures whose distance matches the arm's proposes a fit; the fit that most captures agree with (a candidate
    within AGREE_M of where it puts the fingertips) wins. Parts of the gripper above the fingertips move the same
    way, so of the agreeing candidates the lowest is taken. Returns (choice per capture or None, rms in m)."""
    n = len(cands)
    best: Tuple[int, float, List[Optional[np.ndarray]]] = (0, float("inf"), [None] * n)
    for i, j in itertools.combinations(range(n), 2):
        dij = np.linalg.norm(tcp[i][:2] - tcp[j][:2])
        for a in cands[i]:
            for b in cands[j]:
                if abs(np.linalg.norm(a[:2] - b[:2]) - dij) > AGREE_M:
                    continue
                ang, t, z_off, _ = solve([a, b], [tcp[i], tcp[j]])
                choice: List[Optional[np.ndarray]] = [None] * n
                for k in range(n):
                    agree = [c for c in cands[k]
                             if np.linalg.norm(_apply_2d(ang, t, c[None, :2])[0] - tcp[k][:2]) < AGREE_M
                             and abs(c[2] + z_off - tcp[k][2]) < 2 * AGREE_M]
                    choice[k] = min(agree, key=lambda c: c[2]) if agree else None
                idx = [k for k in range(n) if choice[k] is not None]
                if len(idx) < 2:
                    continue
                _, _, _, res = solve([choice[k] for k in idx], [tcp[k] for k in idx])
                rms = float(np.sqrt(np.mean(res ** 2)))
                if (len(idx), -rms) > (best[0], -best[1]):
                    best = (len(idx), rms, choice)
    if best[0] < 4:
        return best[2], float("inf")
    return best[2], best[1]


def solve(seen: List[np.ndarray], tcp: List[np.ndarray]) -> Tuple[float, np.ndarray, float, np.ndarray]:
    """Planar rotation, xy translation and z offset with tcp ~ (Rz(ang) seen_xy + t, seen_z + z_off).
    Returns (ang, t, z_off, residuals in m)."""
    A, B = np.array([s[:2] for s in seen]), np.array([c[:2] for c in tcp])
    ang, t = _rigid_2d(A, B)
    z_off = float(np.median([c[2] - s[2] for s, c in zip(seen, tcp)]))
    pred = np.c_[_apply_2d(ang, t, A), np.array([s[2] for s in seen]) + z_off]
    return ang, t, z_off, np.linalg.norm(pred - np.array(tcp), axis=1)


def target_points(T_start: np.ndarray) -> List[np.ndarray]:
    """TCP poses: a 3x3 grid of GRID_M spacing around the start, all at the start's height (a lifted gripper
    can end up in front of something the camera has no depth for); orientation kept; the start is first."""
    out = []
    for dx, dy in [(0, 0), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1)]:
        T = T_start.copy()
        T[:3, 3] = T_start[:3, 3] + [dx * GRID_M, dy * GRID_M, 0.0]
        out.append(T)
    return out


def run_robot_target(cfg, confirm: Callable[[str], bool], out_path=None, say: Callable[[str], None] = print
                     ) -> Dict[str, Any]:
    backend, _ = build_backend(cfg, calibrated=False)
    try:
        side = backend.mounts["side"].camera.start()
        T_start = backend.tcp_T_base()
        targets = target_points(T_start)
        bad = [i for i, T in enumerate(targets) if not backend._in_workspace(T)]
        if bad:
            raise RuntimeError(f"points {bad} of the square are outside the workspace; start nearer the table centre")
        p = T_start[:3, 3]
        if not confirm(f"The arm will close the gripper (unless it holds something) and move the fingertips through {len(targets)} points: a "
                       f"3x3 grid of {100 * GRID_M:.0f} cm around ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) m at that "
                       f"height, at {SPEED_MM_S:.0f} mm/s, then return and open. "
                       f"Keep people out of the fixed camera's view. Go?"):
            raise RuntimeError("not confirmed; nothing moved")
        backend.P.linear_speed_mm_s = SPEED_MM_S
        backend.enable_motion()
        w0 = backend.gripper_width_m()
        holding = HELD_MIN_M < w0 < HELD_MAX_M  # something is held between the fingers: keep it, the camera sees it
        if not holding:
            backend.actuate_gripper(True, 30)
        points, tcp = [], []
        for i, T in enumerate(targets):
            ok, _ = backend.servo_to(T, 0.003, 0.02, 400, False)
            if backend.fault:
                raise RuntimeError(f"stopped: {backend.fault}")
            if not ok:
                say(f"point {i + 1}: not reached, skipped")
                continue
            cap = side.capture()
            points.append(_points_image(cap))
            T_last = backend.tcp_T_base()
            tcp.append(T_last[:3, 3].copy())
            last = cap
        backend.servo_to(T_start, 0.003, 0.02, 400, False)
        if not holding:
            backend.actuate_gripper(False, 30)
        R0, d = table_frame(points[0])
        cands = candidates(points, R0, d)
        np.savez_compressed(resolve_path(out_path or default_calibration_path(cfg)).with_suffix(".robot_target.npz"),
                            points=np.stack(points).astype(np.float32), tcp=np.array(tcp))
        seen, _ = pick(cands, tcp)
        pairs = [(s, c) for s, c in zip(seen, tcp) if s is not None]
        say(f"fingertips found in {len(pairs)} of {len(points)} captures")
        if len(pairs) < 4:
            raise RuntimeError("the fixed camera saw the fingertips in fewer than 4 points; the gripper must be in "
                               "its view at the start; nothing written")
        ang, t, z_off, res = solve([s for s, _ in pairs], [c for _, c in pairs])
        rms = float(1000 * np.sqrt(np.mean(res ** 2)))
        say(f"fit: residuals {np.round(1000 * res, 1).tolist()} mm, rms {rms:.1f} mm")
        if rms > MAX_RMS_MM:
            raise RuntimeError(f"rms {rms:.1f} mm > {MAX_RMS_MM:.0f} mm: the points disagree; nothing written")
        T = make_T(Rotation.from_euler("z", ang).as_matrix() @ R0, [t[0], t[1], z_off])
        table_z = d + z_off
        g = gripper_check(last, T, T_last)
        st = {"method": "robot_target", "points": len(pairs), "residuals_mm": np.round(1000 * res, 1).tolist(),
              "rms_mm": round(rms, 1), "table_z_m": table_z, "camera_height_above_table_m": float(-d),
              "gripper_check": g}
        cams = {"side": {"serial": side.serial, "parent": "base", "T_parent_camera": T, "depth_bias_m": 0.0,
                         "stats": st}}
        if "wrist" in backend.mounts:
            m = backend.mounts["wrist"]
            cams["wrist"] = {"serial": m.camera.serial, "parent": "flange", "T_parent_camera": m.T_parent_camera,
                             "depth_bias_m": 0.0, "stats": {"method": "nominal bracket pose from the cell config"}}
        doc = save_calibration(out_path or default_calibration_path(cfg), cams,
                               {"method": "robot_target", "table": {"z_m": table_z},
                                "arm_ip": real_section(cfg)["arm"]["ip"]})
    finally:
        backend.close()
    say(f"  T_base_camera xyz {np.round(T[:3, 3], 4).tolist()} m, looking along {np.round(T[:3, 2], 3).tolist()}; "
        f"table at z = {1000 * table_z:+.1f} mm")
    say(f"calibration {doc['calibration_id']} written (robot target: rms {rms:.1f} mm)")
    return doc
