"""Reuse a calibration while the cameras and the arm have not moved. Nothing moves.

Right after a calibration, a reference of the cell is recorded next to the calibration file (`<name>.ref.npz`):
the fixed camera's depth image and its table plane, where it sees the fingertips relative to where the arm says
they are, and the table height seen through the wrist camera. Before calibrating again the same quantities are
measured and compared; when they agree, the calibration is kept.

What each comparison catches:
- fixed camera's table plane (camera frame): the camera tilted or raised/lowered;
- fixed camera's depth image: the camera turned or shifted (the pedestal, the table edge and the wall move in the
  image); objects moved on the table touch only a small part of it;
- fingertips seen by the fixed camera vs the arm's own pose: the arm or the camera moved relative to the other,
  including a turn about the vertical that leaves the table plane unchanged. This needs the gripper in the fixed
  camera's view (it is at HOME); otherwise the check is not possible and the calibration is not reused;
- table height through the wrist camera: the camera bracket moved on the flange (only a coarse check).
The arm does not have to be at the pose it had during the calibration, only in the fixed camera's view.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from spar.config import ConfigError, SparConfig
from spar.geometry import apply_T
from spar_real import handeye
from spar_real.cell import build_backend, default_calibration_path, load_calibration
from spar_real.markerless import _points_image, gripper_check

MAX_PLANE_ANGLE_DEG = 1.0
MAX_PLANE_SHIFT_M = 0.005
DEPTH_AGREE_M = 0.02          # a pixel agrees when its depth changed less than this
MIN_DEPTH_AGREEMENT = 0.85    # fraction of pixels (valid in both images) that must agree
MAX_FINGERTIP_SHIFT_MM = 8.0  # change of the fingertip offset since the calibration
MAX_WRIST_TABLE_SHIFT_M = 0.008


def reference_path(cal_path) -> Path:
    p = Path(cal_path)
    return p.with_name(p.stem + ".ref.npz")


def _side_plane(cap) -> Tuple[np.ndarray, float]:
    """Table plane in the fixed camera's frame, normal towards the camera (n . p = d, d < 0)."""
    pts = _points_image(cap).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    pts = pts[np.random.default_rng(0).choice(len(pts), min(len(pts), 20000), replace=False)]
    n, d, _ = handeye.fit_plane(pts, tol_m=0.006)
    return (-n, -d) if d > 0 else (n, d)


def _wrist_table_z(cap, T_base_camera: np.ndarray) -> float:
    """Table height in the base frame through the wrist camera (most common height, as in markerless.py)."""
    z = apply_T(T_base_camera, _points_image(cap).reshape(-1, 3))[:, 2]
    z = z[np.isfinite(z)]
    if len(z) < 1000:
        return float("nan")
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.002, 0.002))
    k = int(np.argmax(hist))
    return float(np.median(z[(z >= edges[k]) & (z < edges[k + 1])]))


def measure(backend) -> Dict[str, Any]:
    """The reference quantities, measured now with the backend's (calibrated) camera poses."""
    side = backend.mounts["side"]
    cap = side.camera.start().capture()
    F = backend.flange_T_base()
    n, d = _side_plane(cap)
    g = gripper_check(cap, side.T_parent_camera, F @ backend.T_flange_tcp)
    m = {"side_depth_m": cap.depth_m.astype(np.float32), "side_plane_n": n, "side_plane_d": d,
         "fingertip_offset_mm": np.asarray(g["offset_mm"] if g else [np.nan] * 3, float),
         "wrist_table_z_m": float("nan")}
    if "wrist" in backend.mounts:
        w = backend.mounts["wrist"]
        m["wrist_table_z_m"] = _wrist_table_z(w.camera.start().capture(), F @ w.T_parent_camera)
    return m


def compare(ref: Dict[str, Any], now: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """(unchanged, one line per check). Pure: the arrays of two `measure` results."""
    lines, ok = [], True

    def check(good: bool, text: str):
        nonlocal ok
        ok &= bool(good)
        lines.append(f"  {'ok  ' if good else 'MOVED'} {text}")

    ang = np.degrees(np.arccos(np.clip(float(np.dot(ref["side_plane_n"], now["side_plane_n"])), -1, 1)))
    shift = abs(float(ref["side_plane_d"]) - float(now["side_plane_d"]))
    check(ang <= MAX_PLANE_ANGLE_DEG and shift <= MAX_PLANE_SHIFT_M,
          f"fixed camera table plane: tilt {ang:.2f} deg, distance {1000 * shift:.1f} mm")
    a, b = ref["side_depth_m"], now["side_depth_m"]
    both = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
    agree = float((np.abs(a - b)[both] < DEPTH_AGREE_M).mean()) if both.any() else 0.0
    check(agree >= MIN_DEPTH_AGREEMENT, f"fixed camera depth image: {100 * agree:.0f}% of pixels unchanged")
    fr, fn = np.asarray(ref["fingertip_offset_mm"], float), np.asarray(now["fingertip_offset_mm"], float)
    if np.isnan(fr).any() or np.isnan(fn).any():
        check(False, "fingertips vs the arm: not checkable (gripper not in the fixed camera's view"
                     + (" now" if not np.isnan(fr).any() else " during the calibration") + "; put the arm at HOME)")
    else:
        dist = float(np.linalg.norm(fn - fr))
        check(dist <= MAX_FINGERTIP_SHIFT_MM, f"fingertips vs the arm: offset changed by {dist:.1f} mm")
    wr, wn = float(ref["wrist_table_z_m"]), float(now["wrist_table_z_m"])
    if np.isfinite(wr) and np.isfinite(wn):
        check(abs(wn - wr) <= MAX_WRIST_TABLE_SHIFT_M, f"wrist camera table height: changed by {1000 * abs(wn - wr):.1f} mm")
    else:
        lines.append("  --   wrist camera table height: not checked (table not in view)")
    return ok, lines


def record_reference(cfg: SparConfig) -> Dict[str, Any]:
    """Measure and save the reference of the calibration in `real.calibration_file`."""
    backend, cal = build_backend(cfg, calibrated=True)
    try:
        m = measure(backend)
    finally:
        backend.close()
    np.savez_compressed(reference_path(default_calibration_path(cfg)), calibration_id=cal["calibration_id"], **m)
    return m


def check_reuse(cfg: SparConfig) -> Tuple[bool, List[str]]:
    """Whether the calibration in `real.calibration_file` still holds. Nothing moves."""
    path = default_calibration_path(cfg)
    if not path.exists():
        return False, [f"no calibration at {path}"]
    ref_path = reference_path(path)
    cal_id = load_calibration(path)["calibration_id"]
    if not ref_path.exists():
        return False, [f"calibration {cal_id} has no reference recorded ({ref_path.name})"]
    ref = dict(np.load(ref_path))
    if str(ref.pop("calibration_id")) != cal_id:
        return False, [f"the reference in {ref_path.name} belongs to another calibration than {cal_id}"]
    try:
        backend, _ = build_backend(cfg, calibrated=True)
    except (ConfigError, ValueError) as e:  # cameras swapped / serials changed / implausible bias
        return False, [f"calibration {cal_id} does not fit the cell: {e}"]
    try:
        now = measure(backend)
    finally:
        backend.close()
    ok, lines = compare(ref, now)
    return ok, [f"calibration {cal_id}: comparing the cell with the moment of calibration"] + lines

