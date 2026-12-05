"""Where the fixed camera sees the closed fingertips against where the arm says its TCP is, at HOME and at a few
points above the table (moves; asks first unless --yes):

    python -m spar_real.fingertips --config configs/experiments/tm004_x5_open_onepass_claude_code.yaml

The check behind `calibrate --side-only`'s single fingertip line, over the workspace. It tells whether grasps
planned from the cameras land where planned:
- an offset that is the same everywhere: the cameras and the arm's reported frame differ by a translation;
- one that changes from point to point: the arm's kinematics, or the camera's pose, are off by more than that.

The fixed camera sees only the fingers' near face, so the offset along its viewing direction carries about half the
closed fingers' thickness (2.5 cm on the X5's AG-160-95). Across the view, the offset is exact.

`--apply` registers the fixed camera to the arm's TCP with it (the robot as the calibration target): the fixed
camera is shifted by the median offset's horizontal part across its view, so that what it sees is where the arm
reaches. The X5 needs this: its reported pose is off by about 2.5 cm against the cameras in the tool-down poses of
grasping, and not consistently across tilted poses (the full board calibration's views disagreed by 16.5 px rms on
2026-12-05), so no hand-eye calibration absorbs it.

2026-12-05, X5 lab: x +23..+28 mm at HOME and at four points (x5_cell/calibration/runbook.md, section 6).
The gripper closes at HOME, the TCP keeps HOME's orientation through the points, the arm returns to HOME by joints,
and the gripper opens.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from spar.config import SparConfig, resolve_path
from spar_real.cell import build_backend, default_calibration_path, load_calibration, real_section, save_calibration
from spar_real.markerless import gripper_check

# TCP positions (base frame, m) above the X5 lab table (z -0.245): in front of the base, nothing lower than 4 cm
POINTS_M: List[Tuple[float, float, float]] = [(0.30, 0.00, -0.15), (0.30, 0.15, -0.15), (0.30, -0.15, -0.15),
                                              (0.42, 0.00, -0.15), (0.30, 0.00, -0.20)]
AT_HOME_DEG = 0.5


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean and spread of the offsets (mm, base frame) over the points where the fingertips were seen."""
    seen = np.array([r["offset_mm"] for r in rows if r.get("offset_mm") is not None], float)
    if len(seen) == 0:
        return {"points": 0}
    return {"points": int(len(seen)), "mean_mm": seen.mean(0).round(1).tolist(),
            "median_mm": np.median(seen, axis=0).round(1).tolist(),
            "spread_mm": seen.std(0).round(1).tolist(), "max_mm": float(np.linalg.norm(seen, axis=1).max())}


MIN_POINTS_TO_APPLY = 3


def across_view_shift(rows: Sequence[Dict[str, Any]], T_base_side: np.ndarray) -> np.ndarray:
    """The median offset's part that is horizontal and across the fixed camera's view (m, base frame): the part
    the camera measures from where things are in its image, not from their depth."""
    s = summarize(rows)
    if s["points"] < MIN_POINTS_TO_APPLY:
        raise RuntimeError(f"the fingertips were seen at {s['points']} points; at least {MIN_POINTS_TO_APPLY} needed")
    h = np.asarray(T_base_side, float)[:3, 0].copy()
    h[2] = 0.0
    h /= np.linalg.norm(h)
    return float(np.asarray(s["median_mm"]) / 1000.0 @ h) * h


def register(cfg: SparConfig, rows: Sequence[Dict[str, Any]], say: Callable[[str], None] = print) -> Dict[str, Any]:
    """Shift the fixed camera in the calibration file so that it sees the fingertips where the arm puts its TCP
    (across its view). The previous file is kept next to it. Nothing moves."""
    import shutil
    path = default_calibration_path(cfg)
    cal = load_calibration(path)
    side = dict(cal["cameras"]["side"])
    T = np.asarray(side["T_parent_camera"], float)
    shift = across_view_shift(rows, T)
    T_new = T.copy()
    T_new[:3, 3] -= shift
    side["T_parent_camera"] = T_new
    before = (side.get("stats") or {}).get("registered_to_arm") or {}
    total = np.asarray(before.get("total_shift_mm", before.get("shift_mm", [0.0, 0.0, 0.0])), float) - 1000 * shift
    side["stats"] = dict(side.get("stats") or {}, registered_to_arm={
        "shift_mm": (-1000 * shift).round(1).tolist(), "total_shift_mm": total.round(1).tolist(),
        "from_calibration": cal["calibration_id"],
        "points": [{"point": r.get("point"), "offset_mm": r.get("offset_mm")} for r in rows],
        "method": "fingertips seen by the fixed camera vs the arm's TCP (spar_real.fingertips --apply)"})
    shutil.copy(path, path.with_name(f"{path.stem}_{cal['calibration_id']}{path.suffix}"))
    extra = {k: v for k, v in cal.items() if k not in ("calibration_id", "created", "cameras")}
    extra["method"] = f"{cal.get('method', '')}; fixed camera registered to the arm's TCP".lstrip("; ")
    doc = save_calibration(path, {**cal["cameras"], "side": side}, extra)
    say(f"fixed camera moved by {np.round(-1000 * shift, 1).tolist()} mm (base frame): calibration "
        f"{doc['calibration_id']} written to {path}; the previous one kept as {cal['calibration_id']}")
    return doc


def run(cfg: SparConfig, confirm: Callable[[str], bool], say: Callable[[str], None] = print,
        points: Sequence[Tuple[float, float, float]] = POINTS_M, out_dir: Optional[str] = None) -> Dict[str, Any]:
    real = real_section(cfg)
    if not real.get("home"):
        raise ValueError("needs real.home (joints_deg): the check starts and ends at HOME")
    home = np.radians(real["home"]["joints_deg"])
    plan = ", ".join(f"({x:.2f}, {y:+.2f}, {z:+.2f})" for x, y, z in points)
    if not confirm(f"At HOME: close the gripper, move the TCP (HOME's orientation) through {plan} m, the fixed camera "
                   f"capturing at each, back to HOME by joints, open the gripper?"):
        raise RuntimeError("cancelled by the operator")
    backend, _ = build_backend(cfg, calibrated=True)
    m = backend.mounts["side"]
    side = m.camera.start()
    arm = backend.arm
    out = resolve_path(out_dir) if out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    try:
        q = np.array(arm.get_servo_angle()[1][:len(home)])  # radians on both drivers
        if np.degrees(np.abs(q - home)).max() > AT_HOME_DEG:
            raise RuntimeError("the arm is not at HOME: bring it there first")
        backend.enable_motion()
        R = backend.tcp_T_base()[:3, :3].copy()

        def look(tag: str) -> None:
            c = side.capture_native()
            cap = SimpleNamespace(depth_m=c.depth_m - m.depth_bias_m, valid=c.valid, K=c.K_native)
            T_tcp = backend.tcp_T_base()
            g = gripper_check(cap, m.T_parent_camera, T_tcp)
            rows.append({"point": tag, "tcp_m": T_tcp[:3, 3].round(4).tolist(),
                         "offset_mm": g["offset_mm"] if g else None, "points": g["points"] if g else 0})
            say(f"{tag:>5}: TCP {np.round(T_tcp[:3, 3], 3).tolist()} m, fingertips seen - arm "
                f"{g['offset_mm'] if g else 'not in view'} mm")
            if out:
                np.savez_compressed(out / f"fingertips_{tag}.npz", rgb=c.rgb_native, depth=c.depth_m, valid=c.valid,
                                    T_base_tcp=T_tcp, T_base_side=m.T_parent_camera)

        backend.actuate_gripper(True, 100)
        time.sleep(1.0)
        look("HOME")
        for i, (x, y, z) in enumerate(points):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, [x, y, z]
            ok, _ = backend.servo_to(T, 0.005, 0.05, 3000, True)
            if not ok:
                say(f"point {i + 1} not reached: stopped where the arm is")
                break
            time.sleep(0.8)
            look(f"P{i + 1}")
        else:
            arm.set_servo_angle(angle=home.tolist(), speed=0.8, is_radian=True, wait=True)
            backend.actuate_gripper(False, 100)
    finally:
        side.stop()
        backend.close()
    s = summarize(rows)
    if s["points"]:
        say(f"over {s['points']} points: mean {s['mean_mm']} mm, spread {s['spread_mm']} mm (x, y, z, base frame)")
    return {"rows": rows, "summary": s}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="keep the captures here")
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    ap.add_argument("--apply", action="store_true",
                    help="register the fixed camera to the arm's TCP with the result (writes the calibration file)")
    a = ap.parse_args(argv)
    ask = (lambda q: True) if a.yes else (lambda q: input(f"{q} [y/N] ").strip().lower() in ("y", "yes"))
    cfg = SparConfig.from_yaml(a.config)
    res = run(cfg, ask, out_dir=a.out)
    if a.apply:
        register(cfg, res["rows"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
