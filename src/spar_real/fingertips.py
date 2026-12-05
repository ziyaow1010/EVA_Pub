"""Where the fixed camera sees the closed fingertips against where the arm says its TCP is, at HOME and at a few
points above the table (moves; asks first unless --yes):

    python -m spar_real.fingertips --config configs/experiments/tm004_x5_open_onepass_claude_code.yaml

The check behind `calibrate --side-only`'s single fingertip line, over the workspace. It tells whether grasps
planned from the cameras land where planned:
- an offset that is the same everywhere: the cameras and the arm's reported frame differ by a translation;
- one that changes from point to point: the arm's kinematics, or the camera's pose, are off by more than that.

The fixed camera sees only the fingers' near face, so the offset along its viewing direction carries about half the
closed fingers' thickness (2.5 cm on the X5's AG-160-95). Across the view, the offset is exact.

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
from spar_real.cell import build_backend, real_section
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
            "spread_mm": seen.std(0).round(1).tolist(), "max_mm": float(np.linalg.norm(seen, axis=1).max())}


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
    a = ap.parse_args(argv)
    ask = (lambda q: True) if a.yes else (lambda q: input(f"{q} [y/N] ").strip().lower() in ("y", "yes"))
    run(SparConfig.from_yaml(a.config), ask, out_dir=a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
