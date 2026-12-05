"""Calibration procedure for the cell: move the wrist camera around a printed board, solve both camera poses,
measure the depth bias of each camera, and write the calibration file. The mathematics is in `handeye.py`.

The operator's part: print the board (`spar-real board`), lay it flat on the table where the robot works, in view
of the fixed camera, and bring the wrist camera above it (hand-guide the arm or jog it in UFACTORY Studio) so that
it looks down at the sheet from roughly 35-45 cm. The rest is automatic and takes about two minutes.
"""
from __future__ import annotations

import logging
import shutil
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from spar.backends.xarm import T_to_pose_mm, XArmBackend
from spar.config import SparConfig, resolve_path
from spar.geometry import apply_T, backproject, invert_T, make_T
from spar.types import CameraIntrinsics
from spar_real import handeye
from spar_real.board import MarkerBoard, average_detections
from spar_real.cell import (_plain, build_backend, default_calibration_path, load_calibration, prior_T,
                            real_section, save_calibration)

log = logging.getLogger("spar_real.calibrate")

# (tilt from the vertical, azimuth of the tilt, roll about the optical axis) in degrees, and radius scale.
# The first views are small motions that keep the board in the image even if the nominal camera pose is a few
# centimetres off; the solution from them places the wider views.
VIEW_SPECS: List[Tuple[float, float, float, float]] = [
    (0, 0, 20, 1.0), (0, 0, -20, 1.0), (12, 0, 0, 1.0), (12, 90, 0, 1.0), (12, 180, 0, 1.0), (12, 270, 0, 1.0),
    (22, 45, 12, 1.0), (22, 135, -12, 1.0), (22, 225, 12, 1.0), (22, 315, -12, 1.0),
    (30, 0, 0, 0.9), (30, 90, 0, 0.9), (30, 180, 0, 0.9), (30, 270, 0, 0.9), (0, 0, 0, 1.15),
]
PRINT_AT_SIZE_TOL = 0.015  # a sheet measured this close to its nominal size was printed at 100 %: keep the nominal
MAX_LEVEL_DEG = 3.0        # the image pose's tilt is corrected by the depth plane only when they agree this well
REF_SHIFT_MM, REF_TURN_DEG = 5.0, 1.0  # the board this close to its reference place: the cell is as it was
ELSEWHERE_MM, ELSEWHERE_DEG = 30.0, 5.0  # farther: the sheet was laid somewhere else, nothing to compare
REFINE_AFTER = 6  # views after which the nominal camera pose is replaced by the measured one
MIN_MARKERS = 2
FINGER_CLEARANCE_M = 0.12  # fingertips stay at least this far above the board
SETTLE_FRAMES = 3


def view_camera_pose(centre: np.ndarray, up: np.ndarray, T_base_cam0: np.ndarray, radius: float, tilt_deg: float,
                     azimuth_deg: float, roll_deg: float) -> np.ndarray:
    """Camera pose on a sphere around `centre`, looking at it. The image orientation is that of the first view
    (smallest rotation that points the optical axis at the centre), then rolled about the optical axis."""
    up = up / np.linalg.norm(up)
    e1 = np.array([1.0, 0.0, 0.0]) - up * up[0]
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    t, a = np.radians(tilt_deg), np.radians(azimuth_deg)
    d = np.cos(t) * up + np.sin(t) * (np.cos(a) * e1 + np.sin(a) * e2)
    z0, z1 = T_base_cam0[:3, 2], -d
    axis = np.cross(z0, z1)
    s, c = np.linalg.norm(axis), float(z0 @ z1)
    R_min = np.eye(3) if s < 1e-9 else Rotation.from_rotvec(axis / s * np.arctan2(s, c)).as_matrix()
    R = R_min @ T_base_cam0[:3, :3] @ Rotation.from_euler("z", np.radians(roll_deg)).as_matrix()
    return make_T(R, centre + radius * d)


def deproject(uv: np.ndarray, depth_m: np.ndarray, valid: np.ndarray, K: CameraIntrinsics, window: int = 2
              ) -> np.ndarray:
    """Camera-frame points of pixels from the depth around them (median in a small window); NaN rows without depth."""
    out = np.full((len(uv), 3), np.nan)
    h, w = depth_m.shape
    for k, (u, v) in enumerate(uv):
        ui, vi = int(round(u)), int(round(v))
        if not (window <= ui < w - window and window <= vi < h - window):
            continue
        ok = valid[vi - window:vi + window + 1, ui - window:ui + window + 1]
        if ok.sum() * 2 > ok.size:
            z = float(np.median(depth_m[vi - window:vi + window + 1, ui - window:ui + window + 1][ok]))
            out[k] = [(u - K.cx) / K.fx * z, (v - K.cy) / K.fy * z, z]
    return out


def measured_marker_side(board: MarkerBoard, detection: Dict[int, np.ndarray], cap) -> Optional[float]:
    """Marker side length measured with the depth image (checks the print scale), or None."""
    sides = []
    for c in detection.values():
        p = deproject(c, cap.depth_m, cap.valid, cap.K_native)
        if np.isfinite(p).all():
            sides += [np.linalg.norm(p[i] - p[(i + 1) % 4]) for i in range(4)]
    return float(np.median(sides)) if len(sides) >= 4 else None


def _detect(board: MarkerBoard, camera, n: int = SETTLE_FRAMES):
    """Detection averaged over n images, and a native-resolution RGB-D capture of the same static view."""
    dets = [board.detect(camera.capture_rgb()) for _ in range(n)]
    return average_detections(dets), camera.capture_native()


def _controller_boundary_ok(arm, T_base_ctrl: np.ndarray, margin_mm: float = 10.0) -> bool:
    """Inside the controller's own safety boundary, when one is set (a move into it would stop with an error)."""
    try:
        code, st = arm.get_reduced_states(is_radian=True)
    except Exception:
        return True
    if code != 0 or not st or len(st) < 2 or len(st[1]) != 6 or not (st[0] or (len(st) > 5 and st[5])):
        return True
    xmax, xmin, ymax, ymin, zmax, zmin = st[1]
    x, y, z = T_base_ctrl[:3, 3] * 1000.0
    return (xmin + margin_mm <= x <= xmax - margin_mm and ymin + margin_mm <= y <= ymax - margin_mm
            and zmin + margin_mm <= z <= zmax - margin_mm)


def _feasible(backend: XArmBackend, T_base_flange: np.ndarray, board_z: float) -> Optional[str]:
    """None when the flange pose can be used as a view, else the reason it cannot."""
    tcp = T_base_flange @ backend.T_flange_tcp
    if not backend._in_workspace(tcp):
        return "fingertips outside the workspace"
    if tcp[2, 3] < board_z + FINGER_CLEARANCE_M:
        return "fingertips too close to the board"
    T_ctrl = T_base_flange @ backend._T_flange_ctrl
    if not _controller_boundary_ok(backend.arm, T_ctrl):
        return "outside the controller's safety boundary"
    code, _ = backend.arm.get_inverse_kinematics(T_to_pose_mm(T_ctrl), input_is_radian=True, return_is_radian=True)
    return None if code == 0 else f"no inverse kinematics solution (code {code})"


def run_calibration(cfg: SparConfig, board: MarkerBoard, confirm: Callable[[str], bool], out_path=None,
                    speed_mm_s: float = 60.0, radius_m: Optional[float] = None, say: Callable[[str], None] = print
                    ) -> Dict[str, Any]:
    """Run the whole procedure and write the calibration file. Returns the calibration document.
    `confirm(question)` is asked once, before the arm moves."""
    real = real_section(cfg)
    specs = real["cameras"]
    if "wrist" not in specs or specs["wrist"]["mount"] != "flange":
        raise ValueError("the calibration needs a wrist camera (real.cameras.wrist with mount: flange)")
    X = prior_T(specs["wrist"])
    if X is None:
        raise ValueError("real.cameras.wrist needs prior_xyz_m / prior_rpy_rad (nominal pose on the flange)")
    backend, _ = build_backend(cfg, calibrated=False)
    try:
        return _calibrate(cfg, backend, board, X, confirm, out_path, speed_mm_s, radius_m, say)
    except KeyboardInterrupt:
        backend.stop("interrupted")
        raise
    finally:
        backend.close()


def _calibrate(cfg, backend: XArmBackend, board, X, confirm, out_path, speed_mm_s, radius_m, say) -> Dict[str, Any]:
    wrist, side = backend.mounts["wrist"].camera.start(), backend.mounts["side"].camera.start()
    K_w = wrist.intrinsics_native

    # --- start view: both cameras must see the board before anything moves
    F0 = backend.flange_T_base()
    det0, cap0 = _detect(board, wrist)
    if len(det0) < MIN_MARKERS:
        raise RuntimeError(f"the wrist camera sees {len(det0)} board markers; bring it above the board, looking "
                           f"down from 35-45 cm, and try again")
    side_det, side_cap = _detect(board, side, n=5)
    if len(side_det) < MIN_MARKERS:
        raise RuntimeError(f"the fixed camera sees {len(side_det)} board markers; move the board into its view "
                           f"(and out from under the arm's shadow) and try again")
    scale = measured_marker_side(board, det0, cap0)
    if scale is not None:
        say(f"marker side measured with depth: {1000 * scale:.1f} mm (board model: {1000 * board.marker_m:.1f} mm)")
        if abs(scale / board.marker_m - 1) > 0.03:
            raise RuntimeError(f"the printed markers measure about {1000 * scale:.0f} mm, not "
                               f"{1000 * board.marker_m:.0f} mm; measure one with a ruler and pass --marker-mm")
    C0, _ = handeye.board_pose(*board.correspondences(det0), K_w)
    W = F0 @ X @ C0  # board in the base frame according to the nominal camera pose
    centre = apply_T(W, board.centre[None])[0]
    up = -W[:3, 2] if W[2, 2] < 0 else W[:3, 2]
    if up[2] < 0.9:
        raise RuntimeError(f"the board does not look flat on the table (normal {up.round(2).tolist()}); check "
                           f"the wrist camera's nominal pose in the config")
    radius = radius_m or float(np.clip(np.linalg.norm(C0[:3, 3]), 0.36, 0.45))
    say(f"board centre at about x={centre[0]:.3f} y={centre[1]:.3f} z={centre[2]:.3f} m in the base frame; "
        f"the wrist camera is {np.linalg.norm(C0[:3, 3]):.2f} m from it")
    if not confirm(f"The arm will move the wrist camera through up to {len(VIEW_SPECS)} poses on a sphere of "
                   f"{radius:.2f} m around the board, tilting up to 30 deg, at {speed_mm_s:.0f} mm/s, and return. "
                   f"Keep the space clear and a hand on the emergency stop. Start?"):
        raise RuntimeError("cancelled by the operator")

    backend.P.linear_speed_mm_s = speed_mm_s
    backend.enable_motion()
    T_start = backend.tcp_T_base()
    flange, views, caps = [F0], [board.correspondences(det0)], [(det0, cap0)]
    T_base_cam0 = F0 @ X
    for k, (tilt, az, roll, rs) in enumerate(VIEW_SPECS):
        if k == REFINE_AFTER and len(views) >= 4:
            try:
                X1, W1, st = handeye.calibrate_eye_in_hand(flange, views, K_w, X0=X)
                if st["rms_px"] < 3.0:
                    X, W = X1, W1
                    centre = apply_T(W, board.centre[None])[0]
                    say(f"camera pose after {len(views)} views: rms {st['rms_px']:.2f} px; planning wider views")
            except ValueError as e:
                log.warning("intermediate solution skipped: %s", e)
        F_target = view_camera_pose(centre, up, T_base_cam0, radius * rs, tilt, az, roll) @ invert_T(X)
        why = _feasible(backend, F_target, centre[2])
        if why:
            say(f"view {k + 1}: skipped ({why})")
            continue
        ok, _ = backend.servo_to(F_target @ backend.T_flange_tcp, 0.003, 0.02, 400, False)
        if backend.fault:
            raise RuntimeError(f"stopped: {backend.fault}")
        if not ok:
            say(f"view {k + 1}: pose not reached, skipped")
            continue
        det, cap = _detect(board, wrist)
        if len(det) < MIN_MARKERS:
            say(f"view {k + 1}: only {len(det)} markers visible, skipped")
            continue
        flange.append(backend.flange_T_base())
        views.append(board.correspondences(det))
        caps.append((det, cap))
        say(f"view {k + 1}: tilt {tilt:.0f} az {az:.0f} roll {roll:.0f} -> {len(det)} markers")
    backend.servo_to(T_start, 0.003, 0.02, 400, False)
    if len(views) < 8:
        raise RuntimeError(f"only {len(views)} usable views; clear the space around the board and try again")

    # --- wrist camera
    X, W, st_w = handeye.calibrate_eye_in_hand(flange, views, K_w, X0=X)
    biases = []
    for F, (det, cap) in zip(flange, caps):
        o, p = board.correspondences(det)
        b = handeye.depth_bias(invert_T(F @ X) @ W, o, p, cap.depth_m, cap.valid)
        if b:
            biases.append(b)
    bias_w = float(np.median([b["bias_m"] for b in biases])) if biases else 0.0
    cams = {"wrist": {"serial": wrist.serial, "parent": "flange", "T_parent_camera": X, "depth_bias_m": bias_w,
                      "depth_bias_distance_m": float(np.median([b["distance_m"] for b in biases])) if biases else None,
                      "stats": st_w}}

    # --- fixed camera: the same board, now with a known base pose (the arm is back at the start)
    side_det2, side_cap2 = _detect(board, side, n=5)
    if len(side_det2) >= len(side_det):
        side_det, side_cap = side_det2, side_cap2
    o, p = board.correspondences(side_det)
    T_base_side, st_s = handeye.fixed_camera_pose(W, o, p, side.intrinsics_native)
    b = handeye.depth_bias(invert_T(T_base_side) @ W, o, p, side_cap.depth_m, side_cap.valid)
    cams["side"] = {"serial": side.serial, "parent": "base", "T_parent_camera": T_base_side,
                    "depth_bias_m": b["bias_m"] if b else 0.0, "depth_bias_distance_m": b["distance_m"] if b else None,
                    "stats": {**st_s, "markers": len(side_det), "depth_bias_spread_m": b["spread_m"] if b else None}}

    # --- what the table looks like through the result (the base is bolted to it, so it should be level)
    centre = apply_T(W, board.centre[None])[0]
    table = table_plane(side_cap, T_base_side, centre, cams["side"]["depth_bias_m"])
    board_tilt = float(np.degrees(np.arccos(min(abs(W[2, 2]), 1.0))))
    extra = {"board": {"marker_m": board.marker_m, "gap_m": board.gap_m, "cols": board.cols, "rows": board.rows,
                       "dictionary": board.dictionary, "centre_base_m": centre.round(5).tolist(),
                       "tilt_deg": board_tilt},
             "table": table, "arm_ip": real_section(cfg)["arm"]["ip"],
             "flange_poses": [T.round(6).tolist() for T in flange]}
    doc = save_calibration(out_path or default_calibration_path(cfg), cams, extra)
    report(doc, say)
    return doc


def sheet_plane(img: np.ndarray, cap, depth_bias_m: float = 0.0) -> Optional[Tuple[np.ndarray, float, float]]:
    """The sheet's plane in the camera frame from the depth inside the detected corners (`img`, native pixels):
    (unit normal with nz >= 0, d with n . p = d, rms in mm). None when the depth is not registered to the native
    image or covers too little of the sheet."""
    import cv2
    K = cap.K_native
    if len(img) < 8 or cap.depth_m.shape != (K.height, K.width):
        return None
    hull = np.zeros(cap.depth_m.shape, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.round(img).astype(np.int32)), 1)
    vv, uu = np.nonzero((hull > 0) & cap.valid)
    if len(vv) < 500:
        return None
    if len(vv) > 20000:
        k = np.random.default_rng(0).choice(len(vv), 20000, replace=False)
        vv, uu = vv[k], uu[k]
    z = cap.depth_m[vv, uu].astype(float) - depth_bias_m
    pts = np.c_[(uu - K.cx) / K.fx * z, (vv - K.cy) / K.fy * z, z]
    n, d, inl = handeye.fit_plane(pts, tol_m=0.003)
    return n, d, float(1000 * np.sqrt(np.mean((pts[inl] @ n - d) ** 2)))


def level_board(T_cam_board: np.ndarray, board: MarkerBoard, detection: Dict[int, np.ndarray], cap,
                depth_bias_m: float = 0.0) -> Tuple[np.ndarray, Dict[str, Any]]:
    """The board's pose with its tilt taken from the depth. From one view, the corners give the board's position
    and its turn within its own plane well, but its tilt only to about a degree (2026-12-05: 1.2 deg at 36 cm, 24
    corners); the sheet's plane in the depth image is good to about 0.1 deg. The pose is turned about the board's
    centre until its normal is the depth plane's. Unchanged (applied: False) when the depth covers too little of the
    sheet or the two disagree by more than MAX_LEVEL_DEG (a curled sheet, a wrong detection)."""
    _, img = board.correspondences(detection)
    plane = sheet_plane(img, cap, depth_bias_m)
    if plane is None:
        return T_cam_board, {"applied": False, "reason": "too little depth on the sheet"}
    n, _, rms = plane
    z = T_cam_board[:3, 2]
    n = n if n @ z >= 0 else -n
    axis = np.cross(z, n)
    angle = float(np.arctan2(np.linalg.norm(axis), z @ n))
    info = {"deg": float(np.degrees(angle)), "plane_rms_mm": rms}
    if np.degrees(angle) > MAX_LEVEL_DEG:
        return T_cam_board, {**info, "applied": False, "reason": "the depth plane and the image pose disagree"}
    R = Rotation.from_rotvec(axis / np.linalg.norm(axis) * angle).as_matrix() if angle > 1e-9 else np.eye(3)
    c = apply_T(T_cam_board, board.centre[None])[0]
    return make_T(R, c - R @ c) @ T_cam_board, {**info, "applied": True}


def printed_scale(board: MarkerBoard, detection: Dict[int, np.ndarray], cap) -> Optional[Dict[str, float]]:
    """How large the sheet came out of the printer, relative to `board`, from one camera: the sheet's plane from
    the depth inside the detected markers, the corners' rays intersected with that plane, and the similarity that
    fits the board model to those points. Needs no ruler and no 100 % print; its error is the depth error at the
    sheet (about 0.5 % at 40 cm). Also the scales along the sheet's two axes (a printer can stretch one). None
    when too few corners or too little depth."""
    obj, img = board.correspondences(detection)
    K = cap.K_native
    plane = sheet_plane(img, cap)
    if plane is None:
        return None
    n, d, _ = plane
    rays = np.c_[(img[:, 0] - K.cx) / K.fx, (img[:, 1] - K.cy) / K.fy, np.ones(len(img))]
    P = rays * (d / (rays @ n))[:, None]
    A, B = obj - obj.mean(0), P - P.mean(0)
    U, S, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    scale = float(np.trace(np.diag(S) @ D) / (A ** 2).sum())
    Q = B @ R  # measured points in the board's axes
    axis = [float(Q[:, i] @ A[:, i] / (A[:, i] @ A[:, i])) for i in (0, 1)]
    rms = float(np.sqrt(np.mean(np.sum((B - scale * A @ R.T) ** 2, axis=1))))
    return {"scale": scale, "x_scale": axis[0], "y_scale": axis[1], "rms_mm": 1000 * rms, "corners": int(len(obj)),
            "distance_m": float(np.median(P[:, 2]))}


def wrist_entry_to_keep(cfg: SparConfig, cal_path) -> Dict[str, Any]:
    """The wrist camera's calibration entry to keep when only the fixed camera is calibrated: the one in the
    calibration file if it is for the same camera, otherwise the pose in the cell config (`prior_xyz_m` /
    `prior_rpy_rad`, which holds the last measured pose, not only a drawing)."""
    spec = real_section(cfg)["cameras"]["wrist"]
    try:
        old = load_calibration(cal_path)["cameras"].get("wrist")
    except FileNotFoundError:
        old = None
    if old is not None and str(old["serial"]) == str(spec["serial"]) and old["parent"] == "flange":
        return dict(old, stats=dict(old.get("stats") or {}, kept_by="calibrate --side-only"))
    X = prior_T(spec)
    if X is None:
        raise ValueError("no wrist camera pose to keep: no calibration file for it and no prior_xyz_m / "
                         "prior_rpy_rad in real.cameras.wrist; run the full board calibration")
    return {"serial": str(spec["serial"]), "parent": "flange", "T_parent_camera": X, "depth_bias_m": 0.0,
            "stats": {"method": "pose from the cell config (prior_xyz_m / prior_rpy_rad)"}}


def board_yaw_deg(T_base_board: np.ndarray) -> float:
    """The board's turn about the vertical: the azimuth of its x axis in the base frame."""
    return float(np.degrees(np.arctan2(T_base_board[1, 0], T_base_board[0, 0])))


def board_reference_path(cfg: SparConfig):
    """`real.board_reference`: the tracked file with the board's pose at its fixed place by the base plate."""
    p = real_section(cfg).get("board_reference")
    return resolve_path(p) if p else None


def compare_board_reference(ref: Dict[str, Any], centre: np.ndarray, T_base_board: np.ndarray,
                            marker_m: float) -> Dict[str, Any]:
    """The board now against the reference (both in the base frame, through the wrist camera at the arm's pose).
    The sheet is laid at the same place by the base plate every time, so a difference is the sheet laid
    differently, or the wrist camera / the arm not as they were when the reference was recorded."""
    shift = 1000 * (np.asarray(centre, float) - np.asarray(ref["centre_base_m"], float))
    turn = (board_yaw_deg(T_base_board) - float(ref["yaw_deg"]) + 180.0) % 360.0 - 180.0
    horizontal = float(np.hypot(shift[0], shift[1]))
    return {"reference": ref.get("calibration_id"), "recorded": ref.get("recorded"),
            "shift_mm": shift.round(1).tolist(), "horizontal_mm": horizontal, "turn_deg": float(turn),
            "marker_mm": [1000 * float(ref["board"]["marker_m"]), 1000 * float(marker_m)],
            "same_place": bool(horizontal <= REF_SHIFT_MM and abs(shift[2]) <= REF_SHIFT_MM
                               and abs(turn) <= REF_TURN_DEG),
            "elsewhere": bool(horizontal > ELSEWHERE_MM or abs(turn) > ELSEWHERE_DEG)}


def board_reference_doc(doc: Dict[str, Any], placement: str) -> Dict[str, Any]:
    """What is kept of a side-only calibration as the board's reference: its pose in the base frame, the sheet,
    the arm's pose and the cameras it was seen with, the table height."""
    b, cams = doc["board"], doc["cameras"]
    return {"recorded": doc["created"], "calibration_id": doc["calibration_id"], "placement": placement,
            "board": {k: b[k] for k in ("marker_m", "gap_m", "cols", "rows", "dictionary", "size", "printed_scale")},
            "centre_base_m": b["centre_base_m"], "yaw_deg": b["yaw_deg"], "tilt_deg": b["tilt_deg"],
            "T_base_board": b["T_base_board"], "flange_pose": doc["flange_pose"],
            "table_z_m": {"wrist": (doc.get("table_wrist") or {}).get("z_m"),
                          "side": (doc.get("table") or {}).get("z_m")},
            "cameras": {"wrist": {"serial": cams["wrist"]["serial"],
                                  "T_flange_camera": cams["wrist"]["T_parent_camera"],
                                  "method": (cams["wrist"].get("stats") or {}).get("method")},
                        "side": {"serial": cams["side"]["serial"],
                                 "T_base_camera": cams["side"]["T_parent_camera"]}}}


DEFAULT_PLACEMENT = "the sheet at its fixed place by the base plate (x5_cell/calibration/runbook.md, step 3)"


def run_fixed_camera(cfg: SparConfig, board: MarkerBoard, out_path=None, say: Callable[[str], None] = print,
                     size_given: bool = False, record_reference: bool = False) -> Dict[str, Any]:
    """Only the fixed camera, after it was moved (a new site, a knocked tripod): the wrist camera's pose on the
    flange is kept, so one view of the board by both cameras, at the arm's current pose, places the fixed camera.
    Nothing moves. The board lies flat on the table where both cameras see it (at least two markers each).
    Unless `size_given` (a ruler's --marker-mm / --board-width-mm), the printed size is measured with the wrist
    camera (`printed_scale`): the printer may have scaled the page."""
    real = real_section(cfg)
    if "wrist" not in real["cameras"] or "side" not in real["cameras"]:
        raise ValueError("needs a wrist camera (mount: flange) and a fixed camera named side")
    path = resolve_path(out_path or default_calibration_path(cfg))
    ref_path = board_reference_path(cfg)
    if record_reference and ref_path is None:
        raise ValueError("set real.board_reference (the tracked file for the board's reference pose) first")
    ref = yaml.safe_load(ref_path.read_text()) if ref_path is not None and ref_path.exists() else None
    keep = wrist_entry_to_keep(cfg, path)
    X = np.asarray(keep["T_parent_camera"], float)
    backend, _ = build_backend(cfg, calibrated=False)
    try:
        wrist, side = backend.mounts["wrist"].camera.start(), backend.mounts["side"].camera.start()
        F = backend.flange_T_base()
        det_w, cap_w = _detect(board, wrist)
        if len(det_w) < MIN_MARKERS:
            raise RuntimeError(f"the wrist camera sees {len(det_w)} board markers; lay the board flat on the table "
                               f"under it (in view of the fixed camera too) and try again")
        det_s, cap_s = _detect(board, side, n=5)
        if len(det_s) < MIN_MARKERS:
            raise RuntimeError(f"the fixed camera sees {len(det_s)} board markers; move the board into its view "
                               f"(still under the wrist camera) and try again")
        meas = printed_scale(board, det_w, cap_w)
        if not size_given:
            if meas is None:
                raise RuntimeError("the wrist camera could not measure the printed board (too few markers or no "
                                   "depth on the sheet); measure it with a ruler and pass --board-width-mm")
            if not 0.8 < meas["scale"] < 1.15:
                raise RuntimeError(f"the sheet measures {100 * meas['scale']:.0f} % of a {1000 * board.marker_m:.0f} "
                                   f"mm board: another board? measure it with a ruler and pass --board-width-mm")
            nominal = board.marker_m
            if abs(meas["scale"] - 1) <= PRINT_AT_SIZE_TOL:  # depth reads ~0.5 % off: trust the 100 % print
                say(f"printed size: {100 * meas['scale']:.1f} % of {1000 * nominal:.0f} mm markers by the wrist camera, "
                    f"taken as printed at actual size")
            else:
                board = board.scaled(nominal * meas["scale"])
                say(f"printed size measured by the wrist camera: markers {1000 * board.marker_m:.1f} mm, board "
                    f"{1000 * board.size_m[0]:.1f} mm wide ({100 * meas['scale']:.1f} % of {1000 * nominal:.0f} mm "
                    f"markers; corner fit {meas['rms_mm']:.1f} mm). A ruler is more accurate: --board-width-mm")
        elif meas is not None and abs(meas["scale"] - 1) > 0.02:
            say(f"WARNING: the wrist camera measures the markers at {1000 * board.marker_m * meas['scale']:.1f} mm, "
                f"the given size is {1000 * board.marker_m:.1f} mm; check the ruler reading")
        if meas is not None and abs(meas["x_scale"] / meas["y_scale"] - 1) > 0.015:
            say(f"WARNING: the print is stretched ({100 * meas['x_scale']:.1f} % across, {100 * meas['y_scale']:.1f} % "
                f"along the sheet); print again at actual size, or expect a few mm more error")
        C, rms_w = handeye.board_pose(*board.correspondences(det_w), wrist.intrinsics_native)
        C, lev_w = level_board(C, board, det_w, cap_w, float(keep.get("depth_bias_m") or 0.0))
        W = F @ X @ C  # the board in the base frame, through the kept wrist pose
        tilt = float(np.degrees(np.arccos(min(abs(W[2, 2]), 1.0))))
        if tilt > 5.0:
            raise RuntimeError(f"through the kept wrist camera pose the board is tilted {tilt:.1f} deg: either it "
                               f"is not flat on the table or the wrist camera moved on the gripper (then run the "
                               f"full board calibration)")
        o, p = board.correspondences(det_s)
        T_side, st = handeye.fixed_camera_pose(W, o, p, side.intrinsics_native)
        b = handeye.depth_bias(invert_T(T_side) @ W, o, p, cap_s.depth_m, cap_s.valid)
        Cs, lev_s = level_board(invert_T(T_side) @ W, board, det_s, cap_s, b["bias_m"] if b else 0.0)
        T_side = W @ invert_T(Cs)  # the fixed camera's tilt from its own depth of the sheet, too
        b = handeye.depth_bias(Cs, o, p, cap_s.depth_m, cap_s.valid)
        bias = b["bias_m"] if b else 0.0
        centre = apply_T(W, board.centre[None])[0]
        against = compare_board_reference(ref, centre, W, board.marker_m) if ref else None
        table = table_plane(cap_s, T_side, centre, bias)
        table_w = table_plane(cap_w, F @ X, centre, float(keep.get("depth_bias_m") or 0.0), radius_m=0.25)
        from spar_real.markerless import gripper_check
        grip = gripper_check(cap_s, T_side, F @ backend.T_flange_tcp)
        cams = {"wrist": keep,
                "side": {"serial": side.serial, "parent": "base", "T_parent_camera": T_side, "depth_bias_m": bias,
                         "depth_bias_distance_m": b["distance_m"] if b else None,
                         "stats": {**st, "method": "one board view by both cameras, wrist camera pose kept",
                                   "markers": len(det_s), "wrist_markers": len(det_w), "wrist_rms_px": rms_w,
                                   "depth_bias_spread_m": b["spread_m"] if b else None, "gripper_check": grip}}}
        extra = {"method": "calibrate --side-only (nothing moved)",
                 "board": {"marker_m": board.marker_m, "gap_m": board.gap_m, "cols": board.cols, "rows": board.rows,
                           "dictionary": board.dictionary, "centre_base_m": centre.round(5).tolist(),
                           "tilt_deg": tilt, "yaw_deg": board_yaw_deg(W), "T_base_board": W.round(6).tolist(),
                           "levelled_by_depth": {"wrist": lev_w, "side": lev_s},
                           "size": "given" if size_given else "measured by the wrist camera",
                           "printed_scale": meas, "against_reference": against},
                 "table": table, "table_wrist": table_w, "arm_ip": real["arm"]["ip"],
                 "flange_pose": F.round(6).tolist()}
    finally:
        backend.close()
    if path.exists():  # the previous file stays next to the new one
        old_id = yaml.safe_load(path.read_text()).get("calibration_id", "previous")
        shutil.copy(path, path.with_name(f"{path.stem}_{old_id}{path.suffix}"))
    doc = save_calibration(path, cams, extra)
    say(f"board: {len(det_w)} markers in the wrist camera, {len(det_s)} in the fixed camera "
        f"({st['board_distance_m']:.2f} m away, rms {st['rms_px']:.2f} px); centre at "
        f"{np.round(centre, 3).tolist()} m, turned {board_yaw_deg(W):+.1f} deg, tilt {tilt:.2f} deg")
    for name, lev in (("wrist", lev_w), ("fixed", lev_s)):
        if lev["applied"]:
            say(f"  tilt from the {name} camera's depth of the sheet: corrected by {lev['deg']:.2f} deg")
        else:
            say(f"  tilt from the {name} camera's image only ({lev['reason']}"
                + (f": {lev['deg']:.1f} deg)" if "deg" in lev else ")"))
    say(f"fixed camera at {np.round(T_side[:3, 3], 4).tolist()} m, looking along "
        f"{np.round(T_side[:3, 2], 3).tolist()}; depth bias {1000 * bias:+.1f} mm")
    if "z_m" in table and "z_m" in table_w:
        say(f"table: z {1000 * table['z_m']:+.1f} mm by the fixed camera, {1000 * table_w['z_m']:+.1f} mm by the "
            f"wrist camera (tilt {table['tilt_deg']:.2f} deg)")
        if abs(table["z_m"] - table_w["z_m"]) > 0.006:
            say("WARNING: the two cameras disagree on the table height by more than 6 mm")
    if grip:
        say(f"check against the robot: the fixed camera sees the fingertips {grip['distance_mm']:.0f} mm from where "
            f"the arm puts them (offset {grip['offset_mm']} mm)")
        if grip["distance_mm"] > 15:
            say("WARNING: more than 15 mm; look at `spar-real snapshot` before moving the arm")
    else:
        say("check against the robot: the gripper is not in the fixed camera's view")
    if against and against["elsewhere"]:
        say(f"board laid elsewhere than its reference place ({against['horizontal_mm']:.0f} mm away, turned "
            f"{against['turn_deg']:+.0f} deg): the calibration does not need the place; lay it there to check "
            f"the wrist camera against the reference")
    elif against:
        a = against
        say(f"board against its reference ({a['reference']}, {a['recorded']}): {a['horizontal_mm']:.1f} mm across "
            f"{a['shift_mm'][:2]}, {a['shift_mm'][2]:+.1f} mm in height, turned {a['turn_deg']:+.2f} deg; markers "
            f"{a['marker_mm'][0]:.1f} -> {a['marker_mm'][1]:.1f} mm")
        if not a["same_place"]:
            say(f"WARNING: the board is more than {REF_SHIFT_MM:.0f} mm / {REF_TURN_DEG:.0f} deg from its reference "
                f"place. If the sheet lies at its place by the base plate, the wrist camera moved on the gripper "
                f"(run the full board calibration) or the arm is not at the pose it had")
    elif ref_path is not None and not record_reference:
        say(f"no board reference at {ref_path} yet: --record-board-reference writes one")
    say(f"calibration {doc['calibration_id']} written to {path} (wrist camera kept: "
        f"{keep['stats'].get('method', 'from the previous calibration')})")
    if record_reference:
        out = board_reference_doc(doc, (ref or {}).get("placement", DEFAULT_PLACEMENT))
        ref_path.parent.mkdir(parents=True, exist_ok=True)
        ref_path.write_text("# The calibration board at its fixed place by the X5's base plate, in the robot's base "
                            "frame, through the wrist camera.\n# Written by `spar-real calibrate --side-only "
                            "--record-board-reference`; every later side-only calibration compares against it.\n"
                            "# Read with x5_cell/calibration/runbook.md.\n"
                            + yaml.safe_dump(_plain(out), sort_keys=False))
        say(f"board reference written to {ref_path}")
    return doc


def table_plane(cap, T_base_camera: np.ndarray, around: np.ndarray, depth_bias_m: float = 0.0,
                radius_m: float = 0.35) -> Dict[str, Any]:
    """Plane of the table near a point, from a camera's depth, in the base frame: height and tilt."""
    pts = apply_T(T_base_camera, backproject(cap.depth_m - depth_bias_m, cap.K, cap.valid)[0])
    pts = pts[np.linalg.norm(pts[:, :2] - around[:2], axis=1) < radius_m]
    if len(pts) < 500:
        return {"points": int(len(pts))}
    if len(pts) > 20000:
        pts = pts[np.random.default_rng(0).choice(len(pts), 20000, replace=False)]
    n, d, inl = handeye.fit_plane(pts)
    z_at = float((d - n[:2] @ around[:2]) / n[2])
    return {"points": int(len(pts)), "inlier_fraction": float(inl.mean()), "z_m": z_at,
            "tilt_deg": float(np.degrees(np.arccos(min(n[2], 1.0)))), "normal": n.round(5).tolist(),
            "rms_mm": float(1000 * np.sqrt(np.mean(((pts[inl] @ n) - d) ** 2)))}


def report(doc: Dict[str, Any], say: Callable[[str], None] = print) -> List[str]:
    """Print the calibration's quality figures; returns the warnings."""
    warn = []
    w, s = doc["cameras"]["wrist"], doc["cameras"]["side"]
    st = w["stats"]
    say(f"wrist camera: {st['views']} views, reprojection rms {st['rms_px']:.2f} px, board origin scatter "
        f"{st['board_origin_scatter_mm']:.1f} mm, depth bias {1000 * w['depth_bias_m']:+.1f} mm")
    say(f"  T_flange_camera xyz {np.round(np.asarray(w['T_parent_camera'])[:3, 3], 4).tolist()} m, rpy "
        f"{Rotation.from_matrix(np.asarray(w['T_parent_camera'])[:3, :3]).as_euler('xyz').round(4).tolist()} rad")
    say(f"fixed camera: {s['stats']['markers']} markers at {s['stats']['board_distance_m']:.2f} m, reprojection rms "
        f"{s['stats']['rms_px']:.2f} px, depth bias {1000 * s['depth_bias_m']:+.1f} mm")
    say(f"  T_base_camera xyz {np.round(np.asarray(s['T_parent_camera'])[:3, 3], 4).tolist()} m")
    t, b = doc.get("table", {}), doc.get("board", {})
    if "tilt_deg" in t:
        say(f"table seen by the fixed camera: z = {1000 * t['z_m']:+.1f} mm at the board, tilt {t['tilt_deg']:.2f} "
            f"deg; board from the wrist camera: z = {1000 * b['centre_base_m'][2]:+.1f} mm, tilt "
            f"{b['tilt_deg']:.2f} deg")
        if abs(t["z_m"] - b["centre_base_m"][2]) > 0.004:
            warn.append("the two cameras disagree on the table height by more than 4 mm")
        if t["tilt_deg"] > 1.0:
            warn.append("the table looks tilted by more than 1 deg through the fixed camera")
    if st["rms_px"] > 1.5:
        warn.append("wrist reprojection error above 1.5 px")
    if st["second_axis_deg"] < 8:
        warn.append("the views tilt mostly about one axis; the wrist camera pose is weakly constrained")
    if s["stats"]["rms_px"] > 1.5:
        warn.append("fixed-camera reprojection error above 1.5 px")
    for c in (w, s):
        if abs(c["depth_bias_m"]) > 0.01:
            warn.append(f"depth bias of camera {c['serial']} above 10 mm")
    for m in warn:
        say(f"WARNING: {m}")
    say(f"calibration {doc['calibration_id']}: " + ("check the warnings before using it" if warn else "ok"))
    return warn


def check_calibration(cfg: SparConfig, board: Optional[MarkerBoard] = None, hover: bool = False,
                      confirm: Optional[Callable[[str], bool]] = None, say: Callable[[str], None] = print
                      ) -> Dict[str, Any]:
    """Compare what the two calibrated cameras say about the same scene, without the solver.

    Always: the table plane through the fixed camera (height, tilt). With a board in view of a camera: where
    that camera's depth puts the marker corners in the base frame; with both cameras seeing it, the distance
    between the two answers. `hover=True` moves the fingertips to 5 cm above the board centre for a look.
    """
    backend, cal = build_backend(cfg, calibrated=True)
    out: Dict[str, Any] = {"calibration_id": cal["calibration_id"]}
    try:
        F = backend.flange_T_base()
        corners = {}
        for name, m in backend.mounts.items():
            cam = m.camera.start()
            T = m.T_parent_camera if m.parent == "base" else F @ m.T_parent_camera
            cap = cam.capture_native()
            if name == "side":
                tcp = (F @ backend.T_flange_tcp)[:3, 3]
                out["table"] = table_plane(cap, T, np.array([tcp[0], tcp[1], 0.0]), m.depth_bias_m)
                if "tilt_deg" in out["table"]:
                    say(f"table through the fixed camera: z = {1000 * out['table']['z_m']:+.1f} mm under the "
                        f"gripper, tilt {out['table']['tilt_deg']:.2f} deg, flatness {out['table']['rms_mm']:.1f} mm")
            if board is not None:
                det = average_detections([board.detect(cam.capture_rgb()) for _ in range(SETTLE_FRAMES)])
                corners[name] = {i: apply_T(T, deproject(c, cap.depth_m - m.depth_bias_m, cap.valid, cap.K_native))
                                 for i, c in det.items()}
                say(f"camera {name}: {len(det)} board markers")
        both = [i for i in corners.get("side", {}) if i in corners.get("wrist", {})]
        if both:
            d = np.concatenate([corners["side"][i] - corners["wrist"][i] for i in both])
            d = d[np.isfinite(d).all(1)]
            if len(d):
                out["cross_camera_mm"] = {"mean": (1000 * d.mean(0)).round(1).tolist(),
                                          "rms": float(1000 * np.sqrt(np.mean(np.sum(d ** 2, 1)))), "corners": len(d)}
                say(f"same corners through both cameras: offset {out['cross_camera_mm']['mean']} mm (x, y, z), "
                    f"rms {out['cross_camera_mm']['rms']:.1f} mm over {len(d)} corners")
        if hover:
            seen = corners.get("side") or corners.get("wrist")
            if not seen:
                raise RuntimeError("hover needs the board in view of a camera")
            pts = np.concatenate(list(seen.values()))
            c = np.nanmean(pts, axis=0)
            T = backend.tcp_T_base()
            T[:3, 3] = [c[0], c[1], c[2] + 0.05]
            if confirm is None or not confirm(f"Move the fingertips to 5 cm above the board centre "
                                              f"({c.round(3).tolist()})?"):
                raise RuntimeError("cancelled by the operator")
            backend.P.linear_speed_mm_s = min(backend.P.linear_speed_mm_s, 60.0)
            backend.enable_motion()
            ok, _ = backend.servo_to(T, 0.003, 0.05, 400, False)
            out["hover_reached"] = ok
            say("fingertips are 5 cm above the board centre: check by eye" if ok else "hover pose not reached")
        return out
    finally:
        backend.close()
