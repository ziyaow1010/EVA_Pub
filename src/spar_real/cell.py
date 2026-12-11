"""The real robot cell: its description in the experiment config (`real:` section), the calibration file, and the
construction of the method-facing backend from both.

    real:
      arm:
        ip: 192.168.1.230
        tcp_in_flange_m: [0, 0, 0.172]        # plus any other field of spar.backends.xarm.XArmParams
      cameras:
        side:  {serial: "215222079781", mount: base}
        wrist: {serial: "845112070404", mount: flange,
                prior_xyz_m: [...], prior_rpy_rad: [...]}   # nominal pose on the flange; starts the calibration
                # rectify: true for a camera whose colour stream has lens distortion (D555)
      calibration_file: calibration/uf850.yaml
      home: {joints_rad: [...], ...}           # optional: the start pose of a round of experiments
      x5: {...}                                # optional: a Topstar X5 arm instead of a UFACTORY one
                                               # (spar.backends.x5_xarm.X5Settings; docs/setup/real_topstar_x5.md)
      parcels: {...}                           # optional: this cell's values of spar_real.parcels.PARAMS
      wrist_look: true                         # optional: one-pass pick-and-place looks with the wrist camera first
"""
from __future__ import annotations

import dataclasses
import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from spar.backends.realsense import RealSenseCamera
from spar.backends.xarm import CameraMount, XArmBackend, XArmParams
from spar.config import ConfigError, SparConfig, resolve_path
from spar.geometry import make_T

_CAMERA_KEYS = {"serial", "mount", "width", "height", "fps", "depth_width", "depth_height", "downsample", "frames",
                "min_depth_m", "max_depth_m", "prior_xyz_m", "prior_rpy_rad", "depth_exposure_us", "rectify"}
_DRIVER_KEYS = _CAMERA_KEYS - {"serial", "mount", "prior_xyz_m", "prior_rpy_rad", "rectify"}
MAX_DEPTH_BIAS_M = 0.02  # a larger measured bias means a bad calibration, not a sensor offset


def real_section(cfg: SparConfig) -> Dict[str, Any]:
    """The validated `real:` section."""
    r = cfg.real
    if not r:
        raise ConfigError("this config has no `real:` section (arm, cameras, calibration_file)")
    unknown = sorted(set(r) - {"arm", "cameras", "calibration_file", "home", "x5", "parcels", "wrist_look",
                       "board_reference", "robot_note", "knowledge_dirs", "draw", "table_xy_m"})
    if unknown:
        raise ConfigError(f"real: unknown keys {unknown}")
    arm = dict(r.get("arm") or {})
    if "ip" not in arm:
        raise ConfigError("real.arm.ip is required")
    fields = {f.name for f in dataclasses.fields(XArmParams)}
    unknown = sorted(set(arm) - fields - {"ip"})
    if unknown:
        raise ConfigError(f"real.arm: unknown keys {unknown}; allowed: {sorted(fields | {'ip'})}")
    cams = r.get("cameras") or {}
    if "side" not in cams:
        raise ConfigError("real.cameras.side is required")
    for name, c in cams.items():
        unknown = sorted(set(c) - _CAMERA_KEYS)
        if unknown or "serial" not in c or c.get("mount") not in ("base", "flange"):
            raise ConfigError(f"real.cameras.{name}: needs serial and mount (base|flange); unknown keys {unknown}")
    x5 = r.get("x5")
    if x5 is not None:
        from spar.backends.x5_xarm import X5Settings
        fields = {f.name for f in dataclasses.fields(X5Settings)}
        unknown = sorted(set(x5) - fields)
        if unknown:
            raise ConfigError(f"real.x5: unknown keys {unknown}; allowed: {sorted(fields)}")
    return {"arm": arm, "cameras": cams, "calibration_file": r.get("calibration_file"), "home": r.get("home"),
            "x5": x5, "board_reference": r.get("board_reference")}


def arm_params(cfg: SparConfig) -> XArmParams:
    arm = real_section(cfg)["arm"]
    return XArmParams(**{k: v for k, v in arm.items() if k != "ip"})


def connect_arm(cfg: SparConfig):
    """The arm's SDK handle: UFACTORY's XArmAPI, or the Topstar X5 behind the same interface when the cell config
    has a `real.x5:` section (spar.backends.x5_xarm)."""
    real = real_section(cfg)
    if real["x5"] is not None:
        from spar.backends.x5_xarm import X5Settings, X5XArmAPI
        try:
            return X5XArmAPI.connect(real["arm"]["ip"], X5Settings(**real["x5"]))
        except ImportError as e:
            raise RuntimeError("the Topstar SDK (xapi) is not installed; install its wheel "
                               "(xapi-3.3.8-cp310-cp310-linux_aarch64.whl, Python 3.10)") from e
    from xarm.wrapper import XArmAPI
    arm = XArmAPI(real_section(cfg)["arm"]["ip"], is_radian=True)
    if not arm.connected:
        raise RuntimeError(f"cannot connect to the arm at {real_section(cfg)['arm']['ip']}")
    return arm


def make_camera(spec: Dict[str, Any], **overrides) -> RealSenseCamera:
    kw = {k: v for k, v in spec.items() if k in _DRIVER_KEYS}
    kw.update(overrides)
    if spec.get("rectify"):  # the colour stream has lens distortion (D555)
        from spar_real.cameras import RectifiedRealSenseCamera
        return RectifiedRealSenseCamera(str(spec["serial"]), **kw)
    return RealSenseCamera(str(spec["serial"]), **kw)


def prior_T(spec: Dict[str, Any]) -> Optional[np.ndarray]:
    """Nominal T_parent_camera from the config (e.g. the camera bracket's drawing), or None."""
    if "prior_xyz_m" not in spec:
        return None
    return make_T(Rotation.from_euler("xyz", spec.get("prior_rpy_rad", [0, 0, 0])).as_matrix(), spec["prior_xyz_m"])


# ------------------------------------------------------------------------------------------- calibration file
def save_calibration(path, cameras: Dict[str, Dict[str, Any]], extra: Optional[Dict[str, Any]] = None) -> Dict:
    """cameras: {name: {serial, parent, T_parent_camera (4x4), depth_bias_m, stats...}}."""
    now = datetime.datetime.now().astimezone()
    doc = {"calibration_id": now.strftime("cal_%Y%m%d_%H%M%S"), "created": now.isoformat(timespec="seconds"),
           "cameras": {}, **(extra or {})}
    for name, c in cameras.items():
        c = dict(c)
        c["T_parent_camera"] = np.asarray(c["T_parent_camera"], float).round(7).tolist()
        doc["cameras"][name] = c
    p = resolve_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(_plain(doc), sort_keys=False))
    return doc


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def load_calibration(path) -> Dict[str, Any]:
    p = resolve_path(path)
    if not p.exists():
        raise FileNotFoundError(f"no calibration file at {p}; run `spar-real calibrate` first")
    doc = yaml.safe_load(p.read_text())
    for c in doc["cameras"].values():
        c["T_parent_camera"] = np.asarray(c["T_parent_camera"], float)
    return doc


def depth_bias_of(entry: Dict[str, Any]) -> float:
    """The measured depth bias of a calibrated camera (subtracted from its depth images)."""
    bias = float(entry.get("depth_bias_m") or 0.0)
    if abs(bias) > MAX_DEPTH_BIAS_M:
        raise ValueError(f"depth bias {bias * 1000:.1f} mm is implausible; recalibrate")
    return bias


# ---------------------------------------------------------------------------------------------------- backend
def build_backend(cfg: SparConfig, arm=None, calibrated: bool = True) -> Tuple[XArmBackend, Optional[Dict]]:
    """Connect the arm and the cameras and return (backend, calibration document).

    With `calibrated=False` (used by the calibration itself) cameras get their nominal pose from the config, or
    the identity; observations made that way are not metric in the base frame.
    """
    real = real_section(cfg)
    cal = None
    if calibrated:
        if not real["calibration_file"]:
            raise ConfigError("real.calibration_file is required")
        cal = load_calibration(real["calibration_file"])
    mounts = {}
    for name, spec in real["cameras"].items():
        if cal is not None:
            entry = cal["cameras"].get(name)
            if entry is None:
                raise ConfigError(f"camera {name} is not in the calibration file; recalibrate")
            if str(entry["serial"]) != str(spec["serial"]) or entry["parent"] != spec["mount"]:
                raise ConfigError(f"calibration of camera {name} is for serial {entry['serial']} on the "
                                  f"{entry['parent']}, the config says {spec['serial']} on the {spec['mount']}")
            T, cal_id, bias = entry["T_parent_camera"], cal["calibration_id"], depth_bias_of(entry)
        else:
            T, cal_id, bias = prior_T(spec), "nominal", 0.0
            T = np.eye(4) if T is None else T
        mounts[name] = CameraMount(make_camera(spec), spec["mount"], T, cal_id, bias)
    arm = arm or connect_arm(cfg)
    backend = XArmBackend(arm, mounts, arm_params(cfg), cfg.robot.workspace_bounds_m)
    shift = arm_registration_shift_m(cal)
    if shift is not None:
        register_flange_cameras(backend, shift)
    return backend, cal


def arm_registration_shift_m(cal: Optional[Dict]) -> Optional[np.ndarray]:
    """How far (base frame, m) the fixed camera was moved when it was registered to the arm's TCP
    (`spar_real.fingertips --apply`), in total; None when it was not."""
    side = ((cal or {}).get("cameras") or {}).get("side") or {}
    reg = (side.get("stats") or {}).get("registered_to_arm")
    if not reg:
        return None
    return np.asarray(reg.get("total_shift_mm", reg["shift_mm"]), float) / 1000.0


def register_flange_cameras(backend: XArmBackend, shift_m: np.ndarray) -> None:
    """Move what the cameras on the arm see by the fixed camera's registration shift (base frame), so that both
    agree with the arm's TCP. Both cameras were calibrated together against the world; the fixed one was then
    moved onto the arm's reported frame. The arm's offset is a translation in the base frame (J7-independent,
    2026-12-05), so the wrist camera gets the same translation. Without it, on 2026-12-05 the wrist camera put tape
    on the table 2.4-2.6 cm off in x from the fixed camera, and a look before a grasp measured beside the grasp."""
    shift_m = np.asarray(shift_m, float)
    orig = backend._camera_frame

    def frame(name: str, T_base_flange: np.ndarray):
        f = orig(name, T_base_flange)
        if backend.mounts[name].parent != "base":
            T = np.array(f.T_base_camera, float)
            T[:3, 3] += shift_m
            f = dataclasses.replace(f, T_base_camera=T)
        return f

    backend._camera_frame = frame


def side_view_dir_xy(backend: XArmBackend) -> list:
    """Horizontal direction the side camera looks along, in the base frame (perception.view_dir_xy)."""
    z = backend.mounts["side"].T_parent_camera[:2, 2]
    return (z / (np.linalg.norm(z) + 1e-12)).round(4).tolist()


def default_calibration_path(cfg: SparConfig) -> Path:
    return resolve_path(real_section(cfg)["calibration_file"] or "calibration/calibration.yaml")
