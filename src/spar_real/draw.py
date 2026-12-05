"""Drawing with a pen held along the tool axis, tip down, on a flat surface under it (a whiteboard or paper on the
table). Moves; asks first unless --yes. Never commands the gripper: the pen stays held.

    python -m spar_real.draw --config CFG touch --at 0.33 0.0 [--at X Y ...]   find the surface by feel
    python -m spar_real.draw --config CFG house --center 0.33 0.0 [--size-mm 80] [--up=-x]
    python -m spar_real.draw --config CFG lines strokes.json                     [[[x, y], ...], ...] (m, base)

The cameras put a board's surface within about 5 mm and a held pen's tip within about 1 cm along the tool axis: not
enough to put ink on a board without crushing the tip. `touch` finds the height by feel: the tool comes down in one
slow straight line (2 mm/s) while the joint torques are read (about 110 per second), and the arm stops as soon as
they change. Only the joints a vertical force at the pen's tip turns are watched (from the arm's Jacobian; on the
X5 in the drawing pose mostly J4, the elbow: about 0.3 N m per N, then J2 and J3). Each is compared with itself
1-2 s before (means over 0.1 s now and over that second) and with the trend free air gives it over the height
(see ContactWatch). The noise of that change is learned during 2 s of steady motion after the first 2.3 s, so the
descent must start at least 10 mm above the surface. The height of first contact is taken back where the change
began.

Readings at rest are no use for this: after every stop the joints' friction leaves 20-60 counts of torque that
differ from stop to stop (2026-12-05: a descent in 1 mm steps "felt" contact 3 cm above the board, three times).

The surface's TCP heights at the touched points are kept in outputs/draw/surface.json (a plane through three or more
points); `house` and `lines` draw on that plane, pressing the pen 1 mm into it. They hold only while the pen stays
where it was in the fingers: touch again after it was regripped or pushed.

2026-12-05, X5, a whiteboard marker on a thin whiteboard: the touches stopped 1-2 mm past first contact (each left
a dot of ink), at three points 4 mm apart in the arm's height over 12 cm of a flat board (the arm's own error). A
house drawn 1 mm into that plane came out with solid lines.

The Topstar X5's joint torques are read with its library's XGetAllAxisTorque (not wrapped by the Python SDK): seven
integers in the controller's units, live only while the servo is on. 2026-12-05: noise at rest about 1 count
(standard deviation); in a 3 mm/s straight descent, the 0.1 s change over 0.3-0.6 s stayed within 4 counts on J3,
16 on J4, 25 on J2.
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

TOUCH_SPEED_MM_S = 2.0
SETTLE_S = 1.0             # after the descent starts: the acceleration's torques
NOW_S = 0.1                # the change: the mean over the last NOW_S
BASE_S = (1.0, 2.0)        # against the mean this far back (its older end not before SETTLE_S)
MIN_BASE_S = 0.3
LEARN_S = 2.0              # then the change's noise is learned, and the torques' mean
K_NOISE = 4.0              # a joint's limit: K_NOISE standard deviations of its change in free air,
K_PEAK = 2.0               # or K_PEAK times its largest change while learning, whichever is more
MIN_COUNTS = 12.0          # but at least this (controller units): 2 s of free air can look calmer than it is
MAX_COUNTS = 40.0          # and at most this
HARD_COUNTS = 60.0         # any joint this far from its free-air mean (2026-12-05: gravity moves J2 by 0.8 counts per
                           # mm of height, J4 by 0.3; fitting that from 2 s of drifting readings does worse)
PERSIST = 3                # readings in a row past a limit
MAIN_FRAC = 0.7            # and the joint the force turns most (watched first) past this fraction of its own limit:
                           # 2026-12-05, J2 alone drifted past its limit in free air while J4 stayed still
ONSET = 0.25
FORCE_JOINT_FRAC = 0.2     # joints watched: those a vertical tip force turns at least this much of the most
BACKOFF_M = 0.003          # straight up after the stop
MAX_TILT_DEG = 5.0         # the tool must point straight down
PRESS_M = 0.001            # how far the drawing pen is pressed into the touched surface (a felt tip: 1-3 N)
LIFT_M = 0.010             # above the surface between strokes
NEXT_START_M = 0.012       # later touches start this far above the previous contact
NEXT_RANGE_M = 0.020       # and go at most this far down
SURFACE_FILE = "outputs/draw/surface.json"
STALE_S = 3600.0
MAX_PLANE_TILT_DEG = 2.0   # a board lying on the table: touches that make it steeper are wrong


# ------------------------------------------------------------------------------------------------- joint torque
def _xapi_library() -> str:
    """The Topstar library the SDK has loaded (the same instance, so its handles are valid)."""
    try:
        for line in Path("/proc/self/maps").read_text().splitlines():
            if line.endswith("/xapi.so"):
                return line.split()[-1]
    except OSError:
        pass
    import xapi
    on_arm = platform.machine().startswith(("aarch64", "arm"))
    for p in sorted(glob.glob(os.path.join(os.path.dirname(xapi.__file__), "libs", "*", "*", "xapi.so"))):
        if (os.sep + "arm" + os.sep in p) == on_arm:
            return p
    raise RuntimeError("the Topstar xapi library was not found")


class X5JointTorque:
    """Live joint torques of a Topstar X5 behind spar.backends.x5_xarm (controller units; servo on)."""

    def __init__(self, arm):
        client = getattr(arm, "client", None)
        if client is None or not hasattr(client, "h"):
            raise NotImplementedError("joint torques are read on the Topstar X5 only (spar.backends.x5_xarm)")
        self.h = int(client.h)
        self.n = len(arm.S.joint_limits_deg)
        self.lib = ctypes.CDLL(_xapi_library())
        f = self.lib.XGetAllAxisTorque
        f.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
        f.restype = ctypes.c_int

    def __call__(self) -> np.ndarray:
        now, other = (ctypes.c_int32 * 9)(), (ctypes.c_int32 * 9)()
        code = self.lib.XGetAllAxisTorque(self.h, now, other)
        if code != 0:
            raise RuntimeError(f"XGetAllAxisTorque failed: {code}")
        return np.array(now[:self.n], float)


def vertical_force_joints(fk_tip: Callable[[np.ndarray], np.ndarray], q: Sequence[float],
                          frac: float = FORCE_JOINT_FRAC) -> List[int]:
    """Indices of the joints a vertical force at the tip turns (|d tip_z / d q_j| at least `frac` of the largest), the
    most turned first: tau = J^T F, so for F along z each joint gets F times its column's z part."""
    q = np.asarray(q, float)
    dz = []
    for j in range(len(q)):
        d = np.zeros_like(q)
        d[j] = 0.05
        dz.append(abs(fk_tip(q + d)[2] - fk_tip(q - d)[2]))
    dz = np.array(dz)
    return [int(j) for j in np.argsort(-dz) if dz[j] >= frac * dz.max()]


@dataclass
class ContactWatch:
    """Streaming contact judge for one slow straight descent: add (t since the move was sent, TCP z, torques).

    Contact is either of, on any watched joint, PERSIST readings in a row:
    - its change (mean over the last NOW_S against the mean BASE_S back) past its limit, learned in free air;
    - its distance from its free-air mean past HARD_COUNTS (from its first readings while learning, then from its
      mean while learning). A force that builds slowly keeps the change small but this distance growing.
    After learning, the first watched joint (the one the force turns most) must also have changed by MAIN_FRAC of
    its limit."""
    joints: Sequence[int]
    t: List[float] = field(default_factory=list)
    z: List[float] = field(default_factory=list)
    tau: List[np.ndarray] = field(default_factory=list)
    change: List[Optional[np.ndarray]] = field(default_factory=list)
    limit: Optional[np.ndarray] = None
    trend: Optional[np.ndarray] = None
    ref: Optional[np.ndarray] = None
    over: int = 0
    at: Optional[int] = None

    @property
    def learned_at(self) -> float:
        return SETTLE_S + BASE_S[0] + MIN_BASE_S + LEARN_S

    def add(self, t: float, z: float, tau: Sequence[float]) -> bool:
        self.t.append(float(t))
        self.z.append(float(z))
        self.tau.append(np.asarray(tau, float))
        if t < SETTLE_S + BASE_S[0] + MIN_BASE_S:
            self.change.append(None)
            return False
        tt = np.asarray(self.t)
        T = np.asarray(self.tau)[:, list(self.joints)]
        now = T[tt > t - NOW_S].mean(0)
        d = now - T[(tt > max(SETTLE_S, t - BASE_S[1])) & (tt <= t - BASE_S[0])].mean(0)
        self.change.append(d)
        if self.ref is None:
            self.ref = T[(tt >= SETTLE_S) & (tt <= SETTLE_S + MIN_BASE_S)].mean(0)
        if t < self.learned_at:
            big = np.any(np.abs(d) >= HARD_COUNTS) or np.any(np.abs(now - self.ref) >= HARD_COUNTS)
        else:
            if self.limit is None:
                D = np.array([c for c in self.change if c is not None])
                self.limit = np.clip(np.maximum(K_NOISE * D.std(0), K_PEAK * np.abs(D).max(0)), MIN_COUNTS,
                                     MAX_COUNTS)
                self.trend = T[(tt >= SETTLE_S) & (tt < self.learned_at - 1.0)].mean(0)  # not its last second
            off = now - self.trend
            big = ((np.any(np.abs(d) >= self.limit) or np.any(np.abs(off) >= HARD_COUNTS))
                   and abs(d[0]) >= MAIN_FRAC * self.limit[0])
        self.over = self.over + 1 if big else 0
        if self.over >= PERSIST:
            self.at = len(self.t) - 1
            return True
        return False

    def onset_z(self) -> Optional[float]:
        """TCP z where the force began: the change on the joint that stopped it, from where it was ONSET of its size
        at the stop up to the stop, fitted with a straight line in time (a force building at a steady rate) and
        followed back to zero."""
        if self.at is None:
            return None
        d_at = self.change[self.at]
        lim = self.limit if self.limit is not None else np.full(len(d_at), HARD_COUNTS)
        j = int(np.argmax(np.abs(d_at) / lim))
        i = self.at
        while i > 0 and self.change[i - 1] is not None and abs(self.change[i - 1][j]) > ONSET * abs(d_at[j]):
            i -= 1
        t_at = self.t[self.at]
        if self.at - i >= 3:
            tt = np.array(self.t[i:self.at + 1])
            dd = np.array([self.change[k][j] for k in range(i, self.at + 1)]) * np.sign(d_at[j])
            a, b = np.polyfit(tt, dd, 1)
            t_on = -b / a if a > 0 else self.t[i]
            t_on = float(np.clip(t_on, self.t[i] - (t_at - self.t[i]), t_at))
        else:
            t_on = self.t[i]
        k = int(np.clip(np.searchsorted(self.t, t_on - NOW_S / 2), 0, len(self.z) - 1))
        return self.z[k]


# ------------------------------------------------------------------------------------------------- surface
def fit_surface(points: Sequence[Sequence[float]]) -> np.ndarray:
    """[a, b, c] of TCP z = a + b x + c y through the touched points (flat for fewer than three)."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return np.array([P[:, 2].mean(), 0.0, 0.0])
    return np.linalg.lstsq(np.c_[np.ones(len(P)), P[:, :2]], P[:, 2], rcond=None)[0]


def plane_tilt_deg(plane: Sequence[float]) -> float:
    return float(np.degrees(np.arctan(np.hypot(plane[1], plane[2]))))


def surface_z(plane: Sequence[float], x: float, y: float) -> float:
    return float(plane[0] + plane[1] * x + plane[2] * y)


def vertical_R(R0: np.ndarray) -> np.ndarray:
    """The tool pointing straight down, its x axis as close to R0's as that allows (yaw kept)."""
    z = np.array([0.0, 0.0, -1.0])
    x = R0[:, 0] - (R0[:, 0] @ z) * z
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def tilt_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(-R[2, 2], -1.0, 1.0))))


# ------------------------------------------------------------------------------------------------- shapes
UP = {"-x": (-1.0, 0.0), "+x": (1.0, 0.0), "-y": (0.0, -1.0), "+y": (0.0, 1.0)}


def house(center_xy: Sequence[float], size_m: float = 0.08, up: str = "-x") -> List[np.ndarray]:
    """A simple house (walls, roof with eaves, door, window) as polylines in the base frame, its bounding box centred
    on `center_xy`. `up` is the base direction of the drawing's top: -x (toward the robot) reads upright for
    someone standing in front of the robot and facing it."""
    s, h = size_m, size_m / 2
    e, r, d, w = 0.1 * s, 0.5 * s, 0.12 * s, 0.09 * s
    wu, wv = 0.25 * s, 0.2 * s
    uv = [
        [(-h, h), (-h, -h), (h, -h), (h, h)],                                    # walls (the roof closes the top)
        [(-h - e, h), (0.0, h + r), (h + e, h), (-h - e, h)],                    # roof
        [(-d, -h), (-d, -h + 0.45 * s), (d, -h + 0.45 * s), (d, -h)],            # door
        [(wu - w, wv - w), (wu + w, wv - w), (wu + w, wv + w), (wu - w, wv + w), (wu - w, wv - w)],  # window
    ]
    allp = np.array([p for line in uv for p in line])
    mid = (allp.min(0) + allp.max(0)) / 2
    upv = np.array(UP[up])
    right = np.array([upv[1], -upv[0]])
    c = np.asarray(center_xy, float)
    return [np.array([c + (u - mid[0]) * right + (v - mid[1]) * upv for u, v in line]) for line in uv]


def house_touch_points(strokes: Sequence[np.ndarray]) -> List[Tuple[float, float]]:
    """Three points on the house's own lines (two bottom corners, the roof's top), spread for a plane."""
    walls, roof = strokes[0], strokes[1]
    return [tuple(walls[1]), tuple(walls[2]), tuple(roof[1])]


# ------------------------------------------------------------------------------------------------- moves
class X5Line:
    """A straight TCP line on the X5 (spar.backends.x5_xarm) that returns at once and can be stopped mid-way."""

    def __init__(self, backend):
        self.b, self.arm = backend, backend.arm
        self.c = backend.arm.client

    def wait_still(self, timeout_s: float = 5.0) -> None:
        t = time.monotonic()
        while not self.c.state()["in_pos"] and time.monotonic() - t < timeout_s:
            time.sleep(0.05)
        time.sleep(0.3)

    def start(self, T_tcp: np.ndarray, speed_mm_s: float) -> None:
        from spar.geometry import invert_T
        if not self.b._in_workspace(T_tcp) or not self.b._allowed("move", T_tcp):
            raise RuntimeError(f"line to {np.round(T_tcp[:3, 3], 4).tolist()} refused")
        self.wait_still()
        q, pose, cfg, why, line = self.arm._solve(np.asarray(T_tcp) @ invert_T(self.b._T_ctrl_tcp),
                                                  self.arm.S.max_joint_change_deg)
        if q is None or not line:
            raise RuntimeError(f"no straight line there: {why or 'only a joint move'}")
        acc = self.arm.S.acc_percent
        self.c.movl(pose, cfg, self.arm._vel(speed_mm_s, self.arm.S.full_linear_speed_mm_s), acc, acc)

    def stop(self) -> None:
        self.c.stop()

    def arrived(self) -> bool:
        st = self.c.state()
        if st["alarm"] or not st["enable"]:
            raise RuntimeError(f"the arm stopped: {st}, alarms {self.c.alarms()}")
        return bool(st["in_pos"])


class Pen:
    """The arm with a pen held along the tool axis, tip down."""

    def __init__(self, backend, read: Callable[[], np.ndarray], line=None, joints: Optional[Sequence[int]] = None,
                 say: Callable[[str], None] = print):
        self.b, self.read, self.say = backend, read, say
        self.line = line if line is not None else X5Line(backend)
        T = backend.tcp_T_base()
        if tilt_deg(T[:3, :3]) > MAX_TILT_DEG:
            raise RuntimeError(f"the tool is tilted {tilt_deg(T[:3, :3]):.1f} deg from straight down")
        self.R = vertical_R(T[:3, :3])
        self.joints = list(joints) if joints is not None else None

    def where(self) -> np.ndarray:
        return self.b.tcp_T_base()[:3, 3]

    def T(self, x: float, y: float, z: float) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = self.R, [x, y, z]
        return T

    def go(self, x: float, y: float, z: float) -> None:
        ok, _ = self.b.servo_to(self.T(x, y, z), 0.002, 0.05, 3000, True)
        if not ok:
            raise RuntimeError(f"not reached: TCP {np.round([x, y, z], 4).tolist()}")

    def over(self, x: float, y: float, z: float) -> None:
        """To (x, y) at height z: straight up first when lower, then across, then straight down."""
        p = self.where()
        if p[2] < z - 0.0005:
            self.go(p[0], p[1], z)
            p = self.where()
        if np.hypot(p[0] - x, p[1] - y) > 0.0005:
            self.go(x, y, max(z, p[2]))
        if self.where()[2] > z + 0.0005:
            self.go(x, y, z)

    def touch(self, x: float, y: float, z_start: float, max_descent_m: float,
              speed_mm_s: float = TOUCH_SPEED_MM_S) -> Dict:
        """Come down from z_start at (x, y) in one slow line until the pen touches (stops there) or the line ends
        max_descent_m lower. Returns the TCP height of first contact; the TCP ends BACKOFF_M above where it stopped."""
        if self.joints is None:
            raise RuntimeError("the joints to watch are not known")
        self.over(x, y, z_start)
        z_floor = z_start - max_descent_m
        watch = ContactWatch(self.joints)
        self.line.start(self.T(x, y, z_floor), speed_mm_s)
        t0, n, hit = time.monotonic(), 0, False
        try:
            while True:
                t = time.monotonic() - t0
                if watch.add(t, float(self.where()[2]), self.read()):
                    self.line.stop()
                    hit = True
                    break
                n += 1
                if t > 0.5 and n % 10 == 0 and self.line.arrived():
                    break
                if t > 2.0 * 1000 * max_descent_m / speed_mm_s + 10.0:
                    self.line.stop()
                    raise RuntimeError("the descent did not end in time: stopped")
        except BaseException:
            self.line.stop()
            raise
        self.line.wait_still()
        stop_z = float(self.where()[2])
        res = {"found": hit, "xy": [x, y], "stop_z": stop_z, "floor_z": z_floor, "joints": [j + 1 for j in self.joints],
               "limit": None if watch.limit is None else watch.limit.round(1).tolist(),
               "samples": {"t": watch.t, "z": watch.z, "tau": np.round(watch.tau, 1).tolist()}}
        if hit:
            res["tcp_z"] = watch.onset_z()
            res["change_at_stop"] = np.round(watch.change[watch.at], 1).tolist()
            res["detect_z"] = watch.z[watch.at]
        self.go(x, y, stop_z + BACKOFF_M)
        return res

    def draw(self, strokes: Sequence[np.ndarray], plane: Sequence[float], press_m: float = PRESS_M) -> None:
        for i, line in enumerate(strokes):
            x0, y0 = line[0]
            self.over(x0, y0, surface_z(plane, x0, y0) + LIFT_M)
            for x, y in line:
                self.go(x, y, surface_z(plane, x, y) - press_m)
            x1, y1 = line[-1]
            self.go(x1, y1, surface_z(plane, x1, y1) + LIFT_M)
            self.say(f"  line {i + 1}/{len(strokes)} drawn")
        p = self.where()
        self.go(p[0], p[1], p[2] + 0.04)


# ------------------------------------------------------------------------------------------------- files
def save_surface(path: Path, touches: Sequence[Dict], R: np.ndarray) -> Dict:
    pts = [[*t["xy"], t["tcp_z"]] for t in touches if t["found"]]
    doc = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "created_s": time.time(), "points": pts,
           "plane": fit_surface(pts).tolist() if pts else None, "tool_R": np.asarray(R).tolist(),
           "touches": [{k: v for k, v in t.items()} for t in touches]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))
    return doc


def load_surface(path: Path, say: Callable[[str], None] = print) -> Dict:
    if not path.exists():
        raise RuntimeError(f"no touched surface in {path}: run `touch` first")
    doc = json.loads(path.read_text())
    if not doc.get("plane"):
        raise RuntimeError(f"{path} has no surface: the last touch found nothing")
    if time.time() - doc.get("created_s", 0) > STALE_S:
        say(f"warning: the surface was touched at {doc['created']}; touch again if the pen was regripped")
    return doc


# ------------------------------------------------------------------------------------------------- CLI
def _connect(cfg, speed_percent: int):
    from spar_real.cell import build_backend
    cfg.real["x5"]["speed_percent"] = int(speed_percent)
    cfg.real["arm"]["motion_type"] = 0                  # straight lines: a joint move between two poses bends the path
    b, _ = build_backend(cfg, calibrated=False)
    b.enable_motion()
    return b


def x5_force_joints(backend, tip_below_tcp_m: float = 0.09) -> List[int]:
    """The X5's joints a vertical force at the pen's tip turns, in its present pose."""
    from spar.backends.x5_xarm import pose_to_T_x5
    arm = backend.arm
    n = len(arm.S.joint_limits_deg)
    q_all = np.array(arm.client.joints(), float)
    off = np.asarray(backend._T_ctrl_tcp, float) @ np.array([0.0, 0.0, tip_below_tcp_m, 1.0])  # in the controller's flange

    def fk_tip(q):
        qq = q_all.copy()
        qq[:n] = q
        T = pose_to_T_x5(arm.client.fk(list(qq))[0][:6])
        return (T @ off)[:3]

    return vertical_force_joints(fk_tip, q_all[:n])


def main(argv=None) -> int:
    from spar.config import SparConfig, resolve_path
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--yes", action="store_true", help="do not ask before moving")
    ap.add_argument("--speed-percent", type=int, default=30)
    ap.add_argument("--surface", default=SURFACE_FILE)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("touch")
    t.add_argument("--at", nargs=2, type=float, action="append", metavar=("X", "Y"), required=True)
    t.add_argument("--from-z", type=float, default=None, help="TCP z (m) to start the first descent from "
                                                              "(default: where it is)")
    t.add_argument("--max-descent-mm", type=float, default=60.0)
    t.add_argument("--add", action="store_true", help="add to the touched surface (replacing points within 1 cm)")
    for name in ("house", "lines"):
        d = sub.add_parser(name)
        d.add_argument("--press-mm", type=float, default=1000 * PRESS_M)
        d.add_argument("--touch-first", action="store_true", help="touch on the drawing's own lines first")
        d.add_argument("--max-descent-mm", type=float, default=60.0)
        if name == "house":
            d.add_argument("--center", nargs=2, type=float, required=True, metavar=("X", "Y"))
            d.add_argument("--size-mm", type=float, default=80.0)
            d.add_argument("--up", choices=sorted(UP), default="-x")
        else:
            d.add_argument("file")
    a = ap.parse_args(argv)
    cfg = SparConfig.from_yaml(a.config)
    surf_path = resolve_path(a.surface)
    ask = (lambda q: True) if a.yes else (lambda q: input(f"{q} [y/N] ").strip().lower() in ("y", "yes"))

    strokes: List[np.ndarray] = []
    if a.cmd == "house":
        strokes = house(a.center, a.size_mm / 1000.0, a.up)
    elif a.cmd == "lines":
        strokes = [np.asarray(line, float) for line in json.loads(Path(a.file).read_text())]
    at = a.at if a.cmd == "touch" else (house_touch_points(strokes) if a.touch_first and a.cmd == "house" else
                                        [tuple(strokes[0][0])] if a.touch_first else [])
    plan = []
    if at:
        plan.append("touch the surface at " + ", ".join(f"({x:.3f}, {y:+.3f})" for x, y in at))
    if strokes:
        lo, hi = np.vstack(strokes).min(0), np.vstack(strokes).max(0)
        plan.append(f"draw {len(strokes)} lines within x {lo[0]:.3f}..{hi[0]:.3f}, y {lo[1]:+.3f}..{hi[1]:+.3f}")
    if not ask("With the pen held tip-down: " + "; then ".join(plan) + "?"):
        print("cancelled")
        return 1

    b = _connect(cfg, a.speed_percent)
    try:
        pen = Pen(b, X5JointTorque(b.arm), joints=x5_force_joints(b))
        print(f"watching J{', J'.join(str(j + 1) for j in pen.joints)} (a vertical force at the tip turns them)")
        if at:
            touches, z0, rng = [], (a.from_z if getattr(a, "from_z", None) is not None else pen.where()[2]), \
                a.max_descent_mm / 1000.0
            for x, y in at:
                print(f"touch at ({x:.3f}, {y:+.3f}) from TCP z {1000 * z0:.1f} mm, at most {1000 * rng:.0f} mm down")
                res = pen.touch(x, y, z0, rng)
                touches.append(res)
                print(f"  limits {res['limit']} (J{', J'.join(map(str, res['joints']))})")
                if not res["found"]:
                    print(f"  nothing felt down to TCP z {1000 * res['stop_z']:.1f} mm: stopped")
                    break
                print(f"  contact at TCP z {1000 * res['tcp_z']:.2f} mm (felt at {1000 * res['detect_z']:.2f}, "
                      f"stopped at {1000 * res['stop_z']:.2f}; change {res['change_at_stop']})")
                z0, rng = res["tcp_z"] + NEXT_START_M, NEXT_RANGE_M
            if getattr(a, "add", False) and surf_path.exists():
                old = [t for t in json.loads(surf_path.read_text()).get("touches", []) if t.get("found")
                       and min(np.hypot(t["xy"][0] - x, t["xy"][1] - y) for x, y in at) > 0.01]
                touches = old + touches
            doc = save_surface(surf_path, touches, pen.R)
            if not all(t["found"] for t in touches):
                return 2
            print(f"surface: {np.round(doc['points'], 4).tolist()}, tilted {plane_tilt_deg(doc['plane']):.2f} deg "
                  f"-> {surf_path}")
            if plane_tilt_deg(doc["plane"]) > MAX_PLANE_TILT_DEG:
                print(f"the touched surface is tilted more than {MAX_PLANE_TILT_DEG} deg: a touch was wrong; not drawing")
                return 3
        if strokes:
            doc = load_surface(surf_path)
            pen.draw(strokes, doc["plane"], a.press_mm / 1000.0)
    finally:
        b.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
