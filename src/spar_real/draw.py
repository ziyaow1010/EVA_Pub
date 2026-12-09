"""Drawing with a pen held along the tool axis, tip down, on a flat surface under it (a whiteboard or paper on the
table). Moves; asks first unless --yes. Never commands the gripper: the pen stays held.

    python -m spar_real.draw --config CFG touch --at 0.33 0.0 [--at X Y ...]   find the surface by feel
    python -m spar_real.draw --config CFG house --center 0.33 0.0 [--size-mm 80] [--up=-x]
    python -m spar_real.draw --config CFG face --center 0.32 0.0 [--size-mm 105]       a cubist-style face
    python -m spar_real.draw --config CFG lines strokes.json [--touch-first]     [[[x, y], ...], ...] (m, base)
    python -m spar_real.draw --config CFG lines strokes.json --preview          no motion: the lines over the camera
    python -m spar_real.draw --config CFG svg art.svg [--preview] [--touch-first]   line art centred on the board
                                                                                (outputs/draw/board.json), see lineart
    python -m spar_real.draw --config CFG home                                  when in doubt: alarm cleared, lift, HOME

A drawing starts from HOME (or anywhere): one joint move into the posture the config's `draw` section gives (the
X5's arm angle and configuration flags, worked out ahead of time), above the first point; straight lines from
there keep it; HOME again at the end. Anything failing on the way: the alarm cleared, the tool lifted, HOME.

The cameras put a board's surface within about 5 mm and a held pen's tip within about 1 cm along the tool axis: not
enough to put ink on a board without crushing the tip. `touch` finds the height by feel: the tool comes down in one
slow straight line (2 mm/s) while the joint torques are read (about 110 per second), and the arm stops as soon as
they change. Only the joints a vertical force at the pen's tip turns are watched (from the arm's Jacobian; on the
X5 in the drawing pose mostly J4, the elbow: about 0.3 N m per N, then J2 and J3). Each is compared with itself
1-2 s before (means over 0.1 s now and over that second) and with the trend free air gives it over the height
(see ContactWatch). The noise of that change is learned during 2 s of steady motion after the first 2.3 s, so the
descent must start at least 10 mm above the surface. The touch records where it felt the pen (the joint past its
limit, about 3 N on a felt tip): a steady force, so a steady height, within about 0.3 mm. Where the pen first met
the board is not: the joints' free-air ripple (about 7 counts) moved every estimate of it by up to 3 mm. The pen
draws 0.5 mm above the felt height.

Readings at rest are no use for this: after every stop the joints' friction leaves 20-60 counts of torque that
differ from stop to stop (2026-12-05: a descent in 1 mm steps "felt" contact 3 cm above the board, three times).

The surface's TCP heights at the touched points are kept in outputs/draw/surface.json (a plane through three or more
points). Touches add up there, each replacing any within 1 cm, and `house` and `lines` draw on the surface they span:
at each point, a plane fitted to the touches weighted by their nearness. A board touched once at a few spread points
therefore needs no more touches (each leaves a dot of ink) while the pen stays where it was in the fingers; touch
again (`touch --fresh`) after it was regripped or pushed, on the next drawing's own lines.

2026-12-05, X5, a whiteboard marker on a thin whiteboard: touches 10 cm apart on the flat board differed by up to
3 mm in the arm's height (the arm's own error), smoothly. A house drawn from 0.1 mm below to 1.2 mm above the felt
heights came out with solid lines.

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
TOUCH_GLOBAL_SPEED_PERCENT = 30   # the X5's global speed during a touch. Its slowest line is 5 % of it: at 100 % the
                                  # 2 mm/s descent ran at 4.8 mm/s, met the board before the noise was learned and
                                  # stopped only at the hard limit, pushing the pen's tip in (2026-12-05)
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
INK_ABOVE_FELT_M = 0.0005  # the pen draws this far above where the touch felt it (pressing about 3 N there, 1-6 N)
FORCE_JOINT_FRAC = 0.2     # joints watched: those a vertical tip force turns at least this much of the most
BACKOFF_M = 0.003          # straight up after the stop
MAX_TILT_DEG = 5.0         # the tool must point straight down
PRESS_M = 0.0005           # how much deeper than the touched drawing height (negative: lighter). 2026-12-05: 0 left
                           # gaps in a face drawn in another posture than the touches (fixed: touches per posture)
LIFT_M = 0.010             # above the surface between strokes
NEXT_START_M = 0.012       # later touches start this far above the previous contact
KNOWN_START_M = 0.015      # a first touch starts this far above a surface touched before (another posture, a regrip)
NEXT_RANGE_M = 0.020       # and go at most this far down
SURFACE_FILE = "outputs/draw/surface.json"
BOARD_FILE = "outputs/draw/board.json"   # {"corners_base_xy": [[x, y] x4], "plane_z": z}: from the fixed camera's image
PREVIEW_FILE = "outputs/draw/preview.png"
BOARD_PLANE_Z = -0.2427                  # the board's top in the fixed camera's base frame (2026-12-05, 2 mm board)
STALE_S = 3600.0
MAX_PLANE_TILT_DEG = 4.0  # a wrong touch tilts the plane more; 2026-12-05 three real touches in the arm-angle-60 posture: 2.4 deg (the arm's own error)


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


# ------------------------------------------------------------------------------------------------- surface
def fit_surface(points: Sequence[Sequence[float]]) -> np.ndarray:
    """[a, b, c] of TCP z = a + b x + c y through the touched points (flat for fewer than three)."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return np.array([P[:, 2].mean(), 0.0, 0.0])
    return np.linalg.lstsq(np.c_[np.ones(len(P)), P[:, :2]], P[:, 2], rcond=None)[0]


NEAR_M = 0.02              # touches this close count fully in the surface's local plane; farther ones less


def surface_z_at(points: Sequence[Sequence[float]], x: float, y: float) -> float:
    """The drawing height at (x, y): a plane fitted to the touched points, each weighted 1 / (1 + (d / NEAR_M)^2)
    by its distance d (flat for fewer than three)."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return float(P[:, 2].mean())
    w = 1.0 / (1.0 + (np.hypot(P[:, 0] - x, P[:, 1] - y) / NEAR_M) ** 2)
    A = np.c_[np.ones(len(P)), P[:, 0] - x, P[:, 1] - y] * np.sqrt(w)[:, None]
    return float(np.linalg.lstsq(A, P[:, 2] * np.sqrt(w), rcond=None)[0][0])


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


def _arc(cx, cy, rx, ry, a0, a1, n):
    a = np.radians(np.linspace(a0, a1, n))
    return np.c_[cx + rx * np.cos(a), cy + ry * np.sin(a)]


def _cubist_face_2():
    """A frontal face: a lopsided outline, a round eye and a triangle eye at different heights, a long angled nose,
    a zigzag mouth, hatching on one cheek, a neck."""
    outline = np.array([(-0.55, 0.95), (0.35, 1.0), (0.85, 0.55), (0.9, -0.1), (0.6, -0.75), (0.1, -1.0),
                        (-0.5, -0.8), (-0.85, -0.2), (-0.8, 0.45), (-0.55, 0.95)])
    eye_l = _arc(-0.38, 0.38, 0.2, 0.2, 0, 360, 16)
    pupil_l = _arc(-0.38, 0.38, 0.06, 0.06, 0, 360, 8)
    eye_r = np.array([(0.2, 0.15), (0.6, 0.25), (0.35, 0.45), (0.2, 0.15)])
    brow = np.array([(-0.62, 0.68), (-0.15, 0.62), (0.1, 0.78), (0.65, 0.6)])
    nose = np.array([(0.02, 0.6), (-0.12, -0.15), (0.18, -0.22)])
    mouth = np.array([(-0.4, -0.5), (-0.25, -0.4), (-0.1, -0.55), (0.05, -0.4), (0.2, -0.55), (0.35, -0.45)])
    hatch = [np.array([(0.45 + 0.12 * k, -0.05), (0.3 + 0.12 * k, -0.35)]) for k in range(3)]
    neck = [np.array([(-0.25, -0.92), (-0.3, -1.35)]), np.array([(0.25, -0.9), (0.3, -1.35)])]
    return [outline, eye_l, pupil_l, eye_r, brow, nose, mouth] + hatch + neck


def cubist_face(center_xy: Sequence[float], size_m: float = 0.10, up: str = "-x", style: int = 1) -> List[np.ndarray]:
    """An original cubist-style face (one half in profile, one half frontal: an almond eye, a side eye, a split down
    the middle, a cheek plane, two strands of hair) as polylines in the base frame, its bounding box (about size_m
    across) centred on `center_xy`. Drawn on 2026-12-05 at 0.108 m."""
    right = _arc(0.0, 0.0, 0.9, 1.0, 90, -94, 22)
    profile = np.array([(-0.3, -0.92), (-0.42, -0.72), (-0.62, -0.62), (-0.46, -0.52), (-0.64, -0.42), (-0.5, -0.3),
                        (-0.56, -0.18), (-1.0, -0.06), (-0.62, 0.40), (-0.66, 0.58), (-0.5, 0.85), (0.0, 1.0)])
    almond = np.vstack([_arc(0.40, 0.12, 0.24, 0.30, 140, 40, 8), _arc(0.40, 0.48, 0.24, 0.30, -40, -140, 8)[1:]])
    hair = []
    for k, off in enumerate((0.14, 0.28)):
        a = np.radians(np.linspace(95, 15, 14))
        w = 0.035 * np.sin(np.linspace(0, 4 * np.pi, 14) + k)
        hair.append(np.c_[(0.9 + off + w) * np.cos(a), (1.0 + off + w) * np.sin(a)])
    uv = _cubist_face_2() if style == 2 else [np.vstack([right, profile]), np.vstack([almond, almond[:1]]), _arc(0.40, 0.30, 0.08, 0.08, 0, 360, 14),
          np.array([(-0.20, 0.42), (-0.46, 0.30), (-0.20, 0.18)]), _arc(-0.29, 0.30, 0.05, 0.05, 0, 360, 10),
          np.array([(0.10, 0.55), (0.40, 0.62), (0.70, 0.52)]), np.array([(-0.02, -0.50), (0.18, -0.44), (0.42, -0.56)]),
          np.array([(0.05, 1.0), (-0.02, 0.62), (0.10, 0.05), (-0.06, -0.40), (0.02, -0.99)]),
          np.array([(0.50, -0.05), (0.80, -0.26), (0.46, -0.32), (0.50, -0.05)])] + hair
    allp = np.vstack(uv)
    mid, span = (allp.min(0) + allp.max(0)) / 2, float(np.ptp(allp, 0).max())
    upv = np.array(UP[up])
    rightv = np.array([upv[1], -upv[0]])
    c = np.asarray(center_xy, float)
    k = size_m / span
    return [np.array([c + k * (u - mid[0]) * rightv + k * (v - mid[1]) * upv for u, v in line]) for line in uv]


def house_touch_points(strokes: Sequence[np.ndarray]) -> List[Tuple[float, float]]:
    """Three points on the house's own lines (two bottom corners, the roof's top), spread for a plane."""
    walls, roof = strokes[0], strokes[1]
    return [tuple(walls[1]), tuple(walls[2]), tuple(roof[1])]


def spread_touch_points(strokes: Sequence[np.ndarray]) -> List[Tuple[float, float]]:
    """Three of the drawing's own vertices spread as far as they go (the two farthest apart, then the one farthest
    from the line through them): touches there span its plane, and their dots of ink fall on its lines."""
    P = np.unique(np.round(np.vstack(strokes), 6), axis=0)
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    i, j = np.unravel_index(int(np.argmax(D)), D.shape)
    d = P[j] - P[i]
    k = int(np.argmax(np.abs(d[0] * (P[:, 1] - P[i, 1]) - d[1] * (P[:, 0] - P[i, 0]))))
    return [tuple(P[i]), tuple(P[j]), tuple(P[k])]


# ------------------------------------------------------------------------------------------------- moves
class X5Line:
    """A straight TCP line on the X5 (spar.backends.x5_xarm) that returns at once and can be stopped mid-way."""

    def __init__(self, backend, posture: Optional[Tuple[float, Sequence[int]]] = None):
        self.b, self.arm = backend, backend.arm
        self.c = backend.arm.client
        # (arm angle deg, configuration flags) the drawing keeps; None: the arm's present ones
        self.posture = (float(posture[0]), tuple(int(f) for f in posture[1])) if posture else None

    def _pose_cfg(self, Tf: np.ndarray, q0: Sequence[float]):
        from spar.backends.x5_xarm import T_to_pose_x5
        if self.posture is not None:
            return T_to_pose_x5(Tf) + [self.posture[0], 0.0, 0.0], self.posture[1]
        pose0, cfg = self.c.fk(q0)
        return T_to_pose_x5(Tf) + list(pose0[6:9]), cfg

    def joint_to(self, T_tcp: np.ndarray, speed_rad_s: float = np.radians(120)) -> None:
        """A joint move (not a straight line) to T_tcp in the drawing posture: how the drawing starts from HOME or
        from anywhere else. Raises when there is no solution or the arm does not get there."""
        from spar.geometry import invert_T
        Tf = np.asarray(T_tcp) @ invert_T(self.b._T_ctrl_tcp)
        q0 = self.c.joints()
        pose, cfg = self._pose_cfg(Tf, q0)
        q, why = self.arm._ik_checked(pose, cfg, q0, Tf)
        if q is None:
            raise RuntimeError(f"no joint solution in the drawing posture at {np.round(T_tcp[:3, 3], 4).tolist()}: {why}")
        n = len(self.arm.S.joint_limits_deg)
        code = self.arm.set_servo_angle(angle=list(q[:n]), speed=speed_rad_s, mvacc=np.radians(100), is_radian=False,
                                        wait=True, timeout=60.0)
        if code != 0:
            raise RuntimeError(f"joint move into the drawing posture failed (code {code}, alarms {self.c.alarms()})")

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

    def global_speed(self, percent: int) -> int:
        """Set the controller's global speed (and the vel % mapping with it); returns the one before."""
        self.wait_still()
        before = int(self.arm.S.speed_percent)
        self.c.set_speed(int(percent))
        self.arm.S.speed_percent = int(percent)
        return before

    def unreachable(self, T_tcp: np.ndarray) -> Optional[str]:
        """Why a straight line cannot end at T_tcp (the arm angle and configuration kept), or None. No motion."""
        from spar.geometry import invert_T
        Tf = np.asarray(T_tcp) @ invert_T(self.b._T_ctrl_tcp)
        q0 = self.c.joints()
        pose, cfg = self._pose_cfg(Tf, q0)
        q, why = self.arm._ik_checked(pose, cfg, q0, Tf)
        return None if q is not None else why

    def arrived(self) -> bool:
        st = self.c.state()
        if st["alarm"] or not st["enable"]:
            raise RuntimeError(f"the arm stopped: {st}, alarms {self.c.alarms()}")
        return bool(st["in_pos"])


class Pen:
    """The arm with a pen held along the tool axis, tip down."""

    def __init__(self, backend, read: Callable[[], np.ndarray], line=None, joints: Optional[Sequence[int]] = None,
                 say: Callable[[str], None] = print, upright: bool = False):
        """upright: the tool will be turned straight down by a joint move first (from HOME, tilted ~5 deg)."""
        self.b, self.read, self.say = backend, read, say
        self.line = line if line is not None else X5Line(backend)
        T = backend.tcp_T_base()
        if not upright and tilt_deg(T[:3, :3]) > MAX_TILT_DEG:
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
              speed_mm_s: float = TOUCH_SPEED_MM_S, backoff_m: float = BACKOFF_M) -> Dict:
        """Come down from z_start at (x, y) in one slow line until the pen touches (stops there) or the line ends
        max_descent_m lower. Returns the TCP height of first contact; the TCP ends BACKOFF_M above where it stopped."""
        if self.joints is None:
            raise RuntimeError("the joints to watch are not known")
        self.over(x, y, z_start)
        z_floor = z_start - max_descent_m
        reach = getattr(self.line, "unreachable", None)
        while reach is not None and z_floor < z_start - 0.012 and reach(self.T(x, y, z_floor)):
            z_floor += 0.002                                 # the deepest the arm reaches here (near the base, J4)
        watch = ContactWatch(self.joints)
        slow = getattr(self.line, "global_speed", None)
        before = slow(TOUCH_GLOBAL_SPEED_PERCENT) if slow else None
        try:
            return self._touch_down(x, y, z_floor, max_descent_m, speed_mm_s, watch, backoff_m)
        finally:
            if before is not None:
                slow(before)

    def _touch_down(self, x, y, z_floor, max_descent_m, speed_mm_s, watch, backoff_m=BACKOFF_M) -> Dict:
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
            res["detect_z"] = watch.z[watch.at]
            res["tcp_z"] = res["detect_z"] + INK_ABOVE_FELT_M
            res["change_at_stop"] = np.round(watch.change[watch.at], 1).tolist()
        self.go(x, y, stop_z + backoff_m)
        return res

    def check(self, strokes: Sequence[np.ndarray], points: Sequence[Sequence[float]],
              press_m: float = PRESS_M) -> List[Tuple[float, float, float, str]]:
        """Every point of the drawing, at its drawing height and lifted, that the arm cannot reach (no motion).
        2026-12-05: points 26 cm from the X5's base, tool down at the board, needed J4 past its limit margin."""
        bad = []
        for line in strokes:
            for i, (x, y) in enumerate(line):
                z = surface_z_at(points, x, y)
                for zz in ((z - press_m, z + LIFT_M) if i in (0, len(line) - 1) else (z - press_m,)):
                    why = self.line.unreachable(self.T(x, y, zz))
                    if why:
                        bad.append((float(x), float(y), float(zz), why))
        return bad

    def draw(self, strokes: Sequence[np.ndarray], points: Sequence[Sequence[float]], press_m: float = PRESS_M) -> None:
        """Each line: over its start, down, along it, up; the heights from the touched points."""
        def z(x, y):
            return surface_z_at(points, x, y)

        for i, line in enumerate(strokes):
            x0, y0 = line[0]
            self.over(x0, y0, z(x0, y0) + LIFT_M)
            for x, y in line:
                self.go(x, y, z(x, y) - press_m)
            x1, y1 = line[-1]
            self.go(x1, y1, z(x1, y1) + LIFT_M)
            self.say(f"  line {i + 1}/{len(strokes)} drawn")
        p = self.where()
        self.go(p[0], p[1], p[2] + 0.04)


# ------------------------------------------------------------------------------------------------- files
def save_surface(path: Path, touches: Sequence[Dict], R: np.ndarray, fresh: bool = False,
                 posture: Optional[Sequence] = None) -> Dict:
    """Keep the touches that found the surface, with those already in the file (unless `fresh`) that are more than
    1 cm from every new one."""
    new = [t for t in touches if t.get("found")]
    old = []
    posture = _posture_key(posture)
    if not fresh and path.exists() and _posture_key(json.loads(path.read_text()).get("posture")) == posture:
        old = [t for t in json.loads(path.read_text()).get("touches", []) if t.get("found")
               and all(np.hypot(t["xy"][0] - n["xy"][0], t["xy"][1] - n["xy"][1]) > 0.01 for n in new)]
    keep = old + new
    pts = [[*t["xy"], t["tcp_z"]] for t in keep]
    doc = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "created_s": time.time(), "points": pts,
           "plane": fit_surface(pts).tolist() if pts else None, "tool_R": np.asarray(R).tolist(), "touches": keep,
           "posture": posture}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1))
    return doc


def _posture_key(posture) -> Optional[list]:
    """The posture the touches were made in, comparable: [arm angle rounded, [flags]], or None."""
    if not posture:
        return None
    return [round(float(posture[0]), 1), [int(f) for f in posture[1]]]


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
def x5_home(b, q_home_rad: Sequence[float], say: Callable[[str], None] = print, lift_m: float = 0.03) -> int:
    """When in doubt, back to HOME (the operator, 2026-12-05): clear an alarm, lift the tool straight up, then a
    joint move to the config's HOME. Never touches the gripper. Returns the joint move's code (0: at HOME)."""
    from spar_real.onepass import HOME_JOINT_ACC_RAD_S2, HOME_JOINT_SPEED_RAD_S, joint_home
    b.fault = None
    b.enable_motion()
    ok = True
    if lift_m > 0:
        T = b.tcp_T_base()
        T[2, 3] += lift_m
        ok, _ = b.servo_to(T, 0.002, 0.05, 3000, True)
    if lift_m > 0 and not ok:
        say("could not lift straight up; going HOME by joints from here")
        b.fault = None
        b.enable_motion()
    code = joint_home(b, list(q_home_rad), HOME_JOINT_SPEED_RAD_S, HOME_JOINT_ACC_RAD_S2)
    say("at HOME" if code == 0 else f"HOME not reached (code {code})")
    return code


def preview(cfg, strokes: Sequence[np.ndarray], board_path: Path, out_png: Path) -> Optional[float]:
    """The planned lines and the board's corners drawn over the fixed camera's image (no motion). Returns the
    closest any line comes to the board's edge, in m (negative: off the board), or None without a board file."""
    import cv2
    from spar_real.cell import build_backend
    b, _ = build_backend(cfg, calibrated=True)
    try:
        m = b.mounts["side"]
        cam = m.camera.start()
        try:
            c = cam.capture_native()
        finally:
            cam.stop()
    finally:
        b.close()
    board = json.loads(board_path.read_text()) if board_path.exists() else None
    z = float(board.get("plane_z", BOARD_PLANE_Z)) if board else BOARD_PLANE_Z
    K, Tinv = c.K_native, np.linalg.inv(m.T_parent_camera)

    def px(xy):
        q = Tinv @ np.r_[xy[0], xy[1], z, 1.0]
        return np.array([K.fx * q[0] / q[2] + K.cx, K.fy * q[1] / q[2] + K.cy])

    img = cv2.cvtColor(c.rgb_native, cv2.COLOR_RGB2BGR)
    shapes = [np.array([px(p) for p in line]) for line in strokes]
    corners = np.array(board["corners_base_xy"], float) if board else None
    allpx = np.vstack(shapes + ([np.array([px(p) for p in corners])] if corners is not None else []))
    lo = np.maximum(allpx.min(0) - 40, 0).astype(int)
    hi = np.minimum(allpx.max(0) + 40, [img.shape[1], img.shape[0]]).astype(int)
    S = 3
    big = cv2.resize(img[lo[1]:hi[1], lo[0]:hi[0]], None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)

    def draw(P, colour, closed):
        cv2.polylines(big, [((P - lo) * S).astype(np.int32)], closed, colour, 2)

    edge = None
    if corners is not None:
        draw(np.array([px(p) for p in corners]), (0, 0, 255), True)
        poly = corners.astype(np.float32).reshape(-1, 1, 2)
        edge = min(cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in np.vstack(strokes))
    for P in shapes:
        draw(P, (200, 80, 0), False)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), big)
    return edge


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
    ap.add_argument("--speed-percent", type=int, default=None, help="global speed (default: the config's draw "
                                                                     "speed_percent, else 30)")
    ap.add_argument("--surface", default=SURFACE_FILE)
    ap.add_argument("--board", default=BOARD_FILE, help="the board's corners, for --preview")
    ap.add_argument("--stay", action="store_true", help="after drawing, stay above the board (default: back HOME)")
    ap.add_argument("--from-z", type=float, default=None, help="TCP z (m) to start the first touch from (default: "
                                                               "where it is); at least 1 cm above the surface")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("home", help="when in doubt: clear an alarm, lift 3 cm straight up, joint move HOME")
    t = sub.add_parser("touch")
    t.add_argument("--at", nargs=2, type=float, action="append", metavar=("X", "Y"), required=True)
    t.add_argument("--max-descent-mm", type=float, default=60.0)
    t.add_argument("--fresh", action="store_true", help="forget the touches made before (the pen was regripped)")
    for name in ("house", "face", "lines", "svg"):
        d = sub.add_parser(name)
        d.add_argument("--press-mm", type=float, default=1000 * PRESS_M)
        d.add_argument("--touch-first", action="store_true", help="touch on the drawing's own lines first")
        d.add_argument("--max-descent-mm", type=float, default=60.0)
        d.add_argument("--fresh", action="store_true", help="with --touch-first: forget earlier touches (pen regripped)")
        d.add_argument("--preview", action="store_true", help="no motion: draw the lines over the fixed camera's "
                                                              f"image ({PREVIEW_FILE}) and check them against the board")
        if name == "face":
            d.add_argument("--style", type=int, choices=(1, 2), default=1)
        if name in ("house", "face"):
            d.add_argument("--center", nargs=2, type=float, required=True, metavar=("X", "Y"))
            d.add_argument("--size-mm", type=float, default=80.0 if name == "house" else 105.0)
            d.add_argument("--up", choices=sorted(UP), default="-x")
        else:
            d.add_argument("file")
        if name == "svg":
            d.add_argument("--margin-mm", type=float, default=25.0, help="from the board's edge")
            d.add_argument("--height-mm", type=float, default=None, help="at most this tall (default: fill the board)")
    a = ap.parse_args(argv)
    t_start = time.monotonic()
    cfg = SparConfig.from_yaml(a.config)
    surf_path = resolve_path(a.surface)
    ask = (lambda q: True) if a.yes else (lambda q: input(f"{q} [y/N] ").strip().lower() in ("y", "yes"))
    dcfg = cfg.real.get("draw") or {}
    speed = a.speed_percent if a.speed_percent is not None else int(dcfg.get("speed_percent", 30))
    q_home = (cfg.real.get("home") or {}).get("joints_rad")

    if a.cmd == "home":
        if not ask("Clear any alarm, lift the tool 3 cm straight up, then joint move HOME?"):
            return 1
        b = _connect(cfg, speed)
        try:
            return 0 if x5_home(b, q_home) == 0 else 6
        finally:
            b.close()

    strokes: List[np.ndarray] = []
    if a.cmd == "house":
        strokes = house(a.center, a.size_mm / 1000.0, a.up)
    elif a.cmd == "face":
        strokes = cubist_face(a.center, a.size_mm / 1000.0, a.up, a.style)
    elif a.cmd == "lines":
        strokes = [np.asarray(line, float) for line in json.loads(Path(a.file).read_text())]
    elif a.cmd == "svg":
        from spar_real.lineart import strokes_on_board
        board_path = resolve_path(a.board)
        if not board_path.exists():
            print(f"no board file {board_path}: the drawing is placed on the board's corners")
            return 4
        strokes, info = strokes_on_board(a.file, json.loads(board_path.read_text()), a.margin_mm / 1000.0,
                                         a.height_mm / 1000.0 if a.height_mm else None)
        print(f"{a.file}: {info['lines']} lines, {info['points']} points, {100 * info['height_m']:.1f} x "
              f"{100 * info['width_m']:.1f} cm, about {info['seconds']:.0f} s to draw")
    if getattr(a, "preview", False):
        out = resolve_path(PREVIEW_FILE)
        edge = preview(cfg, strokes, resolve_path(a.board), out)
        lo, hi = np.vstack(strokes).min(0), np.vstack(strokes).max(0)
        print(f"{len(strokes)} lines within x {lo[0]:.3f}..{hi[0]:.3f}, y {lo[1]:+.3f}..{hi[1]:+.3f}; " +
              ("no board file" if edge is None else f"closest to the board's edge {100 * edge:.1f} cm") + f" -> {out}")
        return 0
    at = a.at if a.cmd == "touch" else (house_touch_points(strokes) if a.touch_first and a.cmd == "house" else
                                        spread_touch_points(strokes) if a.touch_first else [])
    plan = []
    if at:
        plan.append("touch the surface at " + ", ".join(f"({x:.3f}, {y:+.3f})" for x, y in at))
    if strokes:
        lo, hi = np.vstack(strokes).min(0), np.vstack(strokes).max(0)
        plan.append(f"draw {len(strokes)} lines within x {lo[0]:.3f}..{hi[0]:.3f}, y {lo[1]:+.3f}..{hi[1]:+.3f}")
    if not ask(f"With the pen held tip-down, at {speed} % speed: " + "; then ".join(plan) + "?"):
        print("cancelled")
        return 1

    b = _connect(cfg, speed)
    try:
        rc = _session(b, a, dcfg, strokes, at, surf_path, q_home)
    except Exception as e:
        print(f"failed: {e}")
        if q_home:
            print("when in doubt, back to HOME")
            x5_home(b, q_home)
        rc = 6
    finally:
        b.close()
    print(f"total {time.monotonic() - t_start:.0f} s")
    return rc


def _drawable(pen: "Pen", strokes, doc: Optional[Dict], press_m: float) -> int:
    """0, or why the drawing cannot go on the touched surface: no touches near it (4) or out of reach (5)."""
    if not doc or not doc.get("points"):
        print("no touched surface: touch first (--touch-first)")
        return 4
    P = np.asarray(doc["points"])
    far = max(float(np.min(np.hypot(P[:, 0] - x, P[:, 1] - y))) for x, y in np.vstack(strokes))
    reach = 0.10 if len(P) >= 3 else 0.08              # three touches make a plane (within 0.12 mm, 2026-12-05)
    if far > reach:
        print(f"part of the drawing is {100 * far:.0f} cm from every touch: touch on its lines first (--touch-first)")
        return 4
    bad = pen.check(strokes, doc["points"], press_m)
    if bad:
        print(f"{len(bad)} points out of reach, e.g. {np.round(bad[0][:3], 4).tolist()}: {bad[0][3]}")
        return 5
    return 0


def _session(b, a, dcfg: Dict, strokes, at, surf_path: Path, q_home) -> int:
    """Checks first; into the drawing posture by one joint move (from HOME or anywhere); touches; the lines; HOME."""
    posture = (float(dcfg["arm_angle_deg"]), dcfg["cfg"]) if "arm_angle_deg" in dcfg else None
    line = X5Line(b, posture)
    pen = Pen(b, X5JointTorque(b.arm), line=line, upright=posture is not None)
    known = load_surface(surf_path) if surf_path.exists() else None    # any touches, for where to start touching
    doc = known if known and not getattr(a, "fresh", False) else None
    if doc is not None and _posture_key(doc.get("posture")) != _posture_key(posture):
        # the arm's own height error differs from posture to posture by a few mm (2026-12-05: gaps in the lines)
        print("the surface was touched in another posture: touching again, on the drawing's own lines")
        doc = None
    if strokes and doc is None and not at:
        at = spread_touch_points(strokes)
        a.fresh = True
    press = getattr(a, "press_mm", 1000 * PRESS_M) / 1000.0
    if strokes and not at:
        t = time.monotonic()
        rc = _drawable(pen, strokes, doc, press)
        print(f"checked in {time.monotonic() - t:.1f} s")
        if rc:
            return rc
    if posture is not None:
        x0, y0 = at[0] if at else strokes[0][0]
        z_app = (surface_z_at(known["points"], x0, y0) + float(dcfg.get("approach_above_m", 0.09))) if known \
            else pen.where()[2]
        T = pen.T(x0, y0, z_app)
        why = line.unreachable(T)
        if why:
            print(f"cannot start above ({x0:.3f}, {y0:+.3f}) in the drawing posture: {why}")
            return 5
        p = pen.where()
        if p[2] < z_app - 0.005:                        # near the surface: straight up first
            pen.go(p[0], p[1], z_app)
        print(f"joint move into the drawing posture (arm angle {posture[0]:.0f}), "
              f"TCP {np.round(T[:3, 3], 3).tolist()}")
        line.joint_to(T)
    pen.joints = x5_force_joints(b)
    print(f"watching J{', J'.join(str(j + 1) for j in pen.joints)} (a vertical force at the tip turns them)")
    if at:
        z0 = a.from_z if a.from_z is not None else \
            surface_z_at(known["points"], *at[0]) + KNOWN_START_M if known else pen.where()[2]
        touches, rng = [], a.max_descent_mm / 1000.0
        if known and a.from_z is None:
            rng = min(rng, KNOWN_START_M + 0.015)   # a surface touched before: within 1.5 cm of it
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
        doc = save_surface(surf_path, touches, pen.R, fresh=getattr(a, "fresh", False), posture=posture)
        if not all(t["found"] for t in touches):
            return 2
        print(f"surface: {len(doc['points'])} points {np.round(doc['points'], 4).tolist()}, tilted "
              f"{plane_tilt_deg(doc['plane']):.2f} deg -> {surf_path}")
        if plane_tilt_deg(doc["plane"]) > MAX_PLANE_TILT_DEG:
            print(f"the touched surface is tilted more than {MAX_PLANE_TILT_DEG} deg: a touch was wrong; not drawing")
            return 3
        if strokes:
            rc = _drawable(pen, strokes, load_surface(surf_path), press)
            if rc:
                return rc
    if strokes:
        # the drawing is placed by the caller: look first (--preview: over the fixed camera's image, inside the
        # board's corners, centred unless asked otherwise); this checks only the touches and the reach
        t = time.monotonic()
        pen.draw(strokes, load_surface(surf_path)["points"], press)
        print(f"drawn in {time.monotonic() - t:.0f} s")
        if q_home and not a.stay:
            x5_home(b, q_home, lift_m=0.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
