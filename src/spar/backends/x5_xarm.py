"""The Topstar (拓斯达) X5 controller seen through the subset of UFACTORY's `xarm.wrapper.XArmAPI` that SPAR's real
cell uses, so `XArmBackend` and everything above it (agents, skills, calibration, RSI recording) run on a
TM004-850-X5 arm unchanged. Selected by a `real.x5:` section in the cell config (`spar_real.cell.connect_arm`).

Facts relied on (checked on the TM004-850-X5 with a TRI100 cabinet, xmotion v5.6.x, xapi 3.3.8, 2026-10/11):

- Poses are [x, y, z (mm), a, b, c (deg)] with R = Rz(c) Ry(b) Rx(a) about fixed axes: UFACTORY's roll/pitch/yaw
  convention in degrees. They are converted to mm / rad here. The world origin is on the J2 (shoulder) axis; the
  table under the base is below z = 0.
- Joints: `Joint` j1..j6 plus external axes e1..e3; J7 is `e1`. `get_servo_angle` reports seven joints (rad).
- A Cartesian point's `pose.e1` is the arm angle of the seven-joint arm (its redundancy), not J7. Every Cartesian
  move keeps it at its current value, so callers never see the redundancy.
- The controller is commanded in its world frame (uf 0) and flange frame (tf 0): `tcp_offset` is zero and SPAR's
  TCP (`real.arm.tcp_in_flange_m`) is applied by `XArmBackend` in software. Nothing stored on the controller changes.
- `wait_move_done` can return before the arm has stopped: arrival is decided here by polling the joints against
  the inverse-kinematics solution of the target.
- The controller's real joint limits can be tighter than the URDF's (J4 refused at 135.3 deg on the 2026-11-25 arm):
  `joint_limits_deg` holds the ones that apply, and a target outside them (minus a margin) is refused before it
  is sent.
- Grippers: "dh485" (a DH-Robotics gripper on the controller's RS-485 port, Modbus RTU, sent through Lua
  `ComSend`; a `ComRecv` read raises controller alarm 301, so there is no feedback), "do" (one digital output), or
  "none". Without feedback a closed gripper reports `gripper_held_pulse` (an object between the fingers).

What differs from an xArm, and how it is mapped:

- Speeds. The X5 has no mm/s: a move runs at global speed % x the move's vel %. `set_position(speed=mm/s)` and
  `set_servo_angle(speed=rad/s)` become vel % from `full_linear_speed_mm_s` / `full_joint_speed_rad_s` (the speeds
  at 100 % x 100 %), capped at 100 %; the global speed is `speed_percent`.
- Blending. `set_position(radius=..., wait=False)` is executed as a stopping move that waits for arrival (no
  blending; `get_is_moving()` is then False).
- Errors. A target with no solution, outside the joint limits or needing a large joint jump is refused before
  moving and reported as controller error 22 (in `RECOVERABLE_ERRORS`: cleared, "not reached"). An alarm or a
  dropped servo enable during a move stops the arm and is reported as error 1 (not recoverable: `XArmBackend`
  latches a fault). An emergency-stop alarm is never reset from here.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.geometry import make_T

log = logging.getLogger("spar.x5")

MODE_NAMES = {2: "AUTO", 3: "MANUAL", 5: "DEBUG", 100: "AUTOCMD"}
ESTOP_ALARMS = frozenset({"201"})  # 系统急停 (system emergency stop)
# TM004-850-X5 joint limits (deg) J1..J7 from its URDF; J4 is tighter on the controller (see `X5Settings`)
TM004_LIMITS_DEG = [[-175, 175], [-130, 130], [-175, 175], [-140, 140], [-175, 175], [-125, 125], [-175, 175]]
ERR_UNREACHABLE = 22  # an xArm "pose not reachable" code: XArmBackend clears it and reports "not reached"
ERR_ALARM = 1  # anything else: XArmBackend latches a fault

__all__ = ["X5Client", "X5Settings", "X5XArmAPI", "pose_to_T_x5", "T_to_pose_x5"]


def pose_to_T_x5(pose: Sequence[float]) -> np.ndarray:
    """X5 pose [x, y, z (mm), a, b, c (deg), ...] -> 4x4 in metres."""
    p = np.asarray(pose[:6], float)
    return make_T(Rotation.from_euler("xyz", p[3:6], degrees=True).as_matrix(), p[:3] / 1000.0)


def T_to_pose_x5(T: np.ndarray) -> List[float]:
    """4x4 in metres -> X5 pose [x, y, z (mm), a, b, c (deg)]."""
    abc = Rotation.from_matrix(T[:3, :3]).as_euler("xyz", degrees=True)
    return [*(T[:3, 3] * 1000.0).tolist(), *abc.tolist()]


class X5Client:
    """The part of Topstar's `xapi` used here, with plain Python types. Joints are [j1..j6, e1, e2, e3] in degrees
    (J7 = e1); poses are [x, y, z, a, b, c, e1, e2, e3] (mm, deg; e1 = arm angle) of the flange in the world frame.
    Tests replace this class with a fake of the same methods."""

    def __init__(self, handle: int, x5_module):
        self.h = handle
        self.x5 = x5_module

    @classmethod
    def connect(cls, ip: str, link_timeout_s: int = 2, retries: int = 5) -> "X5Client":
        import xapi.api as x5  # Topstar SDK wheel (xapi-3.3.8-cp310-cp310-linux_aarch64.whl, Python 3.10 only)
        return cls(x5.connect(ip, link_timeout_s, retries), x5)

    def _joint(self, q: Sequence[float]):
        q = list(q) + [0.0] * (9 - len(q))
        return self.x5.Joint(j1=q[0], j2=q[1], j3=q[2], j4=q[3], j5=q[4], j6=q[5], e1=q[6], e2=q[7], e3=q[8])

    @staticmethod
    def _q(j) -> List[float]:
        return [j.j1, j.j2, j.j3, j.j4, j.j5, j.j6, j.e1, j.e2, j.e3]

    def _point(self, pose: Sequence[float], cfg: Sequence[int]):
        p = list(pose) + [0.0] * (9 - len(pose))
        return self.x5.Point(pose=self.x5.Pose(x=p[0], y=p[1], z=p[2], a=p[3], b=p[4], c=p[5], e1=p[6], e2=p[7],
                                               e3=p[8]), uf=0, tf=0, cfg=tuple(cfg))

    @staticmethod
    def _pose(pt) -> Tuple[List[float], Tuple[int, ...]]:
        p = pt.pose
        return [p.x, p.y, p.z, p.a, p.b, p.c, p.e1, p.e2, p.e3], tuple(pt.cfg)

    def version(self) -> str:
        return str(self.x5.get_version(self.h))

    def joints(self) -> List[float]:
        return self._q(self.x5.get_cjoint(self.h))

    def fk(self, q: Sequence[float]) -> Tuple[List[float], Tuple[int, ...]]:
        return self._pose(self.x5.cnvrt_p(self.h, self._joint(q), 0, 0))

    def ik(self, pose: Sequence[float], cfg: Sequence[int], near_q: Sequence[float]) -> List[float]:
        return self._q(self.x5.cnvrt_j(self.h, self._point(pose, cfg), 0, self._joint(near_q)))

    def state(self) -> Dict[str, int]:
        s = self.x5.get_system_state(self.h)
        return {k: int(getattr(s, k)) for k in ("run", "mode", "in_pos", "alarm", "remote", "link", "enable",
                                                 "cmd_que")}

    def alarms(self) -> List[Dict[str, Any]]:
        return list(self.x5.get_system_alarm_info(self.h) or [])

    def move_state(self) -> int:
        """0: the current motion command is running, 1: finished, 2: no command."""
        return int(self.x5.get_cur_move_state(self.h))

    def reset(self) -> None:
        self.x5.reset(self.h)

    def set_remote(self, on: bool) -> None:
        self.x5.set_remote(self.h, on)

    def set_mode(self, mode: int) -> None:
        self.x5.set_system_mode(self.h, mode)

    def enable_servo(self, on: bool) -> None:
        self.x5.enable_servo(self.h, on)

    def set_speed(self, percent: int) -> None:
        self.x5.set_speed(self.h, int(percent))

    def stop(self) -> None:
        self.x5.stop(self.h)

    def movl(self, pose: Sequence[float], cfg: Sequence[int], vel: int, acc: int, dec: int) -> None:
        add = self.x5.MovPointAdd(vel=int(vel), acc=int(acc), dec=int(dec), cnt=-1)  # cnt=-1: stop exactly there
        self.x5.movl(self.h, self._point(pose, cfg), add)

    def movj(self, q: Sequence[float], vel: int, acc: int, dec: int) -> None:
        add = self.x5.MovPointAdd(vel=int(vel), acc=int(acc), dec=int(dec), cnt=-1)
        self.x5.movj(self.h, self._joint(q), add)

    @staticmethod
    def _one(r) -> int:
        return int(r[0] if isinstance(r, (list, tuple)) else r)

    def get_do(self, index: int) -> int:
        return self._one(self.x5.get_do(self.h, index, 1))

    def set_do(self, index: int, value: int) -> None:
        self.x5.set_do(self.h, index, int(value))

    def lua(self, cmd: str) -> None:
        """One Lua statement on the controller (its RS-485 port: ComInit / ComSend)."""
        self.x5.execute_lua(self.h, cmd)

    def disconnect(self) -> None:
        self.x5.disconnect(self.h)


@dataclass
class X5Settings:
    """`real.x5:` in the cell config. Only what the X5 needs beyond `real.arm` (which stays `XArmParams`)."""
    system_mode: int = 3  # 3 MANUAL (moves under API control on this cell), 100 AUTOCMD
    speed_percent: int = 30  # global speed %
    full_linear_speed_mm_s: float = 100.0  # TCP speed at 100 % x 100 % (rough: 20 % x 20 % measured ~4 mm/s)
    full_joint_speed_rad_s: float = 1.0  # joint speed at 100 % x 100 % (estimate)
    min_vel_percent: int = 5
    acc_percent: int = 30
    # straight-line moves whose target flange z (mm, base frame) is below this go at most slow_vel_percent: the
    # last approach to a grasp near the table is slow, everything above it at the full speed (None: off)
    slow_below_flange_z_mm: Optional[float] = None
    slow_vel_percent: int = 40
    # a straight-line move replaced by a joint move (no straight line within the limits) goes at most this vel %:
    # its joints can turn far for a short TCP path (J1 overspeed alarm at 100 %, 2026-11-25)
    joint_fallback_vel_percent: int = 30
    joint_limits_deg: List[List[float]] = field(default_factory=lambda: [list(l) for l in TM004_LIMITS_DEG])
    joint_limit_margin_deg: float = 3.0
    max_joint_change_deg: float = 90.0  # a straight-line move turning one joint further is refused (configuration flip)
    arrive_tol_deg: float = 0.05
    still_s: float = 0.5  # the arm counts as stopped after this long without joint motion
    # gripper: "dh485" | "do" | "none"; positions are xArm Gripper pulses (0 closed .. gripper_open_pulse open)
    gripper: str = "dh485"
    gripper_open_pulse: float = 850.0
    gripper_held_pulse: float = 200.0  # reported while closed: there is no width feedback
    gripper_wait_s: float = 2.5  # how long an open / close takes (no feedback)
    gripper_485_slave: int = 1
    gripper_485_baud: int = 115200
    gripper_485_force_percent: Optional[int] = None  # 20..100, written once before the first actuation
    gripper_do: int = 0
    gripper_do_open_value: int = 1


class X5XArmAPI:
    """An `XArmAPI` look-alike (is_radian=True) over an `X5Client`. Every motion call blocks until the arm stops."""
    default_is_radian = True

    def __init__(self, client, settings: Optional[X5Settings] = None):
        self.client = client
        self.S = settings or X5Settings()
        if self.S.gripper not in ("dh485", "do", "none"):
            raise ValueError(f"real.x5.gripper must be dh485|do|none, got {self.S.gripper!r}")
        self._n = len(self.S.joint_limits_deg)
        if self._n not in (6, 7):
            raise ValueError(f"joint_limits_deg needs 6 or 7 [lo, hi] pairs, got {self._n}")
        self.connected = True
        self.tcp_offset = [0.0] * 6  # commanded in the flange frame; SPAR's TCP is applied by XArmBackend
        self.mode = 0
        self.state = 2
        self._err = 0
        self.warn_code = 0
        self._enabled_here = False
        self._rs485_ready = False
        self._gripper_pulse = self.S.gripper_open_pulse
        self._j7_of: Dict[Tuple[float, ...], float] = {}  # J7 of joint states read back as seven values
        # last values the controller reported (spar_rsi.record.RobotLog samples these without calling the controller)
        self.position: Optional[List[float]] = None
        self.angles: Optional[List[float]] = None

    @classmethod
    def connect(cls, ip: str, settings: Optional[X5Settings] = None) -> "X5XArmAPI":
        return cls(X5Client.connect(ip), settings)

    # ------------------------------------------------------------------------------------------- status
    @property
    def error_code(self) -> int:
        """The error of the last failed call (no controller call: a recorder thread samples it). A pending alarm is
        found by `motion_enable` and by every move."""
        return self._err

    def get_version(self):
        return 0, self.client.version()

    def get_state(self):
        return 0, self.state

    def get_position(self, is_radian=True):
        pose, _ = self.client.fk(self.client.joints())
        T = pose_to_T_x5(pose)
        self.position = [*(T[:3, 3] * 1000.0).tolist(), *Rotation.from_matrix(T[:3, :3]).as_euler("xyz").tolist()]
        return 0, list(self.position)

    def get_servo_angle(self, is_radian=True):
        q = self.client.joints()[:self._n]
        self._j7_of[tuple(np.round(q[:6], 2))] = q[6] if self._n == 7 else 0.0
        if len(self._j7_of) > 64:
            self._j7_of.pop(next(iter(self._j7_of)))
        self.angles = np.radians(q).tolist()
        return 0, list(self.angles)

    def get_is_moving(self) -> bool:
        return False  # every move here waits until the arm has stopped

    def get_reduced_states(self, is_radian=True):
        return 1, None  # no controller safety boundary is read here (calibration then checks only kinematics)

    # ------------------------------------------------------------------------------------ enable / errors
    def clean_warn(self):
        self.warn_code = 0
        return 0

    def clean_error(self):
        self._err = 0
        st = self.client.state()
        if st["alarm"]:
            alarms = self.client.alarms()
            if any(str(a.get("code")) in ESTOP_ALARMS or "急停" in str(a.get("content", "")) for a in alarms):
                log.error("emergency stop alarm %s: a person resets it on the teach pendant", alarms)
                self._err = ERR_ALARM
                return 1
            log.warning("resetting controller alarms %s", alarms)
            self.client.reset()
            self._wait(lambda s: not s["alarm"], 3.0)
        return 0

    def _wait(self, cond, timeout_s: float) -> bool:
        end = time.monotonic() + timeout_s
        while not cond(self.client.state()):
            if time.monotonic() > end:
                return False
            time.sleep(0.1)
        return True

    def motion_enable(self, enable=True, servo_id=None):
        c = self.client
        if not enable:
            c.enable_servo(False)
            self._enabled_here = False
            return 0
        st = c.state()
        if st["remote"]:
            c.set_remote(False)
            time.sleep(0.3)
        if st["alarm"] and self.clean_error() != 0:
            return 1
        mode = self.S.system_mode
        if c.state()["mode"] != mode:
            c.stop()
            c.set_mode(mode)
            if not self._wait(lambda s: s["mode"] == mode, 3.0):
                self._err = ERR_ALARM
                return 1
        c.set_speed(self.S.speed_percent)
        if not c.state()["enable"]:
            c.enable_servo(True)
            if not self._wait(lambda s: s["enable"] == 1, 5.0):
                log.error("servo enable timed out (state %s, alarms %s)", c.state(), c.alarms())
                self._err = ERR_ALARM
                return 1
            self._enabled_here = True
        return 0

    def set_mode(self, mode=0):
        if mode != 0:
            log.warning("X5: only position mode (0) is supported, not %s", mode)
            return 1
        self.mode = 0
        return 0

    def set_state(self, state=0):
        if state == 4:
            try:
                self.client.stop()
            finally:
                self.state = 4
            return 0
        self.state = 0 if state == 0 else state
        return 0

    def disconnect(self):
        try:
            if self._enabled_here:
                self.client.enable_servo(False)
        except Exception as e:
            log.error("servo disable failed: %r", e)
        self._enabled_here = False
        self.connected = False
        self.client.disconnect()

    # ---------------------------------------------------------------------------------------- kinematics
    def _limits_ok(self, q: Sequence[float]) -> Optional[str]:
        m = self.S.joint_limit_margin_deg
        for i, (v, (lo, hi)) in enumerate(zip(q, self.S.joint_limits_deg)):
            if not lo + m <= v <= hi - m:
                return f"J{i + 1} = {v:.1f} deg outside its limits [{lo}, {hi}] - {m} deg"
        return None

    def _ik_checked(self, pose, cfg, q0, T_base_flange) -> Tuple[Optional[List[float]], str]:
        try:
            q = self.client.ik(pose, cfg, q0)
        except Exception as e:
            return None, f"no inverse kinematics solution ({e})"
        why = self._limits_ok(q[:self._n])
        if why:
            return None, why
        T = pose_to_T_x5(self.client.fk(q)[0])
        if np.linalg.norm(T[:3, 3] - T_base_flange[:3, 3]) > 1e-3:
            return None, "inverse kinematics did not reproduce the target"
        return q, ""

    def _solve(self, T_base_flange: np.ndarray, max_jump: Optional[float]):
        """(joint target or None, pose to command, configuration flags, reason when None, straight line possible).

        First the current arm angle and configuration flags (a straight line keeps both). When that has no
        solution within the limits or needs a joint to turn more than `max_jump`, the arm angle and the wrist flag
        are searched (seen 2026-11-25: from the folded home posture, cfg (0,0,0,1), every forward target came out
        with J1 ~ -150 and J3 ~ 175; the last flag 0 gives the forward arm) and the solution turning the joints
        least is returned for a joint move."""
        q0 = self.client.joints()
        pose0, cfg = self.client.fk(q0)
        pose = T_to_pose_x5(T_base_flange) + list(pose0[6:9])  # keep the arm angle (and e2, e3)
        q, why = self._ik_checked(pose, cfg, q0, T_base_flange)
        qa0 = np.asarray(q0[:self._n])
        if q is not None:
            jump = np.abs(np.asarray(q[:self._n]) - qa0)
            if max_jump is None or jump.max() <= max_jump:
                return q, pose, cfg, "", True
            i = int(jump.argmax())
            why = f"J{i + 1} would turn by {jump[i]:.0f} deg (> {max_jump:.0f})"
        best = None
        for flag in (cfg[-1], 1 - cfg[-1]):
            c = tuple(cfg[:-1]) + (flag,)
            for aa in (pose0[6], 0.0, -15.0, 15.0, -30.0, 30.0, -45.0, 45.0, -60.0, 60.0, -90.0, 90.0):
                p = T_to_pose_x5(T_base_flange) + [aa] + list(pose0[7:9])
                qc, _ = self._ik_checked(p, c, q0, T_base_flange)
                if qc is None:
                    continue
                # the largest joint turn, plus half of |J3|: the seven-joint arm's natural posture has J3 ~ 0 (the
                # cell's own planner fixes it there); without it, wrist turns are traded for a twisted upper arm
                cost = float(np.abs(np.asarray(qc[:self._n]) - qa0).max()) + 0.5 * abs(float(qc[2]))
                if best is None or cost < best[0]:
                    best = (cost, qc, p, c)
        if best is None:
            return None, pose, cfg, why, False
        return best[1], best[2], best[3], "", False

    def get_inverse_kinematics(self, pose, input_is_radian=True, return_is_radian=True):
        T = make_T(Rotation.from_euler("xyz", pose[3:6]).as_matrix(), np.asarray(pose[:3], float) / 1000.0)
        q, _, _, why, _ = self._solve(T, None)
        if q is None:
            log.info("inverse kinematics: %s", why)
            return ERR_UNREACHABLE, None
        return 0, np.radians(q[:self._n]).tolist()

    # ------------------------------------------------------------------------------------------- motion
    def _vel(self, value: Optional[float], full: float) -> int:
        if value is None:
            return 20
        v = 100.0 * float(value) / max(full * self.S.speed_percent / 100.0, 1e-9)
        return int(np.clip(round(v), self.S.min_vel_percent, 100))

    def _refuse(self, why: str) -> int:
        log.warning("X5 target not executed: %s", why)
        self._err = ERR_UNREACHABLE
        return 1

    def _latch(self, why: str) -> int:
        log.error("X5: %s", why)
        self._err = ERR_ALARM
        try:
            self.client.stop()
        except Exception as e:
            log.error("stop failed: %r", e)
        return 1

    def _run(self, send, q_target: Sequence[float], timeout_s: float) -> int:
        """Send one motion command; 0 once the arm is at `q_target` (or at rest after the command), else a code."""
        t_cmd = time.monotonic()
        try:
            send()
        except Exception as e:
            alarms = self.client.alarms()
            return self._latch(f"alarm on move command: {alarms}") if alarms else self._refuse(f"rejected: {e!r}")
        qt = np.asarray(q_target[:self._n], float)
        end = t_cmd + timeout_s
        last, still_since = None, None
        while True:
            st = self.client.state()
            if st["alarm"]:
                return self._latch(f"controller alarm during move: {self.client.alarms()}")
            if not st["enable"]:
                return self._latch("servo enable dropped during move (pendant enable switch, mode or e-stop?)")
            q = np.asarray(self.client.joints()[:self._n], float)
            now = time.monotonic()
            if np.abs(q - qt).max() < self.S.arrive_tol_deg and st["in_pos"]:
                return 0
            if last is not None and np.abs(q - last).max() < 0.002:
                still_since = still_since or now
            else:
                still_since = None
            last = q
            if (still_since is not None and now - still_since >= self.S.still_s and now - t_cmd >= 1.0
                    and st["in_pos"] and self.client.move_state() != 0):
                log.warning("move ended %.2f deg from its target", float(np.abs(q - qt).max()))
                return 0
            if now > end:
                self.client.stop()
                log.warning("move did not finish within %.1f s: stopped", timeout_s)
                return 2
            time.sleep(0.02)

    def set_position(self, x=None, y=None, z=None, roll=None, pitch=None, yaw=None, radius=None, speed=None,
                     mvacc=None, mvtime=None, relative=False, is_radian=True, wait=False, timeout=None,
                     motion_type=0, **kwargs):
        """Straight-line move of the flange (motion_type 0 / 1; 2: joint move to the same pose)."""
        if relative:
            return self._refuse("relative moves are not supported")
        if not is_radian:
            roll, pitch, yaw = np.radians([roll, pitch, yaw])
        T = make_T(Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix(), np.array([x, y, z], float) / 1000.0)
        q, pose, cfg, why, line_ok = self._solve(T, self.S.max_joint_change_deg)
        if q is None:
            return self._refuse(why)
        joint = motion_type == 2 or not line_ok
        if joint and motion_type != 2:
            log.info("X5: no straight line within the joint limits / jump; joint move to %s",
                     np.round(q[:self._n], 1).tolist())
        vel, acc = self._vel(speed, self.S.full_linear_speed_mm_s), self.S.acc_percent
        if self.S.slow_below_flange_z_mm is not None and float(z) < self.S.slow_below_flange_z_mm:
            vel = min(vel, self.S.slow_vel_percent)
        if joint and motion_type != 2:
            vel = min(vel, self.S.joint_fallback_vel_percent)
        send = ((lambda: self.client.movj(q, vel, acc, acc)) if joint else
                (lambda: self.client.movl(pose, cfg, vel, acc, acc)))
        return self._run(send, q, float(timeout) if timeout else 120.0)

    def set_servo_angle(self, servo_id=None, angle=None, speed=None, mvacc=None, mvtime=None, relative=False,
                        is_radian=True, wait=False, timeout=None, **kwargs):
        """Joint move to six (J7 kept as read with those six, else its current value) or seven angles."""
        if angle is None or relative or servo_id not in (None, 8):
            return self._refuse("only absolute moves of all joints are supported")
        a = list(np.degrees(angle) if is_radian else angle)
        q_now = self.client.joints()
        if self._n == 7 and len(a) == 6:
            a.append(self._j7_of.get(tuple(np.round(a, 2)), q_now[6]))
        if len(a) != self._n:
            return self._refuse(f"need {self._n} joint angles, got {len(a)}")
        why = self._limits_ok(a)
        if why:
            return self._refuse(why)
        q = a + [0.0] * (9 - len(a))
        vel, acc = self._vel(speed, self.S.full_joint_speed_rad_s), self.S.acc_percent
        return self._run(lambda: self.client.movj(q, vel, acc, acc), q, float(timeout) if timeout else 120.0)

    # ------------------------------------------------------------------------------------------- gripper
    def set_gripper_mode(self, mode=0):
        return 0

    def set_gripper_enable(self, enable=True):
        return 0

    def set_gripper_speed(self, speed):
        return 0

    def _dh485_write(self, addr: int, value: int) -> None:
        f = bytes([self.S.gripper_485_slave, 0x06, addr >> 8, addr & 0xFF, value >> 8, value & 0xFF])
        c = 0xFFFF
        for x in f:
            c ^= x
            for _ in range(8):
                c = (c >> 1) ^ 0xA001 if c & 1 else c >> 1
        f += bytes([c & 0xFF, c >> 8])
        self.client.lua("ComSend(0,string.char(" + ",".join(str(b) for b in f) + "))")
        time.sleep(0.3)

    def set_gripper_position(self, pos, wait=False, speed=None, auto_enable=False, timeout=None, **kwargs):
        pos = float(np.clip(pos, 0.0, self.S.gripper_open_pulse))
        if self.S.gripper == "none":
            self._gripper_pulse = pos
            return 0
        if self.S.gripper == "dh485":
            if not self._rs485_ready:
                self.client.lua(f"ComInit(0,{int(self.S.gripper_485_baud)})")
                time.sleep(0.3)
                self._dh485_write(0x0402, 0)  # IO mode off (not saved): the gripper may ignore 485 otherwise
                if self.S.gripper_485_force_percent is not None:
                    self._dh485_write(0x0101, int(self.S.gripper_485_force_percent))
                self._rs485_ready = True
            self._dh485_write(0x0103, int(round(1000 * pos / self.S.gripper_open_pulse)))  # 0 closed .. 1000 open
        else:
            opened = pos >= 0.5 * self.S.gripper_open_pulse
            v = self.S.gripper_do_open_value
            self.client.set_do(self.S.gripper_do, v if opened else 1 - v)
        time.sleep(self.S.gripper_wait_s)
        self._gripper_pulse = pos
        log.info("gripper to %.0f / %.0f (%s, no feedback)", pos, self.S.gripper_open_pulse, self.S.gripper)
        return 0

    def get_gripper_position(self):
        """The commanded position; a closed gripper reports `gripper_held_pulse` (no width sensor: assumed holding)."""
        p = self._gripper_pulse
        return 0, (self.S.gripper_held_pulse if p < self.S.gripper_held_pulse else p)
