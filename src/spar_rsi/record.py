"""What an episode leaves for the person to look at afterwards, and the operator's controls during it.

- The camera streams as JPEG frames at a few frames per second (frames.jsonl: time, camera, file), the arm's state from
  the SDK's report (robot.jsonl), and the moves and gripper actions the agent commanded (actions.jsonl), all on the
  episode's clock (seconds since the episode started).
- Stop: refuses the next motion and stops the arm at once (as `spar-real run` does when the operator says no).

On the real cell the backend opens the RealSense cameras for each episode and reads them on demand. While recording,
each camera is read by one background thread instead (StreamingRealSenseCamera): the agent's captures take the next
frames that arrive after the call, as before, and every k-th colour frame also goes to the recording. Nothing in the
recording can stop an episode: a write error is counted and the episode goes on.
"""
from __future__ import annotations

import contextlib
import io
import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

import numpy as np

from spar.backends.realsense import RealSenseCamera

DEFAULT_RECORD: Dict[str, Any] = {
    "enabled": True,
    "fps": 5.0,          # frames per second written per camera
    "width": 640,        # frames are written at this width (the planner's image is 1280 wide)
    "quality": 80,       # JPEG quality
    "robot_hz": 10.0,    # arm state samples per second
}


def jpeg_bytes(rgb: np.ndarray, width: int = 640, quality: int = 80) -> bytes:
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(rgb[..., :3]))
    if width and im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _plain(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_plain(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 4)
    if isinstance(v, (int, np.integer, bool, str)) or v is None:
        return v.item() if isinstance(v, np.generic) else v
    return None


class Recording:
    """Files of one episode under `root`. `frame()` and `event()` may be called from any thread; a writer thread
    encodes and writes, and drops frames rather than slow a camera down."""

    def __init__(self, root, fps: float = 5.0, width: int = 640, quality: int = 80, **_):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.fps, self.width, self.quality = float(fps), int(width), int(quality)
        self.t0, self.wall_t0 = time.monotonic(), time.time()
        self.latest: Dict[str, Any] = {}  # camera -> (t, rgb), for the live view
        self.dropped, self.errors, self.n_frames = 0, [], 0
        self._q: "queue.Queue" = queue.Queue(maxsize=64)
        self._writer = threading.Thread(target=self._write, daemon=True, name="rsi-recording")
        self._writer.start()
        self._closed = False

    def t(self) -> float:
        return time.monotonic() - self.t0

    def frame(self, cam: str, rgb: np.ndarray) -> None:
        t = self.t()
        self.latest[cam] = (t, rgb)
        try:
            self._q.put_nowait(("frame", cam, t, rgb))
        except queue.Full:
            self.dropped += 1

    def event(self, stream: str, **data) -> None:
        try:
            self._q.put_nowait(("event", stream, self.t(), data))
        except queue.Full:
            self.dropped += 1

    def _append(self, name: str, row: Dict[str, Any]) -> None:
        with open(self.root / name, "a") as f:
            f.write(json.dumps(row) + "\n")

    def _write(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            kind, name, t, data = item
            try:
                if kind == "frame":
                    d = self.root / name
                    d.mkdir(exist_ok=True)
                    fn = f"{int(round(t * 1000)):07d}.jpg"
                    (d / fn).write_bytes(jpeg_bytes(data, self.width, self.quality))
                    self._append("frames.jsonl", {"t": round(t, 3), "cam": name, "file": f"{name}/{fn}"})
                    self.n_frames += 1
                else:
                    self._append(f"{name}.jsonl", {"t": round(t, 3), **{k: _plain(v) for k, v in data.items()}})
            except Exception as e:  # never stop the episode for the recording
                if len(self.errors) < 20:
                    self.errors.append(repr(e)[:200])

    def close(self, **meta) -> Dict[str, Any]:
        if self._closed:
            return {}
        self._closed = True
        self._q.put(None)
        self._writer.join(timeout=30)
        info = {"fps": self.fps, "width": self.width, "wall_t0": self.wall_t0, "duration_s": round(self.t(), 2),
                "frames": self.n_frames, "dropped": self.dropped, "errors": self.errors, **meta}
        (self.root / "meta.json").write_text(json.dumps(info, indent=1, default=str))
        return info


class LatestFrames:
    """A sink that only keeps the newest frame of each camera (the live view while the scene is set up)."""

    def __init__(self):
        self.latest: Dict[str, Any] = {}

    def frame(self, cam: str, rgb: np.ndarray) -> None:
        self.latest[cam] = (time.monotonic(), rgb)


class StreamingRealSenseCamera(RealSenseCamera):
    """A RealSense camera read by one background thread. Captures take frames that arrive after the call (the frame
    in flight at the call is skipped, as the base class drops its buffered frames); every `every`-th colour frame
    goes to `sink.frame(name, rgb)`. If the thread has died, captures read the pipeline directly as the base class."""

    def __init__(self, serial: str, sink=None, name: str = "side", record_fps: float = 5.0, **kw):
        super().__init__(serial, **kw)
        self.sink, self.name = sink, name
        self.every = max(1, int(round(self.fps / max(record_fps, 1e-3))))
        self._cond = threading.Condition()
        self._seq, self._latest, self._run, self._thread, self.error = 0, None, False, None, None

    def start(self) -> "StreamingRealSenseCamera":
        if self._pipeline is not None:
            return self
        super().start()
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name=f"rsi-camera-{self.name}")
        self._thread.start()
        return self

    def _loop(self) -> None:
        n = 0
        while self._run:
            try:
                fs = self._pipeline.wait_for_frames(1000)
            except Exception as e:  # a timeout: try again; stop() ends the loop
                self.error = repr(e)[:200]
                continue
            if hasattr(fs, "keep"):
                fs.keep()
            with self._cond:
                self._seq += 1
                self._latest = fs
                self._cond.notify_all()
            n += 1
            if self.sink is not None and n % self.every == 0:
                try:
                    c = fs.get_color_frame()
                    if c:
                        self.sink.frame(self.name, np.asanyarray(c.get_data()).copy())
                except Exception as e:
                    self.error = repr(e)[:200]
        with self._cond:
            self._cond.notify_all()

    def _next(self, after: int, timeout: float = 5.0):
        with self._cond:
            ok = self._cond.wait_for(lambda: self._seq > after or not self._run, timeout)
            if not ok or self._latest is None or self._seq <= after:
                raise RuntimeError(f"camera {self.serial}: no new frame in {timeout} s ({self.error})")
            return self._seq, self._latest

    def _frames(self, n: int):
        self.start()
        if self._thread is None or not self._thread.is_alive():
            return super()._frames(n)
        out, seq = [], self._seq + 1
        while len(out) < n:
            seq, fs = self._next(seq)
            f = self._align.process(fs)
            c, d = f.get_color_frame(), f.get_depth_frame()
            if not c or not d:
                continue
            out.append((np.asanyarray(c.get_data()).copy(),
                        np.asanyarray(d.get_data()).astype(np.float32) * self._depth_scale))
        return out

    def stop(self) -> None:
        self._run = False
        if self._thread is not None:
            self._thread.join(timeout=3)
            self._thread = None
        super().stop()


class Control:
    """The operator's stop button for the episode that is running (any thread may call `request_stop`)."""

    def __init__(self):
        self.stop_requested, self.reason, self.backend, self.stopped_at = False, None, None, None

    def request_stop(self, reason: str = "stopped by the operator", t: Optional[float] = None) -> None:
        self.stop_requested, self.reason, self.stopped_at = True, reason, t
        b = self.backend
        if b is not None:
            b.stop(reason)

    def attach(self, backend) -> None:
        """Refuse every motion once a stop was asked for (the next move is refused and the arm stopped)."""
        self.backend = backend
        allowed = backend._allowed

        def _allowed(kind, T_target):
            if self.stop_requested:
                backend.stop(self.reason or "stopped by the operator")
                return False
            return allowed(kind, T_target)
        backend._allowed = _allowed
        if self.stop_requested:
            backend.stop(self.reason or "stopped by the operator")


def _log_actions(backend, rec: Recording) -> None:
    from scipy.spatial.transform import Rotation
    servo, grip = backend.servo_to, backend.actuate_gripper

    def servo_to(T, *a, **kw):
        t = rec.t()
        out = servo(T, *a, **kw)
        closed = kw.get("gripper_closed", a[3] if len(a) > 3 else None)
        rec.event("actions", kind="move", start=round(t, 3), target_xyz_m=np.asarray(T)[:3, 3],
                  target_quat_xyzw=Rotation.from_matrix(np.asarray(T)[:3, :3]).as_quat(), gripper_closed=closed,
                  arrived=bool(out[0]) if isinstance(out, tuple) else None)
        return out

    def actuate_gripper(close, *a, **kw):
        t = rec.t()
        out = grip(close, *a, **kw)
        rec.event("actions", kind="close" if close else "open", start=round(t, 3), result=_plain(out))
        return out
    backend.servo_to, backend.actuate_gripper = servo_to, actuate_gripper


class RobotLog:
    """Samples the arm's state as the SDK last reported it (no command is sent): TCP pose, joints, state, error."""

    def __init__(self, arm, rec: Recording, hz: float = 10.0):
        self.arm, self.rec, self.period = arm, rec, 1.0 / max(hz, 0.1)
        self._run = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="rsi-robot-log")
        self._thread.start()

    def _loop(self) -> None:
        while self._run:
            row = {}
            for k in ("position", "angles", "state", "error_code"):
                try:
                    v = getattr(self.arm, k, None)
                except Exception:
                    v = None
                if isinstance(v, (list, tuple, int, float)) and not callable(v):
                    row[k] = v
            if row:
                self.rec.event("robot", **row)
            time.sleep(self.period)

    def stop(self) -> None:
        self._run = False
        self._thread.join(timeout=2)


@contextlib.contextmanager
def recorded(cfg, rec: Optional[Recording], control: Control, record_cfg: Optional[Dict[str, Any]] = None
             ) -> Iterator[None]:
    """For one real episode: the backend that spar_real.runner builds streams its cameras into `rec` (when given),
    logs the arm's state and the commanded motions, and obeys `control`'s stop."""
    import spar_real.cell as cell
    import spar_real.runner as runner
    rc = {**DEFAULT_RECORD, **(record_cfg or {})}
    names = {str(spec["serial"]): name for name, spec in cell.real_section(cfg)["cameras"].items()}
    base_build, base_make = runner.build_backend, cell.make_camera
    logs: List[RobotLog] = []

    def make_camera(spec, **overrides):
        kw = {k: v for k, v in spec.items() if k in cell._DRIVER_KEYS}
        kw.update(overrides)
        return StreamingRealSenseCamera(str(spec["serial"]), sink=rec, name=names.get(str(spec["serial"]), "camera"),
                                        record_fps=rc["fps"], **kw)

    def build_backend(cfg_, arm=None, calibrated=True):
        backend, cal = base_build(cfg_, arm, calibrated)
        control.attach(backend)
        if rec is not None:
            _log_actions(backend, rec)
            logs.append(RobotLog(backend.arm, rec, rc["robot_hz"]))
        return backend, cal

    if rec is not None:
        cell.make_camera = make_camera
    runner.build_backend = build_backend
    try:
        yield
    finally:
        runner.build_backend, cell.make_camera = base_build, base_make
        for lg in logs:
            lg.stop()
        control.backend = None


def snapshot(cfg, cameras=("side", "wrist")) -> Dict[str, np.ndarray]:
    """One colour image from each camera now (the cameras are opened and closed again; nothing moves)."""
    import spar_real.cell as cell
    specs = cell.real_section(cfg)["cameras"]
    out = {}
    for name in cameras:
        if name not in specs:
            continue
        cam = cell.make_camera(specs[name])
        try:
            out[name] = cam.capture_rgb()
        finally:
            cam.stop()
    return out


class Preview:
    """The side camera streaming while the person sets the scene up (the live view and the "before" image).
    Must be closed before the episode opens the cameras."""

    def __init__(self, cfg, camera: str = "side", fps: float = 5.0):
        import spar_real.cell as cell
        spec = cell.real_section(cfg)["cameras"][camera]
        kw = {k: v for k, v in spec.items() if k in cell._DRIVER_KEYS}
        self.sink, self.name = LatestFrames(), camera
        self.cam = StreamingRealSenseCamera(str(spec["serial"]), sink=self.sink, name=camera, record_fps=fps, **kw)
        self.cam.start()

    def latest(self) -> Optional[np.ndarray]:
        x = self.sink.latest.get(self.name)
        return None if x is None else x[1]

    def close(self) -> None:
        self.cam.stop()
        time.sleep(0.5)  # let the device go before the episode opens it again


def move_home(cfg, speed_rad_s: float = 0.35, open_gripper: bool = False) -> str:
    """Joint move to the cell's start pose (`real.home.joints_rad`), slowly; optionally open the gripper there
    (`real.home.gripper`). For the person between episodes; refuses without a configured home. Returns a message."""
    import spar_real.cell as cell
    home = cell.real_section(cfg).get("home") or {}
    q = home.get("joints_rad")
    if not q and not open_gripper:
        return "no real.home.joints_rad in the cell config"
    arm = cell.connect_arm(cfg)
    try:
        arm.clean_warn()
        if arm.error_code != 0:
            arm.clean_error()
        arm.motion_enable(True)
        arm.set_mode(0)
        arm.set_state(0)
        time.sleep(0.5)
        if q and not open_gripper:
            code = arm.set_servo_angle(angle=list(q), speed=speed_rad_s, mvacc=1.0, is_radian=True, wait=True,
                                       timeout=60.0)
            return "at the start pose" if code == 0 else f"move failed (SDK code {code}, error {arm.error_code})"
        arm.set_gripper_mode(0)
        arm.set_gripper_enable(True)
        code = arm.set_gripper_position(home.get("gripper", 850), wait=True)
        return "gripper open" if code == 0 else f"gripper failed (SDK code {code})"
    finally:
        arm.disconnect()


# ------------------------------------------------------------------------------------- reading a recording back
def read_jsonl(path) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def release_time(rdir) -> Optional[float]:
    """When the gripper last let go of something: the end of the first opening after the last closing (the moment a
    pick-and-place is done: placed and released). None without such an opening."""
    acts = read_jsonl(Path(rdir) / "actions.jsonl")
    closes = [i for i, a in enumerate(acts) if a.get("kind") == "close"]
    if not closes:
        return None
    opens = [a for a in acts[closes[-1] + 1:] if a.get("kind") == "open"]
    return round(float(opens[0]["t"]), 2) if opens else None


def pick_frames(rdir, cam: str = "side", k: int = 6) -> List[Any]:
    """Up to k recorded frames [(t, rgb)]: those right after each gripper action, then evenly spread, and the last."""
    from PIL import Image
    rdir = Path(rdir)
    fr = [x for x in read_jsonl(rdir / "frames.jsonl") if x.get("cam") == cam]
    if not fr:
        return []
    ts = [x["t"] for x in fr]

    def near(t):
        return min(range(len(ts)), key=lambda i: abs(ts[i] - t))
    want = [len(fr) - 1] + [near(a["t"] + 0.3) for a in read_jsonl(rdir / "actions.jsonl")
                            if a.get("kind") in ("close", "open")]
    want += [round(i * (len(fr) - 1) / max(k - 1, 1)) for i in range(k)]
    idx = sorted(dict.fromkeys(want))
    while len(idx) > k:  # drop the frame closest to its neighbour, never the last
        gaps = [(ts[idx[i + 1]] - ts[idx[i]], i) for i in range(len(idx) - 2)]
        idx.pop(min(gaps)[1] + 1 if min(gaps)[1] + 1 < len(idx) - 1 else min(gaps)[1])
    out = []
    for i in idx:
        try:
            out.append((ts[i], np.asarray(Image.open(rdir / fr[i]["file"]).convert("RGB"))))
        except OSError:
            pass
    return out
