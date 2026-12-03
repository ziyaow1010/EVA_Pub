"""Experiment recording on the real cell: both cameras as video, and a timeline of everything the run does.

`spar-real run ... --record` (see `spar_real.runner.run_instruction`) writes, next to episode.json:

    timeline.jsonl      one event per line: {"t0", "t1", "cat", "name", ...} in seconds since the episode started
                        (host monotonic clock); cat is one of
                          setup      connecting, enabling the arm
                          model      one model call (triage, step_r0_0, ...) with its CLI/API latency and tokens
                          plan       one planning round (model calls + the local work around them)
                          perceive   one observation (both cameras, geometry)
                          camera     one capture from one camera (frames for perception, high-res view)
                          execute    one program run (all its waypoints)
                          arm        one arm/gripper command (blended moves return at once; waits take their time)
                          home       the return to the start pose
    arm_state.csv       the arm sampled at 20 Hz from the controller's report stream: t, state, moving, joints, TCP
    video_<cam>.mp4     every colour frame each camera delivers, scaled to 640 px wide
    frames_<cam>.csv    frame index -> t (same clock as the timeline) and the device timestamp
    timing.json         totals per category (model, execute, perceive, ...) and the episode's wall-clock span

A run also appends one row to <out_root>/index.csv (task tag, trial, instruction, times, the agent's own verdict).
The real outcome is set afterwards: `spar-real label <episode dir> success|fail [--note ...]`.

The cameras stream continuously while recording: a thread per camera owns its pipeline, writes every frame to the
video and hands fresh aligned frames to the perception code when it asks (`RealSenseCamera._frames` is replaced
on the instance; the perception sees the same frames it would have captured itself).
"""
from __future__ import annotations

import csv
import functools
import inspect
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

VIDEO_WIDTH = 640
ARM_SAMPLE_HZ = 20.0


class Timeline:
    """Thread-safe event log; times in seconds since `t_start` (time.monotonic)."""

    def __init__(self, path: str):
        self.t_start = time.monotonic()
        self.wall_start = time.time()
        self.path = path
        self._lock = threading.Lock()
        self.events: List[Dict[str, Any]] = []

    def now(self) -> float:
        return time.monotonic() - self.t_start

    def add(self, cat: str, name: str, t0: float, t1: Optional[float] = None, **info) -> Dict[str, Any]:
        ev = {"t0": round(t0, 4), "t1": round(t0 if t1 is None else t1, 4), "cat": cat, "name": name}
        ev.update({k: _plain(v) for k, v in info.items() if v is not None})
        with self._lock:
            self.events.append(ev)
        return ev

    def span(self, cat: str, name: str, **info):
        return _Span(self, cat, name, info)

    def wrap(self, obj, attr: str, cat: str, name=None, info=None) -> None:
        """Replace obj.attr (a bound method or a module function) by a version that logs its duration.
        `name`: str or f(args, kwargs, result) -> str; `info`: f(args, kwargs, result) -> dict."""
        f = getattr(obj, attr)
        if getattr(f, "_recorded", False):
            return

        @functools.wraps(f)
        def g(*a, **k):
            t0 = self.now()
            err = None
            res = None
            try:
                res = f(*a, **k)
                return res
            except BaseException as e:
                err = repr(e)[:200]
                raise
            finally:
                t1 = self.now()
                try:
                    n = name(a, k, res) if callable(name) else (name or attr)
                    extra = info(a, k, res) if info else {}
                except Exception as e:  # recording must never break the run
                    n, extra = name if isinstance(name, str) else attr, {"info_error": repr(e)[:120]}
                extra = dict(extra or {})
                if "error" in extra:  # the call's own error report (e.g. a model call that returned nothing)
                    extra["result_error"] = extra.pop("error")
                self.add(cat, n, t0, t1, error=err, **extra)

        g._recorded = True
        g._original = f
        setattr(obj, attr, g)

    def write(self) -> str:
        with self._lock:
            evs = sorted(self.events, key=lambda e: (e["t0"], e["t1"]))
        with open(self.path, "w") as fh:
            for e in evs:
                fh.write(json.dumps(e) + "\n")
        return self.path


class _Span:
    def __init__(self, tl: Timeline, cat: str, name: str, info: Dict[str, Any]):
        self.tl, self.cat, self.name, self.info = tl, cat, name, info

    def __enter__(self):
        self.t0 = self.tl.now()
        return self

    def __exit__(self, et, ev, tb):
        self.tl.add(self.cat, self.name, self.t0, self.tl.now(), error=repr(ev)[:200] if ev else None, **self.info)
        return False


def _plain(x):
    if isinstance(x, np.ndarray):
        return np.round(x, 4).tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    return x


# ------------------------------------------------------------------------------------------------- cameras
class CameraStream:
    """Owns one RealSenseCamera's pipeline while recording: video of every frame + frames on request."""

    def __init__(self, name: str, cam, out_dir: str, tl: Timeline):
        self.name, self.cam, self.tl = name, cam, tl
        self.video_path = os.path.join(out_dir, f"video_{name}.mp4")
        self.frames_path = os.path.join(out_dir, f"frames_{name}.csv")
        self._cv = threading.Condition()
        self._want = 0       # aligned frames still wanted by the current request
        self._skip = 0       # frames to drop first (so that the request gets frames newer than the call)
        self._got: List = []
        self._stop = False
        self._error: Optional[BaseException] = None
        self._writer = None
        self._rows: List = []
        self.n_frames = 0

    def start(self) -> "CameraStream":
        cam = self.cam
        cam.start()  # warms up (auto-exposure) before the thread takes over
        cam._frames_original = cam._frames
        cam._frames = self.frames
        self._thread = threading.Thread(target=self._loop, name=f"rec-{self.name}", daemon=True)
        self._thread.start()
        return self

    def _open_writer(self, rgb):
        import cv2
        h, w = rgb.shape[:2]
        self._scale = VIDEO_WIDTH / w
        self._size = (VIDEO_WIDTH, int(round(h * self._scale)) // 2 * 2)
        self._writer = cv2.VideoWriter(self.video_path, cv2.VideoWriter_fourcc(*"mp4v"), float(self.cam.fps), self._size)

    def _loop(self):
        import cv2
        cam = self.cam
        try:
            while not self._stop:
                fs = cam._pipeline.wait_for_frames(5000)
                t = self.tl.now()
                c = fs.get_color_frame()
                if not c:
                    continue
                rgb = np.asanyarray(c.get_data())
                if self._writer is None:
                    self._open_writer(rgb)
                self._writer.write(cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self._size,
                                              interpolation=cv2.INTER_AREA))
                self._rows.append((self.n_frames, round(t, 4), round(c.get_timestamp(), 2)))
                self.n_frames += 1
                with self._cv:
                    if self._want > 0:
                        if self._skip > 0:
                            self._skip -= 1
                            continue
                        f = cam._align.process(fs)
                        cc, d = f.get_color_frame(), f.get_depth_frame()
                        if cc and d:
                            self._got.append((np.asanyarray(cc.get_data()).copy(),
                                              np.asanyarray(d.get_data()).astype(np.float32) * cam._depth_scale))
                            self._want -= 1
                            if self._want == 0:
                                self._cv.notify_all()
        except BaseException as e:
            self._error = e
            with self._cv:
                self._cv.notify_all()

    def frames(self, n: int):
        """Replacement for RealSenseCamera._frames: n fresh (colour, aligned depth in metres) pairs."""
        t0 = self.tl.now()
        with self._cv:
            self._got, self._skip, self._want = [], 2, int(n)
            ok = self._cv.wait_for(lambda: self._want == 0 or self._error is not None or self._stop, timeout=20)
            out = self._got
            self._want = 0
        if self._error is not None or not ok or len(out) < n:
            raise RuntimeError(f"camera {self.name}: recording stream failed ({self._error!r})")
        self.tl.add("camera", f"frames_{self.name}", t0, self.tl.now(), n=n)
        return out

    def stop(self) -> None:
        self._stop = True
        if getattr(self, "_thread", None) is not None:
            self._thread.join(timeout=10)
        if hasattr(self.cam, "_frames_original"):
            self.cam._frames = self.cam._frames_original
            del self.cam._frames_original
        if self._writer is not None:
            self._writer.release()
        with open(self.frames_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "t", "device_ms"])
            w.writerows(self._rows)


# ------------------------------------------------------------------------------------------------------ arm
class ArmSampler:
    """The arm's state at ARM_SAMPLE_HZ from the SDK's cached report values (no extra controller requests)."""

    def __init__(self, arm, path: str, tl: Timeline):
        self.arm, self.path, self.tl = arm, path, tl
        self.rows: List = []
        self._stop = False

    def start(self) -> "ArmSampler":
        self._thread = threading.Thread(target=self._loop, name="rec-arm", daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        dt = 1.0 / ARM_SAMPLE_HZ
        while not self._stop:
            try:
                a = self.arm
                st = int(a.state)
                self.rows.append([round(self.tl.now(), 3), st, int(st == 1), int(a.error_code or 0)]
                                 + [round(float(v), 5) for v in list(a.angles)[:6]]
                                 + [round(float(v), 2) for v in list(a.position)[:6]])
            except Exception:
                pass
            time.sleep(dt)

    def stop(self) -> None:
        self._stop = True
        self._thread.join(timeout=2)
        with open(self.path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t", "state", "moving", "error"] + [f"j{i}" for i in range(1, 7)]
                       + ["x_mm", "y_mm", "z_mm", "roll", "pitch", "yaw"])
            w.writerows(self.rows)

    def motion_segments(self) -> List[List[float]]:
        """[[t_start, t_end], ...] while the controller reported the arm moving (state 1)."""
        segs, start = [], None
        for r in self.rows:
            if r[2] and start is None:
                start = r[0]
            elif not r[2] and start is not None:
                segs.append([start, r[0]])
                start = None
        if start is not None and self.rows:
            segs.append([start, self.rows[-1][0]])
        return segs


# ---------------------------------------------------------------------------------------- planning inputs
class PlanningSaver:
    """What planning used and produced, in <episode>/planning/ (written by a background thread):

        obs_<n>.npz / obs_<n>_<cam>_rgb.png / obs_<n>_<cam>_depth.png
                                every observation: both cameras' colour, depth (m), validity, K, T_base_camera
        <call>_input.txt        one model call: system prompt, user text
        <call>_image<i>.png     the images sent with it (labelled planner view)
        <call>_output.json      the model's structured answer (strategy, measure points, waypoints in order, ...)
        plan_round<n>.png       the waypoints of round n drawn on the side image, numbered in execution order
                                (green: gripper open after arrival, red: closed), with the object ids and the
                                points the model asked to measure
        plan_round<n>.json      the same as data: ordered waypoints with their pixels, measurements, objects
    """

    def __init__(self, out_dir: str, tl: Timeline):
        self.dir = os.path.join(out_dir, "planning")
        os.makedirs(self.dir, exist_ok=True)
        self.tl = tl
        self.n_obs = 0
        self._jobs: List = []
        self._cv = threading.Condition()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="rec-save", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            with self._cv:
                self._cv.wait_for(lambda: self._jobs or self._stop)
                if not self._jobs and self._stop:
                    return
                job = self._jobs.pop(0)
            try:
                job()
            except Exception as e:  # never break the run over a file
                self.tl.add("record", "save_failed", self.tl.now(), error=repr(e)[:200])

    def submit(self, job) -> None:
        with self._cv:
            self._jobs.append(job)
            self._cv.notify()

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self._thread.join(timeout=60)

    # -------------------------------------------------------------------------------- observations
    def observation(self, obs) -> Dict[str, Any]:
        n = self.n_obs
        self.n_obs += 1
        t = self.tl.now()
        arrays = {}
        for name, cam in obs.cameras.items():
            if cam.rgb is None:
                continue
            arrays[name] = dict(rgb=np.array(cam.rgb), depth_m=np.array(cam.depth_m),
                                valid=np.array(cam.validity_mask), K=cam.rgb_intrinsics.K(),
                                T_base_camera=np.array(cam.T_base_camera))
        base = os.path.join(self.dir, f"obs_{n:02d}")

        def save():
            import cv2
            np.savez_compressed(base + ".npz", t=t, **{f"{c}_{k}": v for c, d in arrays.items() for k, v in d.items()})
            for c, d in arrays.items():
                cv2.imwrite(f"{base}_{c}_rgb.png", cv2.cvtColor(d["rgb"], cv2.COLOR_RGB2BGR))
                cv2.imwrite(f"{base}_{c}_depth.png", depth_color(d["depth_m"], d["valid"]))
        self.submit(save)
        return {"obs": os.path.basename(base)}

    # --------------------------------------------------------------------------------- model calls
    def model_call(self, system, images, text, key, output) -> None:
        base = os.path.join(self.dir, str(key))
        imgs = [np.array(i) for i in images]

        def save():
            import cv2
            with open(base + "_input.txt", "w") as fh:
                fh.write("=== SYSTEM ===\n" + str(system) + "\n\n=== USER ===\n" + str(text) + "\n")
            for i, im in enumerate(imgs):
                cv2.imwrite(f"{base}_image{i + 1}.png", cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            with open(base + "_output.json", "w") as fh:
                json.dump(_plain(output), fh, indent=1, ensure_ascii=False)
        self.submit(save)

    # ------------------------------------------------------------------------------------ the plan
    def plan(self, obs, rnd: Dict[str, Any]) -> None:
        step = rnd.get("step") or {}
        side = obs.cameras.get("side")
        if side is None or side.rgb is None:
            return
        rgb, K, T = np.array(side.rgb), side.rgb_intrinsics.K(), np.array(side.T_base_camera)
        n = rnd.get("round", 0)
        wps = list(step.get("waypoints") or [])
        objects = rnd.get("objects") or []
        meas = rnd.get("measurements") or {}
        base = os.path.join(self.dir, f"plan_round{n}")

        def px(p):
            Tc = np.linalg.inv(T)
            pc = Tc[:3, :3] @ np.asarray(p, float) + Tc[:3, 3]
            if pc[2] <= 0.05:
                return None
            uv = K @ pc
            return [float(uv[0] / uv[2]), float(uv[1] / uv[2])]

        ordered = [dict(order=i + 1, pixel=px(w["position_m"]), **w) for i, w in enumerate(wps)]

        def save():
            import cv2
            im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            for o in objects:
                u, v = map(int, o["pixel"])
                cv2.drawMarker(im, (u, v), (255, 200, 0), cv2.MARKER_TILTED_CROSS, 8, 1)
                cv2.putText(im, o["id"], (u + 4, v - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 200, 0), 1)
            for mid, m in meas.items():
                if "xyz_m" in m or "point_m" in m:
                    p = px(m.get("xyz_m") or m.get("point_m"))
                    if p:
                        cv2.circle(im, tuple(map(int, p)), 4, (255, 0, 255), 1)
                        cv2.putText(im, mid, (int(p[0]) + 5, int(p[1]) + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                    (255, 0, 255), 1)
            prev = None
            for w in ordered:
                if w["pixel"] is None:
                    continue
                p = tuple(map(int, w["pixel"]))
                if prev is not None:
                    cv2.arrowedLine(im, prev, p, (200, 200, 200), 1, tipLength=0.08)
                col = (0, 0, 230) if w["gripper_after_arrival"] == "closed" else (0, 190, 0)
                cv2.circle(im, p, 5, col, -1)
                cv2.putText(im, str(w["order"]), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
                cv2.putText(im, str(w["order"]), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
                prev = p
            cv2.imwrite(base + ".png", im)
            with open(base + ".json", "w") as fh:
                json.dump(_plain({"round": n, "strategy": step.get("strategy"), "waypoints": ordered,
                                  "measurements": meas, "objects": objects}), fh, indent=1, ensure_ascii=False)
        self.submit(save)


def depth_color(depth_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Depth as a colour image (near: warm, far: cool, invalid: black), for looking at, not measuring."""
    import cv2
    d = np.where(valid & np.isfinite(depth_m), depth_m, np.nan)
    if not np.isfinite(d).any():
        return np.zeros(depth_m.shape + (3,), np.uint8)
    lo, hi = np.nanpercentile(d, 2), np.nanpercentile(d, 98)
    g = np.clip((np.nan_to_num(d, nan=hi) - lo) / max(hi - lo, 1e-6), 0, 1)
    im = cv2.applyColorMap((255 * (1 - g)).astype(np.uint8), cv2.COLORMAP_TURBO)
    im[~np.isfinite(d)] = 0
    return im


# -------------------------------------------------------------------------------------------- the episode
def _arm_cmd_info(a, k, res):
    k = dict(k)
    info = {"code": res if isinstance(res, int) else None, "wait": k.get("wait")}
    if "radius" in k:
        info["radius"] = k.get("radius")
    if len(a) >= 3 and all(isinstance(v, (int, float, np.floating)) for v in a[:3]):
        info["xyz_mm"] = [round(float(v), 1) for v in a[:3]]
    if "angle" in k:
        info["joints"] = [round(float(v), 4) for v in k["angle"][:6]]
    if a and not k.get("angle") and len(a) == 1:
        info["target"] = a[0]
    return info


class EpisodeRecording:
    """Everything recorded for one episode; `attach` before the agent runs, `finish` after (before closing)."""

    def __init__(self, out_dir: str, cameras: bool = True):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.tl = Timeline(os.path.join(out_dir, "timeline.jsonl"))
        self.cameras = cameras
        self.streams: Dict[str, CameraStream] = {}
        self.sampler: Optional[ArmSampler] = None
        self.saver = PlanningSaver(out_dir, self.tl)

    def attach_backend(self, backend) -> None:
        tl = self.tl
        if self.cameras:
            for name, m in backend.mounts.items():
                with tl.span("setup", f"start_camera_{name}"):
                    self.streams[name] = CameraStream(name, m.camera, self.out_dir, tl).start()
        self.sampler = ArmSampler(backend.arm, os.path.join(self.out_dir, "arm_state.csv"), tl).start()
        tl.wrap(backend, "observe", "perceive", "observe", lambda a, k, r: self.saver.observation(r) if r else {})
        tl.wrap(backend, "capture_highres", "camera", lambda a, k, r: f"highres_{(a or ['side'])[0]}")
        tl.wrap(backend, "servo_to", "arm", "servo_to")
        tl.wrap(backend, "actuate_gripper", "arm", lambda a, k, r: "gripper_close" if (a and a[0]) else "gripper_open")
        arm = backend.arm
        tl.wrap(arm, "set_position", "arm", "set_position", _arm_cmd_info)
        tl.wrap(arm, "set_servo_angle", "arm", "set_servo_angle", _arm_cmd_info)
        tl.wrap(arm, "set_gripper_position", "arm",
                lambda a, k, r: "gripper_set", _arm_cmd_info)

    def attach_agent(self, agent) -> None:
        tl = self.tl
        if hasattr(agent, "_ask"):
            def model_info(a, k, r):
                key = a[4] if len(a) > 4 else k.get("key")
                tr = a[3] if len(a) > 3 else k.get("tr")
                calls = ((tr or {}).get("usage") or {}).get("calls") or []
                u = calls[-1] if calls and calls[-1].get("kind") == key else {}
                if len(a) > 2:
                    self.saver.model_call(a[0], a[1], a[2], key, r)
                return {k2: u.get(k2) for k2 in ("latency_s", "cli_duration_api_s", "tokens_in", "tokens_out",
                                                 "tokens_cache_read", "tokens_cache_write", "cost_usd", "effort",
                                                 "served_models", "error")} | {"n_images": len(a[1]) if len(a) > 1 else None}
            tl.wrap(agent, "_ask", "model", lambda a, k, r: a[4] if len(a) > 4 else k.get("key", "ask"), model_info)
        if hasattr(agent, "_plan_round"):
            def plan_info(a, k, r):
                if len(a) > 4:
                    self.saver.plan(a[1], a[4])
                return {"n_waypoints": len(r[1]) if r and r[1] else 0}
            tl.wrap(agent, "_plan_round", "plan", lambda a, k, r: f"plan_round{a[4]['round'] if len(a) > 4 else ''}",
                    plan_info)
        if hasattr(agent, "_observe"):
            tl.wrap(agent, "_observe", "perceive", "agent_observe")
        if hasattr(agent, "run_program"):
            tl.wrap(agent, "run_program", "execute", "run_program",
                    lambda a, k, r: {"n_waypoints": len(a[1]) if len(a) > 1 else None})
        if hasattr(agent, "_look_before_grasp"):
            tl.wrap(agent, "_look_before_grasp", "perceive", "wrist_look_before_grasp")
        # the open agent's return to the start pose: get_skill("go_home") inside spar.open.agent
        import spar.open.agent as oa
        if not getattr(oa.get_skill, "_recorded", False):
            orig = oa.get_skill

            def get_skill(name, *a, **k):
                s = orig(name, *a, **k)
                if name != "go_home":
                    return s
                tl = self.tl

                class _Timed:  # the registry's skill objects are shared: time this use only
                    def __getattr__(self, n):
                        return getattr(s, n)

                    def execute(self, *a2, **k2):
                        with tl.span("home", "go_home"):
                            return s.execute(*a2, **k2)
                return _Timed()
            get_skill._recorded = True
            self._oa_patch = (oa, orig)
            oa.get_skill = get_skill

    def finish(self) -> Dict[str, Any]:
        """Stop the streams and the sampler, write the timeline and the totals. Call before backend.close()."""
        for s in self.streams.values():
            try:
                s.stop()
            except Exception:
                pass
        if self.sampler is not None:
            self.sampler.stop()
        self.saver.close()
        for attr in ("_oa_patch",):
            p = getattr(self, attr, None)
            if p:
                setattr(p[0], "get_skill", p[1])
        self.tl.write()
        timing = summarize_timeline(self.tl.events, self.sampler.motion_segments() if self.sampler else [])
        timing["wall_start"] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self.tl.wall_start))
        timing["video_frames"] = {n: s.n_frames for n, s in self.streams.items()}
        with open(os.path.join(self.out_dir, "timing.json"), "w") as fh:
            json.dump(timing, fh, indent=1)
        return timing


def _union(intervals) -> float:
    tot, end = 0.0, -np.inf
    for a, b in sorted(intervals):
        if b <= end:
            continue
        tot += b - max(a, end)
        end = b
    return tot


def summarize_timeline(events: List[Dict[str, Any]], motion: List[List[float]]) -> Dict[str, Any]:
    by = lambda c: [(e["t0"], e["t1"]) for e in events if e["cat"] == c]
    model = [e for e in events if e["cat"] == "model"]
    span = max([e["t1"] for e in events], default=0.0)
    out = {
        "episode_s": round(span, 2),
        "model_s": round(_union(by("model")), 2),
        "model_calls": len(model),
        "model_api_s": round(sum(e.get("cli_duration_api_s") or 0 for e in model), 2),
        "plan_s": round(_union(by("plan")), 2),
        "perceive_s": round(_union(by("perceive")), 2),
        "execute_s": round(_union(by("execute")), 2),
        "home_s": round(_union(by("home")), 2),
        "arm_moving_s": round(_union(motion), 2),
        "setup_s": round(_union(by("setup")), 2),
    }
    out["plan_local_s"] = round(out["plan_s"] - out["model_s"], 2)  # object table, measuring, checks, images
    out["motion_total_s"] = round(out["execute_s"] + out["home_s"], 2)
    return out


# --------------------------------------------------------------------------------------------------- index
INDEX_FIELDS = ["episode_id", "tag", "trial", "instruction", "config", "calibration_id", "wall_start", "episode_s",
                "model_s", "model_calls", "plan_s", "perceive_s", "execute_s", "home_s", "arm_moving_s",
                "agent_claimed", "backend_fault", "success", "score", "note", "dir"]


def next_trial(out_root: str, tag: str) -> int:
    rows = read_index(out_root)
    return 1 + sum(1 for r in rows if r["tag"] == tag)


def read_index(out_root: str) -> List[Dict[str, str]]:
    p = os.path.join(out_root, "index.csv")
    if not os.path.exists(p):
        return []
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def write_index(out_root: str, rows: List[Dict[str, Any]]) -> None:
    p = os.path.join(out_root, "index.csv")
    with open(p + ".tmp", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(p + ".tmp", p)


def append_index(out_root: str, row: Dict[str, Any]) -> None:
    rows = read_index(out_root)
    rows.append({k: row.get(k, "") for k in INDEX_FIELDS})
    write_index(out_root, rows)


def label(episode_dir: str, success: bool, note: str = "", score: str = "") -> Dict[str, Any]:
    """Set the real outcome of a recorded episode (in its folder and in the index next to it).
    score: partial completion of a multi-object task, e.g. "2/3" (empty: not scored)."""
    episode_dir = os.path.normpath(episode_dir)
    out_root, ep = os.path.dirname(episode_dir), os.path.basename(episode_dir)
    doc = {"success": bool(success), "score": score, "note": note, "labelled": time.strftime("%Y-%m-%dT%H:%M:%S")}
    with open(os.path.join(episode_dir, "outcome.json"), "w") as fh:
        json.dump(doc, fh, indent=1)
    rows = read_index(out_root)
    for r in rows:
        if r["episode_id"] == ep:
            r["success"], r["score"], r["note"] = int(bool(success)), score, note
    write_index(out_root, rows)
    return doc
