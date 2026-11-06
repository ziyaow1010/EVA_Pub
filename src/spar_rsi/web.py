"""spar-rsi web: run the rounds from a web page, and look through what was recorded.

Run: the page shows what to set up (with the first set-up of the task in this round next to the live side camera, and
the judge's check of the scene: as soon as the page opens, on demand, and again when the person presses start),
starts the episode, shows the cameras while it runs with a stop button, asks to confirm the first move (gate
"first"), and shows the judge's verdict, which the person can correct at any time. The person's verdict is asked for
only when the experiment needs it (label: human, or the judge gave none).

End of a round (review_before_update): the round's episodes with what the judge's model decided (verdict, end,
failure note, perhaps void), each editable, before the person lets the arms update from them.

Review: every episode with its images before and after, the recorded frames with the agent's motions on a timeline,
the moment the task was done or lost (t_end), and the verdicts; corrections are appended to results.jsonl.

The server uses only the standard library. It listens on 127.0.0.1 unless told otherwise; on another address every
request needs the token it prints (the page's buttons move the arm).
"""
from __future__ import annotations

import json
import os
import secrets
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from spar_rsi.experiment import Experiment, Paths, key, load_results, schedule
from spar_rsi.record import jpeg_bytes

PAGE = Path(__file__).with_name("web_page.html")
ROW_FIELDS = ("round", "arm", "method", "task", "trial", "split", "instruction", "success", "human_success",
              "judge_success", "judge_confidence", "judge_reason", "judge_scene_changed", "judge_error",
              "claimed_success", "failure_category", "time_s", "t_end", "t_end_by", "label_note", "failure_note",
              "failure_moment_s", "failure_note_by", "setup_check", "void_hint", "void_hint_dismissed", "stopped_by_operator", "stop_t", "before_image",
              "after_images", "recording", "backend_fault", "ts", "corrected_ts")


def row_summary(x: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: x.get(k) for k in ROW_FIELDS}
    out["key"] = list(key(x))
    return out


class WebOperator:
    """The operator of spar_rsi.loop, answered from the page. The loop's thread blocks in setup / ask / label until
    the page posts the answer."""

    def __init__(self, cell, root=None):
        self.cell, self.root = cell, root
        self.cond = threading.Condition()
        self.state: Dict[str, Any] = {"phase": "idle", "log": []}
        self._reply = None
        self._before = None
        self.preview = None
        self.recording = None
        self.control = None
        self.cfg = None
        self.check, self.ref_img, self.start_check, self._check_seq = None, None, None, 0

    # ------------------------------------------------------------------------------------------- page side
    def snapshot_state(self) -> Dict[str, Any]:
        with self.cond:
            s = dict(self.state)
            s["log"] = list(s["log"][-60:])
            if s.get("t_start") and s["phase"] in ("running", "confirm"):
                s["elapsed_s"] = round(time.monotonic() - s["t_start"], 1)
            s.pop("t_start", None)
            return s

    def reply(self, value) -> bool:
        with self.cond:
            if self.state["phase"] not in ("setup", "confirm", "label"):
                return False
            self._reply = value
            self.cond.notify_all()
            return True

    def stop(self) -> bool:
        c = self.control
        if c is None or self.state["phase"] not in ("running", "confirm"):
            return False
        t = round(self.recording.t(), 2) if self.recording is not None else None
        c.request_stop("stopped by the operator", t)
        self.log(f"stop asked at {t} s")
        if self.state["phase"] == "confirm":
            self.reply(False)
        return True

    def live(self, cam: str):
        if self.state["phase"] in ("setup", "checking") and self.preview is not None and cam == "side":
            try:
                return self.preview.latest()
            except Exception:
                return None
        if self.state["phase"] in ("running", "confirm") and self.recording is not None:
            x = self.recording.latest.get(cam)
            return None if x is None else x[1]
        return None

    def run_check(self, when: str):
        """The judge's set-up check on the live side camera; the newest check wins on the page."""
        if self.check is None or self.preview is None:
            return None
        with self.cond:
            self._check_seq += 1
            seq = self._check_seq
            self.state["setup_check"] = {"running": True, "when": when}
        live = None
        for _ in range(20):  # the live view may need a moment after the camera opened
            try:
                live = self.preview.latest()
            except Exception:
                live = None
            if live is not None:
                break
            time.sleep(0.1)
        res = {"error": "no live image"} if live is None else self.check(live, self.ref_img)
        res = {**res, "when": when}
        with self.cond:
            if seq == self._check_seq:
                self.state["setup_check"] = res
                self.cond.notify_all()
        return res

    def request_check(self) -> bool:
        if self.state["phase"] != "setup" or self.check is None:
            return False
        threading.Thread(target=self.run_check, args=("asked",), daemon=True).start()
        return True

    def log(self, line: str) -> None:
        with self.cond:
            self.state["log"] = (self.state["log"] + [f"{time.strftime('%H:%M:%S')} {line}"])[-300:]

    def set(self, **kw) -> None:
        with self.cond:
            self.state.update(kw)
            self.cond.notify_all()

    def _wait(self, phase: str, **info):
        with self.cond:
            self.state.update(phase=phase, **info)
            self._reply = None
            self.cond.notify_all()
            while self._reply is None:
                self.cond.wait(timeout=0.5)
            r, self._reply = self._reply, None
            return r

    # ------------------------------------------------------------------------------------------- loop side
    def setup(self, i, n, item, task, arm, ref=None, cfg=None, check=None) -> str:
        self.cfg, self.check, self.start_check = cfg, check, None
        self._before = None
        self.ref_img = None
        if ref:
            try:
                from PIL import Image
                import numpy as np
                self.ref_img = np.asarray(Image.open(ref).convert("RGB"))
            except OSError:
                pass
        try:
            self.preview = self.cell.preview(cfg) if cfg is not None else None
        except Exception as e:
            self.preview = None
            self.log(f"no live view: {e!r}"[:200])
        info = {"item": {"i": i + 1, "n": n, "round": item["round"], "trial": item["trial"] + 1, "arm": arm.id,
                         "method": arm.method, "task": task.id, "split": task.split,
                         "instruction": task.instruction, "setup": task.setup},
                "ref_rel": os.path.relpath(ref, self.root) if ref and self.root else None, "judged": None,
                "question": None, "need": False, "images": {}, "setup_check": None, "mismatch": False}
        with self.cond:
            self.state.update(phase="setup", **info)
        if self.check is not None and self.preview is not None:
            threading.Thread(target=self.run_check, args=("opened",), daemon=True).start()
        try:
            a = self._wait("setup")
            while a == "go" and self.check is not None and self.preview is not None:
                self.set(phase="checking")
                res = self.run_check("start")
                self.start_check = res
                if not res or res.get("matches") is not False:
                    break
                a = self._wait("setup", mismatch=True)  # "go_anyway", or "go" after fixing it: checked again
            if a == "go_anyway":
                a = "go"
            if a == "go" and self.preview is not None:
                self._before = self.preview.latest()
        finally:
            if self.preview is not None:
                try:
                    self.preview.close()
                except Exception as e:
                    self.log(f"closing the live view: {e!r}"[:200])
                self.preview = None
        return a if a in ("go", "skip", "quit") else "skip"

    def before_image(self):
        b, self._before = self._before, None
        return b

    def running(self, recording, control) -> None:
        self.recording, self.control = recording, control
        self.set(phase="running", t_start=time.monotonic(), question=None)

    def ask(self, question: str) -> bool:
        """The motion gate (spar_real.runner.operator_gate): confirm a move from the page."""
        if self.control is not None and self.control.stop_requested:
            return False
        a = self._wait("confirm", question=question)
        self.set(phase="running", question=None)
        return a is True

    def images(self, saved) -> None:
        self.set(images=dict(saved))

    def judging(self) -> None:
        self.recording = None
        self.set(phase="judging")

    def label(self, rec, task, arm, dt, judged=None, need=True) -> Dict[str, Any]:
        self.recording, self.control = None, None
        info = {"judged": judged, "need": need, "dt": round(dt, 1), "claimed": rec.get("claimed_success"),
                "failure": rec.get("failure_category"), "fault": rec.get("backend_fault")}
        if not need:
            self.set(**info)
            return {"void": False, "human": None, "note": ""}
        a = self._wait("label", **info) or {}
        if a.get("verdict") == "x":
            return {"void": True, "human": None, "note": ""}
        human = {"y": True, "n": False}.get(a.get("verdict"))
        if human is None and judged and judged.get("done") is not None:
            human = judged["done"]  # "as the judge says", confirmed by the person
        return {"void": False, "human": human, "note": a.get("note", "")}

    def result(self, row) -> None:
        self.set(last=row_summary(row))

    def updated(self, row) -> None:
        with self.cond:
            if self.state.get("last") and self.state["last"]["key"] == list(key(row)):
                self.state["last"] = row_summary(row)


class App:
    """The experiment, the cell, the operator, and the thread that runs a round."""

    def __init__(self, exp: Experiment, cell, judge=None, ask=None, token: Optional[str] = None):
        self.exp, self.cell, self.judge, self.ask, self.token = exp, cell, judge, ask, token
        self.paths = Paths(exp)
        self.op = WebOperator(cell, self.paths.root)
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()

    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start_round(self, r: int, arms: Optional[List[str]] = None) -> str:
        from spar_rsi.loop import run_round
        if self.busy():
            return "a round is running"
        if not 0 <= r < self.exp.rounds:
            return f"round must be 0..{self.exp.rounds - 1}"

        def work():
            from spar_rsi.loop import round_complete
            self.op.set(phase="starting", round=r, last=None, error=None, updates=None)
            gate = self.exp.review_before_update
            try:
                res = run_round(self.exp, r, self.cell, self.op, arms=arms, out=self.op.log, judge=self.judge,
                                ask=self.ask, evolve=not gate)
                waiting = [a.id for a in self.exp.arms if a.method != "none" and a.runs_in(r)
                           and r + 1 < self.exp.rounds and round_complete(self.exp, self.paths, a.id, r)
                           and not self.paths.state(a.id, r + 1).exists()]
                if gate and waiting:
                    self.op.set(phase="round_review", review_round=r, waiting=waiting)
                else:
                    self.op.set(phase="done", updates={a: bool(v) for a, v in res["updates"].items()})
            except Exception as e:
                self.op.log("".join(traceback.format_exception_only(type(e), e)).strip()[:400])
                self.op.set(phase="error", error=repr(e)[:400])
        self.thread = threading.Thread(target=work, daemon=True, name="rsi-round")
        self.thread.start()
        return "ok"

    def update(self, r: int) -> Dict[str, Any]:
        """The updates after round r for the arms whose round is complete and has every verdict (e.g. after the
        person confirmed the last ones)."""
        from spar_rsi.evolve import evolve_arm
        from spar_rsi.loop import round_complete, summary_of, verdicts_missing
        out = {}
        for a in self.exp.arms:
            if a.method == "none" or r + 1 >= self.exp.rounds:
                continue
            if not round_complete(self.exp, self.paths, a.id, r):
                out[a.id] = "round not complete"
            elif verdicts_missing(self.exp, self.paths, a.id, r):
                out[a.id] = f"{verdicts_missing(self.exp, self.paths, a.id, r)} episodes without a verdict"
            else:
                out[a.id] = summary_of(evolve_arm(self.exp, self.paths, a.id, r, ask=self.ask))
        return out

    def status(self) -> Dict[str, Any]:
        res = load_results(self.paths)
        grid = []
        for r in range(self.exp.rounds):
            row = {"round": r, "arms": {}}
            for a in self.exp.arms:
                if not a.runs_in(r):
                    continue
                total = len([s for s in schedule(self.exp, r, [a.id])])
                xs = [x for x in res if x["arm"] == a.id and int(x["round"]) == r]
                row["arms"][a.id] = {"done": len(xs), "total": total, "success": sum(bool(x["success"]) for x in xs),
                                     "judge_only": sum(1 for x in xs if x.get("human_success") is None
                                                       and x.get("judge_success") is not None),
                                     "state": a.method == "none" or r == 0 or self.paths.state(a.id, r).exists()}
            grid.append(row)
        nxt = next((g["round"] for g in grid if any(v["done"] < v["total"] for v in g["arms"].values())), None)
        return {"name": self.exp.name, "rounds": self.exp.rounds, "label": self.exp.label,
                "judge": bool(self.exp.judge), "arms": [{"id": a.id, "method": a.method, "rounds": a.rounds}
                                                         for a in self.exp.arms],
                "tasks": [{"id": t.id, "split": t.split, "instruction": t.instruction} for t in self.exp.tasks],
                "grid": grid, "next_round": nxt, "busy": self.busy()}

    def describe(self, k) -> str:
        """The judge watches the recording of an episode and says what went wrong (in the background)."""
        from spar_rsi.experiment import update_result
        from spar_rsi.judge import describe_failure, judge_ask
        from spar_rsi.record import pick_frames, read_jsonl
        row = next((x for x in load_results(self.paths) if list(key(x)) == list(k)), None)
        if row is None or not row.get("recording"):
            return "no recording"
        jask = self.judge or judge_ask(self.exp, self.exp.arm(row["arm"]))
        if jask is None:
            return "no judge in this experiment"
        rdir = self.paths.root / row["recording"]

        def work():
            d = describe_failure(jask, row["instruction"], pick_frames(rdir), read_jsonl(rdir / "actions.jsonl"),
                                 row.get("judge_reason") or "")
            if "error" in d:
                self.op.log(f"failure description: {d['error']}"[:200])
                return

            def change(x):
                if x.get("failure_note_by") == "person":
                    return None
                x.update(failure_note=d["what_went_wrong"], failure_moment_s=d["moment_s"])
                if x.get("t_end_by") != "person" and d["moment_s"] is not None:
                    x.update(t_end=d["moment_s"], t_end_by="auto")
                return x
            update_result(self.paths, tuple(k), change)
            self.op.log(f"failure description of {k[1]} {k[2]}: done")
        threading.Thread(target=work, daemon=True).start()
        return "asked"

    def frames(self, rel: str) -> Dict[str, Any]:
        d = self.safe(rel)
        out: Dict[str, Any] = {"frames": {}, "actions": [], "meta": {}}
        if d is None or not d.is_dir():
            return out
        for name, target in (("frames.jsonl", None), ("actions.jsonl", "actions")):
            p = d / name
            if not p.exists():
                continue
            for line in p.read_text().splitlines():
                try:
                    x = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if target:
                    out[target].append(x)
                else:
                    out["frames"].setdefault(x["cam"], []).append({"t": x["t"], "file": f"{rel}/{x['file']}"})
        if (d / "meta.json").exists():
            out["meta"] = json.loads((d / "meta.json").read_text())
        return out

    def safe(self, rel: str) -> Optional[Path]:
        root = self.paths.root.resolve()
        p = (root / rel).resolve()
        return p if p == root or root in p.parents else None


def make_handler(app: App):
    page = PAGE.read_text()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str).encode(), "application/json")

        def _ok(self, q) -> bool:
            if app.token and q.get("token", [""])[0] != app.token and self.headers.get("X-Token") != app.token:
                self._send(403, b"token required", "text/plain")
                return False
            return True

        def do_GET(self):
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if not self._ok(q):
                return
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(200, page.encode(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    return self._json({**app.op.snapshot_state(), "busy": app.busy()})
                if u.path == "/api/status":
                    return self._json(app.status())
                if u.path == "/api/episodes":
                    rows = sorted(load_results(app.paths), key=lambda x: (int(x["round"]), x.get("ts", "")))
                    return self._json([row_summary(x) for x in rows])
                if u.path == "/api/frames":
                    return self._json(app.frames(q.get("rec", [""])[0]))
                if u.path == "/api/curve":
                    from spar_rsi.report import curve
                    return self._json(curve(app.exp) if app.exp.rounds > 1 else {})
                if u.path == "/api/report":
                    from spar_rsi.report import failures, markdown
                    text = markdown(app.exp) + "\n## Failures\n" + failures(app.exp)
                    return self._send(200, text.encode(), "text/plain; charset=utf-8")
                if u.path == "/api/live.jpg":
                    img = app.op.live(q.get("cam", ["side"])[0])
                    if img is None:
                        return self._send(404, b"", "text/plain")
                    return self._send(200, jpeg_bytes(img, 640, 75), "image/jpeg")
                if u.path.startswith("/files/"):
                    p = app.safe(u.path[len("/files/"):])
                    if p is None or not p.is_file():
                        return self._send(404, b"", "text/plain")
                    ctype = {".jpg": "image/jpeg", ".png": "image/png", ".json": "application/json"}.get(
                        p.suffix, "application/octet-stream")
                    return self._send(200, p.read_bytes(), ctype)
                return self._send(404, b"not found", "text/plain")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            u = urlparse(self.path)
            if not self._ok(parse_qs(u.query)):
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad json"}, 400)
            try:
                return self._json(act(app, body))
            except Exception as e:
                return self._json({"error": repr(e)[:300]}, 400)

    return Handler


def act(app: App, b: Dict[str, Any]) -> Dict[str, Any]:
    """What a button on the page does."""
    from spar_rsi.loop import correct
    a, op = b.get("action"), app.op
    if a == "start_round":
        return {"result": app.start_round(int(b["round"]), b.get("arms") or None)}
    if a in ("go", "go_anyway", "skip", "quit"):
        return {"result": op.reply(a)}
    if a == "check_setup":
        return {"result": op.request_check()}
    if a == "describe":
        return {"result": app.describe([b["round"], b["arm"], b["task"], b["trial"]])}
    if a == "stop":
        return {"result": op.stop()}
    if a == "answer":
        return {"result": op.reply(bool(b.get("yes")))}
    if a == "label":
        return {"result": op.reply({"verdict": b.get("verdict"), "note": b.get("note", "")})}
    if a in ("home", "open_gripper"):
        if op.state["phase"] in ("running", "confirm", "judging"):
            return {"error": "an episode is running"}
        cfg = op.cfg
        if cfg is None:
            from spar_rsi.cell import arm_config
            cfg = arm_config(app.exp.arms[0])
        msg = app.cell.move_home(cfg, open_gripper=(a == "open_gripper"))
        op.log(f"{a}: {msg}")
        return {"result": msg}
    if a == "correct":
        changes = {k: b[k] for k in ("human_success", "label_note", "t_end", "void", "failure_note",
                                     "void_hint_dismissed") if k in b}
        if "t_end" in changes and changes["t_end"] not in (None, ""):
            changes["t_end"] = round(float(changes["t_end"]), 2)
        elif "t_end" in changes:
            changes["t_end"] = None
        row = correct(app.exp, b["round"], b["arm"], b["task"], b["trial"], **changes)
        if (row.get("success") is False and not row.get("failure_note") and row.get("recording")
                and not changes.get("void") and (app.exp.judge or app.judge)):
            app.describe(list(key(row)))  # a verdict turned to "not done": the judge's model says what went wrong
        if op.state.get("last") and op.state["last"]["key"] == list(key(row)):
            op.set(last=row_summary(row))
        return {"result": "void" if changes.get("void") else row_summary(row)}
    if a == "update":
        if app.busy():
            return {"error": "a round is running"}
        res = app.update(int(b["round"]))
        if op.state["phase"] == "round_review":
            op.set(phase="done", updates=res)
        return {"result": res}
    if a == "skip_update":
        if op.state["phase"] == "round_review":
            op.set(phase="done", updates={})
        return {"result": "ok"}
    return {"error": f"unknown action {a!r}"}


def serve(exp: Experiment, cell, host: str = "127.0.0.1", port: int = 8765, judge=None, ask=None,
          out: Callable[[str], None] = print) -> None:
    token = None if host in ("127.0.0.1", "localhost", "::1") else secrets.token_urlsafe(12)
    app = App(exp, cell, judge=judge, ask=ask, token=token)
    if hasattr(cell, "ask") and getattr(cell, "ask", None) is None:
        cell.ask = app.op.ask  # the motion gate asks on the page
    srv = ThreadingHTTPServer((host, port), make_handler(app))
    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '::') else host}:{port}/" + (f"?token={token}" if token else "")
    out(f"spar-rsi web: {exp.name}, results in {Paths(exp).root}\n  open {url}"
        + ("" if not token else "\n  (listening on the network: the token in the address is required)"))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
