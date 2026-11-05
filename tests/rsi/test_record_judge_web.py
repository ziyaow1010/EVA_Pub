"""Recording (cameras, arm state, commanded motions, the stop button), the VLM judge, the person's corrections, and the
web page's API, without a robot: a stand-in RealSense library and backend, the fake cell, a stand-in judge."""
import json
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from spar_rsi.cell import FakeCell
from spar_rsi.experiment import Paths, load_results, schedule
from spar_rsi.judge import JUDGE_SCHEMA, judge_episode
from spar_rsi.loop import AutoOperator, correct, run_round
from spar_rsi.record import Control, Recording, StreamingRealSenseCamera, recorded

from test_rsi import CFG, exp_file, lessons_review


# ------------------------------------------------------------------------------------- a stand-in pyrealsense2
class _Frame:
    def __init__(self, arr):
        self.arr = arr

    def get_data(self):
        return self.arr

    def __bool__(self):
        return True


class _Frameset:
    def __init__(self, n, h, w):
        self.n = n
        self.color = _Frame(np.full((h, w, 3), n % 256, np.uint8))
        self.depth = _Frame(np.full((h, w), 500, np.uint16))

    def keep(self):
        pass

    def get_color_frame(self):
        return self.color

    def get_depth_frame(self):
        return self.depth


def fake_rs(fps=200.0):
    rs = types.ModuleType("pyrealsense2")
    rs.stream = types.SimpleNamespace(color="color", depth="depth")
    rs.format = types.SimpleNamespace(rgb8="rgb8", z16="z16")

    class config:
        def enable_device(self, s):
            pass

        def enable_stream(self, kind, w, h, fmt, f):
            if kind == "color":
                self.size = (w, h)

    class pipeline:
        def start(self, cfg):
            self.size, self.n, self.stopped = cfg.size, 0, False
            intr = types.SimpleNamespace(fx=50.0, fy=50.0, ppx=32.0, ppy=24.0, width=cfg.size[0], height=cfg.size[1],
                                         coeffs=[0, 0, 0, 0, 0])
            stream = types.SimpleNamespace(as_video_stream_profile=lambda: types.SimpleNamespace(
                get_intrinsics=lambda: intr))
            return types.SimpleNamespace(
                get_device=lambda: types.SimpleNamespace(first_depth_sensor=lambda: types.SimpleNamespace(
                    get_depth_scale=lambda: 0.001)),
                get_stream=lambda k: stream)

        def wait_for_frames(self, timeout_ms=5000):
            if self.stopped:
                raise RuntimeError("stopped")
            time.sleep(1.0 / fps)
            self.n += 1
            return _Frameset(self.n, self.size[1], self.size[0])

        def stop(self):
            self.stopped = True

    class align:
        def __init__(self, to):
            pass

        def process(self, fs):
            return fs
    rs.config, rs.pipeline, rs.align = config, pipeline, align
    return rs


class Sink:
    def __init__(self):
        self.got = []

    def frame(self, cam, rgb):
        self.got.append((cam, int(rgb[0, 0, 0])))


def test_a_streaming_camera_records_and_still_gives_fresh_captures(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs())
    sink = Sink()
    cam = StreamingRealSenseCamera("123", sink=sink, name="side", record_fps=50.0, width=64, height=48, fps=200,
                                   depth_width=64, depth_height=48, downsample=2, frames=3, warmup_frames=2)
    cam.start()
    time.sleep(0.1)
    seq0 = cam._seq
    cap = cam.capture()
    assert cap.rgb.shape == (24, 32, 3) and int(cap.rgb_native[0, 0, 0]) > seq0 % 256 - 1  # after the call
    assert np.allclose(cap.depth_m[cap.valid], 0.5)
    cam.stop()
    assert cam._thread is None and len(sink.got) >= 3 and {c for c, _ in sink.got} == {"side"}
    vals = [v for _, v in sink.got]
    assert all(b - a == 4 for a, b in zip(vals, vals[1:]) if b > a)  # every 4th frame (200 / 50 fps)


class FakeBackend:
    def __init__(self):
        self.stopped, self.arm = [], types.SimpleNamespace(position=[400.0, 0.0, 300.0, 3.14, 0.0, 0.0],
                                                           angles=[0.1] * 6, state=2, error_code=0)

    def _allowed(self, kind, T):
        return True

    def servo_to(self, T, pos_tol_m, rot_tol_rad, max_steps, gripper_closed):
        return True, 3

    def actuate_gripper(self, close, steps):
        return 5

    def stop(self, reason="stopped"):
        self.stopped.append(reason)


def test_recorded_backend_logs_motions_and_obeys_the_stop(tmp_path, monkeypatch):
    import spar_real.runner as runner
    from spar import SparConfig
    cfg = SparConfig.from_yaml(CFG)
    fb = FakeBackend()
    monkeypatch.setattr(runner, "build_backend", lambda c, arm=None, calibrated=True: (fb, {}))
    rec, control = Recording(tmp_path / "rec", robot_hz=50.0), Control()
    with recorded(cfg, rec, control, {"robot_hz": 50.0}):
        b, _ = runner.build_backend(cfg)
        assert b._allowed("move", None)
        b.servo_to(np.eye(4), 0.01, 0.1, 10, gripper_closed=True)
        b.actuate_gripper(False, 5)
        time.sleep(0.1)
        control.request_stop(t=1.5)
        assert fb.stopped == ["stopped by the operator"] and not b._allowed("move", None)
    assert runner.build_backend.__name__ == "<lambda>"  # put back
    rec.close()
    acts = [json.loads(x) for x in (tmp_path / "rec" / "actions.jsonl").read_text().splitlines()]
    assert [a["kind"] for a in acts] == ["move", "open"] and acts[0]["gripper_closed"] is True
    assert acts[0]["target_xyz_m"] == [0.0, 0.0, 0.0] and len(acts[0]["target_quat_xyzw"]) == 4
    robot = (tmp_path / "rec" / "robot.jsonl").read_text().splitlines()
    assert len(robot) >= 2 and json.loads(robot[0])["position"][0] == 400.0


def judge_by_color(answer, matches=lambda: True, calls=None):
    """A stand-in for the judge's model: the verdict from `answer(text)`, the set-up check from `matches()`, and a
    failure description."""
    def ask(system, images, text, schema):
        if calls is not None:
            calls.append(next(k for k in ("done", "matches", "what_went_wrong") if k in schema["properties"]))
        if "matches" in schema["properties"]:
            ok = matches()
            return {"matches": ok, "differences": "" if ok else "the bowl is 3 cm further left"}, {}
        if "what_went_wrong" in schema["properties"]:
            assert "Image 1: t = " in text and "gripper closed" in text
            return {"what_went_wrong": "the cup slipped out when lifted", "moment_s": 99.0}, {}
        assert schema == JUDGE_SCHEMA and "Task:" in text and len(images) == 3
        return {"done": answer(text), "confidence": "high", "reason": "the carrot is in the bowl",
                "scene_changed": ""}, {}
    return ask


def test_judge_episode_answers_and_failures():
    img = np.zeros((40, 60, 3), np.uint8)
    ok = judge_episode(judge_by_color(lambda t: True), "put the carrot in the bowl", img, {"side": img, "wrist": img})
    assert ok["done"] is True and ok["confidence"] == "high"
    bad = judge_episode(lambda *a: ({"maybe": 1}, {"error": "no complete JSON"}), "x", img, {"side": img})
    assert "error" in bad and "done" not in bad
    assert "error" in judge_episode(judge_by_color(lambda t: True), "x", img, {})


def test_the_judge_labels_the_round_and_the_arms_learn_from_it(tmp_path):
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG},
                              {"id": "l", "method": "lessons", "config": CFG}], rounds=2, label="judge", judge={"config": CFG})
    judge = judge_by_color(lambda text: "carrot" in text)
    seen = []
    run_round(exp, 0, FakeCell(lambda i, t: True), AutoOperator(human=False), ask=lessons_review(seen), judge=judge,
              out=lambda s: None)
    res = load_results(Paths(exp))
    assert len(res) == 6 and all(x["human_success"] is None for x in res)
    assert {x["task"]: x["success"] for x in res if x["arm"] == "l"} == {"carrot": True, "cube": False, "red": False}
    x = next(x for x in res if x["arm"] == "l" and x["task"] == "carrot")
    assert x["recording_frames"] == 6 and set(x["after_images"]) == {"side", "wrist"} and x["before_image"]
    root = Paths(exp).root
    assert (root / x["before_image"]).exists() and (root / x["recording"] / "frames.jsonl").exists()
    assert len(seen) == 1 and "seen in the cameras afterwards: the carrot is in the bowl" in seen[0]


def test_with_label_human_the_person_is_asked_even_with_a_judge(tmp_path):
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG}], rounds=1, label="human", judge={"config": CFG})
    run_round(exp, 0, FakeCell(lambda i, t: False), AutoOperator(human=False),
              judge=judge_by_color(lambda t: True), out=lambda s: None)
    res = load_results(Paths(exp))
    assert all(x["human_success"] is False and x["judge_success"] is True and x["success"] is False for x in res)


def test_corrections_verdict_end_time_and_void(tmp_path):
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG}], rounds=1, label="judge", judge={"config": CFG})
    run_round(exp, 0, FakeCell(lambda i, t: True), AutoOperator(human=False),
              judge=judge_by_color(lambda t: False), out=lambda s: None)
    correct(exp, 0, "f", "carrot", 0, human_success=True, t_end=12.5)
    x = next(x for x in load_results(Paths(exp)) if x["task"] == "carrot")
    assert x["success"] is True and x["judge_success"] is False and x["t_end"] == 12.5
    correct(exp, 0, "f", "carrot", 0, human_success=None)
    assert next(x for x in load_results(Paths(exp)) if x["task"] == "carrot")["success"] is False
    with pytest.raises(ValueError):
        correct(exp, 0, "f", "carrot", 0, success=True)
    correct(exp, 0, "f", "cube", 0, void=True)
    assert len(load_results(Paths(exp))) == 2
    calls = []
    run_round(exp, 0, FakeCell(lambda i, t: calls.append(i) or True), AutoOperator(human=False),
              judge=judge_by_color(lambda t: True), out=lambda s: None)
    assert calls == ["put the green cube into the cup"] and len(load_results(Paths(exp))) == 3


# ----------------------------------------------------------------------------------------------- the web page
@pytest.fixture
def web(tmp_path):
    from spar_rsi.web import App, make_handler
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG},
                              {"id": "l", "method": "lessons", "config": CFG}], rounds=2, label="judge", judge={"config": CFG})
    app = App(exp, FakeCell(lambda i, t: True), judge=judge_by_color(lambda t: "carrot" in t), ask=lessons_review([]))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield app, base
    srv.shutdown()


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=5) as r:
        body = r.read()
        return json.loads(body) if r.headers.get("Content-Type", "").startswith("application/json") else body


def post(base, body):
    req = urllib.request.Request(base + "/api/act", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def wait_phase(base, phases, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        s = get(base, "/api/state")
        if s["phase"] in phases:
            return s
        time.sleep(0.05)
    raise AssertionError(f"phase stayed {s['phase']}")


def wait_next(base, prev, timeout=10):
    """The next set-up (another item than `prev`) or the end of the round."""
    t = time.time()
    while time.time() - t < timeout:
        s = get(base, "/api/state")
        if s["phase"] in ("done", "round_review") or (s["phase"] == "setup" and s.get("item") != prev):
            return s
        time.sleep(0.05)
    raise AssertionError(f"phase stayed {s['phase']}")


def test_a_round_from_the_web_page(web):
    app, base = web
    assert b"<title>" in get(base, "/")
    assert get(base, "/api/status")["next_round"] == 0
    assert post(base, {"action": "start_round", "round": 0})["result"] == "ok"
    s = wait_phase(base, {"setup"})
    assert s["item"]["i"] == 1 and s["item"]["n"] == 6 and s["ref_rel"] is None
    assert get(base, "/api/live.jpg?cam=side")[:2] == b"\xff\xd8"  # the live view while setting up
    for k in range(6):
        post(base, {"action": "go"})
        s = wait_next(base, s["item"])
        if k == 0:  # the second arm of the same task is shown the first one's set-up
            assert s["ref_rel"] and s["last"]["judge_success"] is not None
    # the round is looked over before the arms update: the judge's verdict on a task learned from is changed
    assert s["phase"] == "round_review" and s["review_round"] == 0 and s["waiting"] == ["l"]
    assert not Paths(app.exp).state("l", 1).exists()
    cube = next(e for e in get(base, "/api/episodes") if e["arm"] == "l" and e["task"] == "cube")
    k = cube["key"]
    r = post(base, {"action": "correct", "round": k[0], "arm": k[1], "task": k[2], "trial": k[3],
                    "human_success": True, "failure_note": ""})
    assert r["result"]["success"] is True and r["result"]["failure_note"] is None and r["result"]["t_end_by"] == "auto"
    seen = []
    app.ask = lessons_review(seen)
    post(base, {"action": "update", "round": 0})
    s = wait_phase(base, {"done"})
    assert s["updates"]["l"] and Paths(app.exp).state("l", 1).exists()
    assert "## What worked this round" in seen[0] and "green cube" in seen[0].split("## What worked this round")[1]
    eps = get(base, "/api/episodes")
    assert len(eps) == 6 and sum(e["human_success"] is not None for e in eps) == 1  # the one corrected above
    fr = get(base, "/api/frames?rec=" + eps[0]["recording"])
    assert len(fr["frames"]["side"]) == 3 and fr["actions"][0]["kind"] == "move"
    assert get(base, "/files/" + fr["frames"]["side"][0]["file"])[:2] == b"\xff\xd8"
    with pytest.raises(urllib.error.HTTPError):
        get(base, "/files/../../../../etc/passwd")
    k = eps[0]["key"]
    r = post(base, {"action": "correct", "round": k[0], "arm": k[1], "task": k[2], "trial": k[3], "t_end": 3.2,
                    "human_success": True})
    assert r["result"]["t_end"] == 3.2 and r["result"]["success"] is True
    assert "## Failures" in get(base, "/api/report").decode()


def test_the_page_stops_an_episode_and_asks_for_the_verdict_when_needed(web):
    app, base = web
    app.exp.label = "human"
    gate = threading.Event()

    class SlowCell(FakeCell):
        def run(self, cfg, instruction, out_root, one_pass=False, recording=None, control=None):
            gate.wait(5)
            return {**super().run(cfg, instruction, out_root, one_pass, recording, control),
                    "claimed_success": not control.stop_requested}
    app.cell = app.op.cell = SlowCell(lambda i, t: True)
    post(base, {"action": "start_round", "round": 0, "arms": ["f"]})
    wait_phase(base, {"setup"})
    post(base, {"action": "go"})
    wait_phase(base, {"running"})
    assert post(base, {"action": "stop"})["result"] is True
    gate.set()
    s = wait_phase(base, {"label"})
    assert s["need"] and s["judged"]["done"] in (True, False) and set(s["images"]) >= {"before", "after_side"}
    item = s["item"]
    post(base, {"action": "label", "verdict": "n", "note": "stopped: it went for the wrong bowl"})
    wait_next(base, item)
    x = load_results(Paths(app.exp))[0]
    assert x["stopped_by_operator"] and x["human_success"] is False and x["label_note"].startswith("stopped")
    post(base, {"action": "quit"})
    wait_phase(base, {"done"})


def test_a_page_on_the_network_needs_the_token(tmp_path):
    from spar_rsi.web import App, make_handler
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG}], rounds=1)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(App(exp, FakeCell(lambda i, t: True), token="s3cret")))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    with pytest.raises(urllib.error.HTTPError):
        get(base, "/api/state")
    assert get(base, "/api/state?token=s3cret")["phase"] == "idle"
    srv.shutdown()


# ------------------------------------------------------------------------------- what the AI decides instead
def test_release_time_and_frames_for_the_judge(tmp_path):
    from spar_rsi.record import pick_frames, release_time
    rec = Recording(tmp_path / "r")
    for k in range(12):
        rec.frame("side", np.full((36, 64, 3), k * 20, np.uint8))
    for kind in ("open", "close", "move", "open", "move", "open"):
        rec.event("actions", kind=kind, start=0.0)
    rec.close()
    acts = [json.loads(x) for x in (tmp_path / "r" / "actions.jsonl").read_text().splitlines()]
    assert release_time(tmp_path / "r") == round(acts[3]["t"], 2)  # the first opening after the last closing
    fr = pick_frames(tmp_path / "r", k=4)
    assert len(fr) == 4 and int(fr[-1][1][0, 0, 0]) == 220  # the last frame is always there


def test_void_hints():
    from spar_rsi.loop import void_hint
    assert void_hint({}, False, {"matches": False, "differences": "bowl 3 cm left"}).startswith("set-up did not match")
    assert void_hint({"backend_fault": "controller error 31"}, False, None).startswith("arm fault")
    assert void_hint({"backend_fault": "stopped by the operator"}, True, None) is None
    rec = {"plan": {"status": "error", "rationale": "request_failed: URLError(ConnectionRefusedError)"}}
    assert void_hint(rec, False, None).startswith("the model did not answer")
    assert void_hint({"failure_category": "grasp_failed"}, False, {"matches": True}) is None


def test_without_a_person_the_ai_ends_and_describes_the_episodes(tmp_path):
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG}], rounds=1, label="judge",
                   judge={"config": CFG})
    calls = []
    run_round(exp, 0, FakeCell(lambda i, t: True), AutoOperator(human=False),
              judge=judge_by_color(lambda text: "carrot" in text, calls=calls), out=lambda s: None)
    res = {x["task"]: x for x in load_results(Paths(exp))}
    ok, bad = res["carrot"], res["cube"]
    assert ok["success"] and ok["t_end_by"] == "auto" and 0 <= ok["t_end"] <= ok["time_s"] + 1
    assert ok["failure_note"] is None and bad["failure_note"] == "the cup slipped out when lifted"
    assert bad["t_end_by"] == "auto" and bad["t_end"] < 99.0  # clamped to the recording
    assert calls.count("what_went_wrong") == 2 and calls.count("matches") == 0  # no set-up check without a camera view
    correct(exp, 0, "f", "cube", 0, t_end=0.5)
    x = next(x for x in load_results(Paths(exp)) if x["task"] == "cube")
    assert x["t_end"] == 0.5 and x["t_end_by"] == "person"


def test_the_page_checks_the_set_up_before_starting(web):
    app, base = web
    answers = iter([False, False, True] + [True] * 50)  # opened: wrong; start: still wrong; start again: right
    app.judge = judge_by_color(lambda t: "carrot" in t, matches=lambda: next(answers))
    post(base, {"action": "start_round", "round": 0, "arms": ["f"]})
    s = wait_phase(base, {"setup"})
    for _ in range(100):
        s = get(base, "/api/state")
        if s["setup_check"] and not s["setup_check"].get("running"):
            break
        time.sleep(0.05)
    assert s["setup_check"]["matches"] is False and s["setup_check"]["when"] == "opened"
    post(base, {"action": "go"})
    for _ in range(100):
        s = get(base, "/api/state")
        if s.get("mismatch"):
            break
        time.sleep(0.05)
    assert s["phase"] == "setup" and s["setup_check"]["when"] == "start"
    item = s["item"]
    post(base, {"action": "go"})  # checked again: right this time
    s = wait_next(base, item)
    x = load_results(Paths(app.exp))[0]
    assert x["setup_check"]["matches"] is True and x["void_hint"] is None
    item = s["item"]
    post(base, {"action": "go"})
    s = wait_next(base, item)
    post(base, {"action": "quit"})
    wait_phase(base, {"done"})


def test_the_review_reads_what_the_judge_saw_and_the_recording_showed():
    from spar_rsi.evolve import _result_line
    line = _result_line({"judge_success": False, "judge_reason": "the cup lies on its side", "time_s": 40,
                         "failure_note": "the cup slipped out when lifted at 12 s", "label_note": ""}, "judge")
    assert line.startswith("result: not done; seen in the cameras afterwards: the cup lies on its side")
    assert "what the recording shows: the cup slipped out when lifted at 12 s" in line


def test_small_rounds_take_the_tasks_in_turn_and_the_full_rounds_take_all(tmp_path):
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG},
                              {"id": "l", "method": "lessons", "config": CFG},
                              {"id": "b", "method": "none", "config": CFG, "rounds": "full"}],
                   rounds=5, tasks_per_round=1, full_rounds=[4],
                   tasks=[{"id": t, "instruction": f"put the {t} in the bowl", "split": "evolve"}
                          for t in ("carrot", "corn", "chili")] + [{"id": "cube", "instruction": "put the cube in the cup",
                                                                     "split": "heldout"}])
    per_round = [[t.id for t in exp.tasks_in(r)] for r in range(5)]
    assert all(len(x) == 1 for x in per_round[:4]) and sorted(sum(per_round[:3], [])) == ["carrot", "chili", "corn"]
    assert per_round[3] == per_round[0] and per_round[4] == ["carrot", "corn", "chili", "cube"]
    assert exp.arm("b").rounds == [4] and len(schedule(exp, 0)) == 2 and len(schedule(exp, 4)) == 12
    for r in range(5):
        run_round(exp, r, FakeCell(lambda i, t: "note:" in t), AutoOperator(), ask=lessons_review([]),
                  out=lambda s: None)
    assert Paths(exp).state("l", 4).exists() and len(load_results(Paths(exp))) == 2 * 4 + 12
    from spar_rsi.report import curve, markdown
    cv = curve(exp)
    assert [p["round"] for p in cv["l"]] == [0, 1, 2, 3, 4] and cv["b"][0]["n"] == 3
    assert "Learning curve" in markdown(exp)


def test_the_ai_outputs_can_be_edited_and_stay_edited(tmp_path):
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG}], rounds=1, label="judge",
                   judge={"config": CFG})
    run_round(exp, 0, FakeCell(lambda i, t: True), AutoOperator(human=False),
              judge=judge_by_color(lambda t: False), out=lambda s: None)
    x = next(x for x in load_results(Paths(exp)) if x["task"] == "carrot")
    assert x["failure_note"] == "the cup slipped out when lifted" and x["t_end_by"] == "auto"
    x = correct(exp, 0, "f", "carrot", 0, failure_note="it took the red bowl, not the blue one",
                void_hint_dismissed=True)
    assert x["failure_note_by"] == "person" and x["void_hint_dismissed"]
    x = correct(exp, 0, "f", "carrot", 0, human_success=True)  # now a success: the person's note stays
    assert x["success"] and x["failure_note"] == "it took the red bowl, not the blue one"
    assert x["t_end_by"] == "auto" and x["t_end"] is not None  # when the gripper let go
    y = correct(exp, 0, "f", "cube", 0, human_success=True)  # the AI's note goes with the AI's verdict
    assert y["failure_note"] is None and y["failure_moment_s"] is None
