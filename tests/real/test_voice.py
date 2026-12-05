"""plan / go (`spar_real.voice`) end to end: real processes, files and signals; a fake X5 controller."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/tm004_x5_open_onepass_claude_code.yaml"
DRIVER = ("import sys; from spar_real import voice; voice.SERVE = [sys.executable, {serve!r}, '_serve']; "
          "voice.other_arm_programs = lambda: []; voice.connections_to = lambda ip: 0; "
          "sys.exit(voice.main(sys.argv[1:]))").format(serve=str(ROOT / "tests/real/voice_fake_serve.py"))


class Cell:
    def __init__(self, tmp, flags=""):
        self.out = tmp / "voice"
        self.cal = tmp / "cal.yaml"
        self.cal.write_text("calibration_id: cal_test\ncreated: '2026-12-01T00:00:00'\ncameras: {}\n")
        self.env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "VOICE_FAKE": flags}

    def popen(self, *args):
        return subprocess.Popen([sys.executable, "-c", DRIVER, args[0], "--out", str(self.out), *args[1:]],
                                env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def run(self, *args):
        p = self.popen(*args)
        out, _ = p.communicate(timeout=60)
        return p.returncode, out

    def plan(self, *extra):
        code, out = self.run("plan", "--config", str(CONFIG), "--speed", "20", "--calibration", str(self.cal), *extra,
                             "put the red block into the bowl")
        return code, out

    @property
    def dir(self):
        return self.out / json.loads((self.out / "current.json").read_text())["run"]

    def state(self):
        return json.loads((self.dir / "state.json").read_text())

    def calls(self):
        f = self.dir / "calls.txt"
        return [line.split(" ", 1) for line in f.read_text().splitlines()] if f.exists() else []

    def names(self):
        return [c[1] for c in self.calls()]

    def wait_for(self, cond, timeout=15):
        end = time.monotonic() + timeout
        while not cond():
            assert time.monotonic() < end, (self.names(), (self.dir / "log.txt").read_text()[-2000:])
            time.sleep(0.02)


@pytest.fixture
def cell(tmp_path):
    made = []

    def make(flags=""):
        made.append(Cell(tmp_path, flags))
        return made[-1]
    yield make
    for c in made:
        if c.out.exists():
            c.run("stop")


NEVER_BEFORE_GO = ("enable", "move", "gripper", "stop")


def commands(c):
    return [n for n in c.names() if n.startswith(NEVER_BEFORE_GO)]


def test_plan_shows_the_program_and_sends_nothing_to_the_arm(cell):
    c = cell()
    code, out = c.plan()
    assert code == 0, out
    pid = c.state()["plan"]
    assert f"go {pid}" in out and "grasp" in out and "闭合夹爪" in out and "put the red block" in out
    assert "cal_test" in out and "20%" in out
    assert commands(c) == []
    c.run("reject")
    assert commands(c) == []  # refusing sends nothing either: the arm may be someone else's


def test_go_runs_the_approved_plan_once(cell):
    c = cell()
    c.plan()
    pid = c.state()["plan"]
    code, out = c.run("go", pid)
    assert code == 0, out
    names = commands(c)
    assert names[:2] == ["enable 1", "gripper"]  # no feedback: opened first, whatever an earlier run left
    assert names.count("move") == 4 and names.count("gripper") >= 2 and names[-1] == "enable 0"
    assert any("speed cap" in n and "'speed_percent': 20" in n for n in c.names())
    n = len(names)
    code, out = c.run("go", pid)
    assert code == 3 and len(commands(c)) == n  # an approval is good for one run


def test_go_with_another_id_is_refused(cell):
    c = cell()
    c.plan()
    code, out = c.run("go", "0000000000-1")
    assert code == 3 and c.state()["plan"] in out and commands(c) == []


def test_a_second_round_needs_its_own_approval(cell):
    c = cell("rounds2")
    c.plan()
    first = c.state()["plan"]
    code, out = c.run("go", first)
    assert code == 10, out
    second = c.state()["plan"]
    assert second.endswith("-2") and f"go {second}" in out
    n = commands(c).count("move")
    code, out = c.plan()
    assert code == 2 and "已有一个任务" in out  # a run that has moved is not replaced by a new plan
    assert c.run("go", first)[0] == 3 and commands(c).count("move") == n
    code, out = c.run("go", second)
    assert code == 0 and commands(c).count("move") > n


def test_an_unapproved_plan_is_replaced_by_the_next(cell):
    c = cell()
    c.plan()
    first = c.state()["plan"]
    time.sleep(1.1)
    code, out = c.plan()
    assert code == 0 and c.state()["plan"] != first
    assert c.run("go", first)[0] == 3 and commands(c) == []


def test_a_plan_expires(cell):
    c = cell()
    c.plan("--timeout", "1")
    pid = c.state()["plan"]
    c.wait_for(lambda: c.state()["status"] == "done")
    assert c.run("go", pid)[0] == 3 and commands(c) == []


def test_an_arm_that_moved_since_the_plan_is_not_moved(cell):
    c = cell("nudge")
    c.plan()
    code, out = c.run("go", c.state()["plan"])
    assert code == 3 and "moved" in out and commands(c) == []


@pytest.mark.parametrize("how,limit_s", [(signal.SIGTERM, 1.5), (signal.SIGINT, 1.5), (signal.SIGKILL, 5.5)])
def test_ending_go_stops_the_arm(cell, how, limit_s):
    c = cell("slow")
    c.plan()
    p = c.popen("go", c.state()["plan"])
    c.wait_for(lambda: "move" in c.names())
    time.sleep(0.5)
    t0 = time.time()
    p.send_signal(how)
    c.wait_for(lambda: "disconnect" in c.names())
    stop = next(float(t) for t, n in c.calls() if n == "stop")
    print(f"{how!r}: stop after {stop - t0:.2f} s")
    assert stop - t0 < limit_s
    assert commands(c).count("move") == 1 and commands(c)[-1] == "enable 0"
    p.wait(timeout=10)
    c.wait_for(lambda: c.state()["status"] == "done")
    assert c.state()["exit"] == 130


def test_stop_command_stops_the_arm(cell):
    c = cell("slow")
    c.plan()
    p = c.popen("go", c.state()["plan"])
    c.wait_for(lambda: "move" in c.names())
    code, out = c.run("stop")
    assert code == 0 and "stop" in c.names()
    assert p.wait(timeout=10) == 130


def test_one_pass_without_the_parcel_skill_is_refused(cell):
    c = cell()
    code, out = c.plan("--one-pass")
    assert code == 2 and not (c.out / "current.json").exists()


def test_an_old_calibration_is_refused(cell):
    c = cell()
    old = time.time() - 7 * 86400
    os.utime(c.cal, (old, old))
    code, out = c.plan("--max-calibration-days", "3")
    assert code == 2 and "重新标定" in out and not (c.out / "current.json").exists()
    assert c.plan("--max-calibration-days", "8")[0] == 0


def test_the_text_of_a_parcel_plan_is_one_line_per_parcel():
    import numpy as np
    from fakes import FakeArm, FakeCamera

    from spar.backends.xarm import CameraMount, XArmBackend, XArmParams
    from spar_real.approval import describe_moves, plan_text
    from spar_real.onepass import build_program
    from test_onepass import T, moves
    b = XArmBackend(FakeArm(), {"side": CameraMount(FakeCamera(), "base", np.eye(4))},
                    XArmParams(tcp_in_flange_m=[0, 0, 0.172]), {"x": [0, 1], "y": [-1, 1], "z": [-0.1, 1]})
    p = describe_moves(b, build_program(moves(3), T(0.33, 0.1, 0.37)), "parcels", targets=["p1 -> box"])
    text = plan_text({"id": "r-1", **p})
    assert text.count("抓 (") == 3 and "抓 (40.0, 10.0, 1.0)" in text and "放 (30.0, 40.0, 9.0)" in text
    assert p["grasps"] == 3 and len(text.splitlines()) < 12


def test_joint_turns_are_solved_one_waypoint_after_the_other_on_an_arm_that_does_so():
    """From the starting posture every waypoint but the first looks far away; in execution order the turns are small."""
    from types import SimpleNamespace
    from spar_real.approval import describe

    class Client:
        def joints(self):
            return [0.0] * 9

    class Arm:
        _n, S = 7, SimpleNamespace(max_joint_change_deg=90.0, gripper_held_pulse=200.0)

        def __init__(self):
            self.client = Client()

        def get_servo_angle(self, is_radian=True):
            return 0, [0.0] * 7

        def _solve(self, T, jump):  # J1 goes to 100 x the target's x, J3 twists when that is far from where it is
            q = list(self.client.joints())
            far = abs(100 * T[0, 3] - q[0]) > 30
            return [100 * T[0, 3], 0.0, 170.0 if far else 0.0] + [0.0] * 6, None, None, "", True

    b = SimpleNamespace(arm=Arm(), _T_ctrl_tcp=np.eye(4), _in_workspace=lambda T: True)
    T = lambda x: np.block([[np.eye(3), np.array([[x], [0], [0]])], [np.zeros((1, 3)), 1]])  # noqa: E731
    d = describe(b, "open", [("a", T(0.2), None), ("b", T(0.4), None), ("c", T(0.6), None), ("home", T(0.0), None)])
    assert [s["max_joint_turn_deg"] for s in d["steps"]] == [20, 20, 20, 60] and not d["warnings"]
    assert b.arm.client.joints() == [0.0] * 9  # the real client is untouched
    d = describe(b, "open", [("a", T(0.2), None), ("jump", T(0.6), None)])
    assert d["largest_joint_turn_deg"] == 170 and "jump" in d["warnings"][0]
