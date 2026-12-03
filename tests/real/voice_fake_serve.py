"""The run process of `spar_real.voice` on a fake X5 controller (started by test_voice.py instead of the real one).
Every controller command is appended to <run>/calls.txt. VOICE_FAKE: comma separated
  slow    moves take 30 s        rounds2  two programs, one after the other       nudge  the arm moves by itself
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from fakes import FakeCamera  # noqa: E402
from test_x5_xarm import FakeX5  # noqa: E402

from spar.backends.x5_xarm import X5Settings, X5XArmAPI  # noqa: E402
from spar.backends.xarm import CameraMount, XArmBackend, XArmParams  # noqa: E402
from spar.open.program import Waypoint  # noqa: E402
from spar_real import open_real, runner, voice  # noqa: E402

FLAGS = os.environ.get("VOICE_FAKE", "").split(",")
RUN = Path(sys.argv[2])


class Client(FakeX5):
    moving_until = 0.0

    def _log(self, what):
        with open(RUN / "calls.txt", "a") as f:
            f.write(f"{time.time():.3f} {what}\n")

    def enable_servo(self, on):
        self._log(f"enable {int(on)}")
        super().enable_servo(on)

    def joints(self):
        if "nudge" in FLAGS and (RUN / "state.json").exists() and '"waiting"' in (RUN / "state.json").read_text():
            return [self.q[0] + 2.0, *self.q[1:]]
        if time.monotonic() < self.moving_until:
            self.q[0] += 0.01
        return list(self.q)

    def move_state(self):
        return 0 if time.monotonic() < self.moving_until else 1

    def movj(self, q, vel, acc, dec):
        self._log("move")
        if "slow" in FLAGS:
            self.moving_until = time.monotonic() + 30
        else:
            super().movj(q, vel, acc, dec)

    movl = lambda self, pose, cfg, vel, acc, dec: self.movj(self.ik(pose, cfg, self.q), vel, acc, dec)  # noqa: E731

    def set_do(self, i, v):
        self._log("gripper")

    def stop(self):
        self._log("stop")
        self.moving_until = 0.0

    def disconnect(self):
        self._log("disconnect")


DOWN = np.diag([1.0, -1.0, -1.0])


def program():
    return [Waypoint("above", [0.1, 0.0, 0.2], [0, 0, -1], [0, 1, 0], "open", "coarse", R=DOWN),
            Waypoint("grasp", [0.1, 0.0, 0.1], [0, 0, -1], [0, 1, 0], "closed", "fine", R=DOWN),
            Waypoint("lift", [0.1, 0.0, 0.2], [0, 0, -1], [0, 1, 0], "closed", "fine", R=DOWN)]


class Agent(open_real.RealOpenAgent):
    def __init__(self, cfg, backend, planner, recorder=None):
        self.cfg, self.robot, self.rec, self.opt = cfg, backend, recorder, {"one_pass": True}

    def run(self, instruction, task_id=""):
        self.q_home = list(self.robot.arm.get_servo_angle()[1][:6])
        self.T_home = self.robot.tcp_T_base()
        for _ in range(2 if "rounds2" in FLAGS else 1):
            self.run_program(self.robot, program())
        return {"claimed_success": None}


def prepare(cfg, dry_run):
    x5 = {k: v for k, v in cfg.real["x5"].items() if k in ("speed_percent", "acc_percent")}
    arm = X5XArmAPI(Client(), X5Settings(gripper="do", gripper_wait_s=0.01, **x5))
    arm.client._log(f"speed cap {x5}")
    b = XArmBackend(arm, {"side": CameraMount(FakeCamera(), "base", np.eye(4))},
                    XArmParams(tcp_in_flange_m=[0, 0, 0.17]), {"x": [-1, 1], "y": [-1, 1], "z": [-1, 1]})
    return b, {"calibration_id": "fake"}


runner.prepare = prepare
runner.real_planner = lambda *a, **k: None
open_real.RealOpenAgent = Agent
sys.exit(voice.main(sys.argv[1:]))
