"""Where an episode runs: the real cell (spar_real.runner.run_instruction), or a stand-in without a robot that goes
through the same planner construction, so an arm's state reaches the planner exactly as on the robot."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from spar_rsi.experiment import Arm, ExperimentError


def arm_config(arm: Arm, extra: Optional[Dict[str, Any]] = None):
    """The arm's SPAR config with its planner overrides (and `extra`, e.g. the reviewer's) applied."""
    from spar import SparConfig
    cfg = SparConfig.from_yaml(arm.config)
    for over in (arm.planner or {}, extra or {}):
        for k, v in over.items():
            if not hasattr(cfg.agent.planner, k):
                raise ExperimentError(f"arm {arm.id}: agent.planner has no setting {k!r}")
            setattr(cfg.agent.planner, k, v)
    cfg.agent.planner.validate()
    return cfg


class RealCell:
    """One episode on the robot. gate: "first" (confirm the first arm move), "step" (confirm every move), "none".
    With a recording, the cameras, the arm's state and the commanded motions are recorded (spar_rsi.record); the
    control's stop refuses the next motion and stops the arm."""

    def __init__(self, dry_run: bool = False, gate: str = "first", ask: Optional[Callable[[str], bool]] = None):
        self.dry_run, self.gate, self.ask = dry_run, gate, ask

    def run(self, cfg, instruction: str, out_root: Path, one_pass: bool = False, recording=None,
            control=None) -> Dict[str, Any]:
        from spar_real.runner import run_instruction
        from spar_rsi.record import Control, recorded
        Path(out_root).mkdir(parents=True, exist_ok=True)
        with recorded(cfg, recording, control or Control()):
            return run_instruction(cfg, instruction, out_root=str(out_root), dry_run=self.dry_run, gate=self.gate,
                                   ask=self.ask, one_pass=one_pass)

    def snapshot(self, cfg, cameras=("side", "wrist")) -> Dict[str, Any]:
        from spar_rsi.record import snapshot
        return snapshot(cfg, cameras)

    def preview(self, cfg):
        from spar_rsi.record import Preview
        return Preview(cfg)

    def move_home(self, cfg, open_gripper: bool = False) -> str:
        if self.dry_run:
            return "dry run: nothing moves"
        from spar_rsi.record import move_home
        return move_home(cfg, open_gripper=open_gripper)


class _RecordingPlanner:
    """Answers every call with an empty plan and keeps what it was asked."""
    agent_id, model = "fake_planner", "fake"

    def __init__(self):
        self.asked = []

    def _ask(self, system, images_b64, text, schema):
        self.asked.append({"system": system, "text": text, "schema": schema})
        return {"objects": [], "skill_calls": []}, {"agent_calls": 1}


class FakeCell:
    """No robot and no model: the planner is built the way a real episode builds it (so the arm's state is put in front
    of the instruction), asked once with the pick-and-place plan schema, and `judge(instruction, text_seen)` decides
    whether the episode succeeds. For tests and `spar-rsi selftest`."""

    def __init__(self, judge: Callable[[str, str], bool], pace_s: float = 0.0):
        self.judge, self.pace_s = judge, pace_s  # pace_s: how long a made-up episode lasts (to try the page)

    @staticmethod
    def image(seed: str, t: float = 0.0):
        """A made-up camera image (the colour depends on `seed`, a bar moves with `t`)."""
        import numpy as np
        h = sum(map(ord, seed))
        img = np.zeros((360, 640, 3), np.uint8)
        img[:] = (h * 37 % 200 + 30, h * 91 % 200 + 30, h * 53 % 200 + 30)
        x = int(t * 80) % 600
        img[150:210, x:x + 40] = 255
        return img

    def snapshot(self, cfg, cameras=("side", "wrist")) -> Dict[str, Any]:
        return {c: self.image(c + str(time.time() // 1)) for c in cameras}

    def preview(self, cfg):
        cell = self

        class _Preview:
            t0 = time.monotonic()

            def latest(self):
                return cell.image("preview", time.monotonic() - self.t0)

            def close(self):
                pass
        return _Preview()

    def move_home(self, cfg, open_gripper: bool = False) -> str:
        return "fake cell: nothing moves"

    def run(self, cfg, instruction: str, out_root: Path, one_pass: bool = False, recording=None,
            control=None) -> Dict[str, Any]:
        import spar_real.runner as runner
        from spar.planning.vlm import PLAN_SCHEMA
        if recording is not None:
            n = max(3, int(self.pace_s * 5))
            marks = [(n * (j + 1) // 5, kind) for j, kind in enumerate(("move", "close", "move", "open"))]
            for k in range(n):
                if control is not None and control.stop_requested:
                    break
                recording.frame("side", self.image(instruction, k / 5))
                recording.frame("wrist", self.image("wrist" + instruction, k / 5))
                for kind in (kind for m, kind in marks if m == k):
                    recording.event("actions", kind=kind, start=round(recording.t(), 3),
                                    target_xyz_m=[0.4, 0.0, 0.2], arrived=True)
                time.sleep(self.pace_s / n if self.pace_s else 0.01)
        fake = _RecordingPlanner()
        saved = runner.make_planner
        runner.make_planner = lambda pc, client=None: fake
        try:
            planner = runner.real_planner(cfg.agent.planner, False)
        finally:
            runner.make_planner = saved
        planner._ask("system", [], f"Instruction: {instruction}", PLAN_SCHEMA)
        text = fake.asked[-1]["text"]
        ok = bool(self.judge(instruction, text))
        return {"instruction": instruction, "agent": "classic", "fake_text": text, "claimed_success": ok,
                "failure_category": None if ok else "grasp_failed", "failure_detail": "" if ok else "fake failure",
                "plan": {"object_queries": [{"object_id": "o1", "description": "the object"},
                                            {"object_id": "o2", "description": "the container"}],
                         "ordered_skill_calls": [{"skill_name": "pick_place",
                                                  "semantic_targets": {"pick": "o1", "place": "o2"},
                                                  "grasp_strategy": "top_down_center", "approach": "top_down",
                                                  "placement": "inside"}]},
                "steps": [], "episode_id": time.strftime("%Y%m%d_%H%M%S"), "episode_json": None}
