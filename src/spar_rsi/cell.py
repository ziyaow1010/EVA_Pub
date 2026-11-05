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
    """One episode on the robot. gate: "first" (confirm the first arm move), "step" (confirm every move), "none"."""

    def __init__(self, dry_run: bool = False, gate: str = "first", ask: Optional[Callable[[str], bool]] = None):
        self.dry_run, self.gate, self.ask = dry_run, gate, ask

    def run(self, cfg, instruction: str, out_root: Path, one_pass: bool = False) -> Dict[str, Any]:
        from spar_real.runner import run_instruction
        Path(out_root).mkdir(parents=True, exist_ok=True)
        return run_instruction(cfg, instruction, out_root=str(out_root), dry_run=self.dry_run, gate=self.gate,
                               ask=self.ask, one_pass=one_pass)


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

    def __init__(self, judge: Callable[[str, str], bool]):
        self.judge = judge

    def run(self, cfg, instruction: str, out_root: Path, one_pass: bool = False) -> Dict[str, Any]:
        import spar_real.runner as runner
        from spar.planning.vlm import PLAN_SCHEMA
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
