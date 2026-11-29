"""Stepwise execution (ablation): one waypoint per model call, no return home inside a program."""
import json

import numpy as np

from spar import SparConfig
from spar.open import OpenAgent
from spar.open.agent import STEPWISE_NOTE

from tests.contracts.test_open_agent import FakeRobot, ScriptedModel


class Remaining(ScriptedModel):
    """Plans above/grip/lift; inside the program always writes what is still left; then reviews."""

    def _ask(self, system, images_b64, text, schema):
        if "difficulty" in schema["properties"]:
            return dict(self.triage), {"agent_calls": 1}
        self.systems.append(system); self.calls.append((len(images_b64), text))
        ans = {"assessment": "", "task_done": False, "success_criteria": ["cube in the air"], "challenges": [],
               "strategy": "grip from above", "measure": [], "request_knowledge": [], "calculation": "",
               "waypoints": [], "status": "ok"}
        wp = lambda name, z, g, **k: dict({"name": name, "position_m": [0.5, 0.0, z], "approach": [0, 0, -1],  # noqa: E731
                                          "closing_axis": [0, 1, 0], "gripper_after_arrival": g, "precision": "fine",
                                          "if_blocked": "continue", "must_hold": False, "until_blocked": False}, **k)
        plan = [wp("above", 0.14, "open"), wp("grip", 0.04, "closed", must_hold=True), wp("lift", 0.21, "closed")]
        if "This is the first round" in text:
            ans["waypoints"] = plan
        elif "middle of your program" in text:
            done = len(json.loads(text.split("so far:\n")[1].split("\n\n")[0]))
            ans["waypoints"] = plan[done:]
        else:
            ans["task_done"] = True
        return ans, {"agent_calls": 1}


def _cfg(**k):
    return SparConfig.from_dict({"open_agent": dict({"enabled": True, "execution": "stepwise"}, **k)})


def test_stepwise_calls_the_model_after_every_waypoint_and_goes_home_only_at_the_end():
    robot, model = FakeRobot(), Remaining()
    tr = OpenAgent(_cfg(), robot, model).run("lift the cube")
    assert tr["claimed_success"] is True and tr["n_attempts"] == 1
    # triage + plan + 2 calls inside the program (after above, after grip) + review
    assert tr["usage"]["agent_calls"] == 5
    rnd = tr["rounds"][0]
    assert [e["name"] for e in rnd["execution"]] == ["above", "grip", "lift"]
    assert len(rnd["substeps"]) == 3
    # moves: above, grip, lift, home: no home in between, and the grip is held across calls
    assert len(robot.moves) == 4 and robot.grips == [True]
    assert robot.moves[2][1] is True and robot.moves[3][1] is True
    assert all(STEPWISE_NOTE in s for s in model.systems)
    mid = model.calls[1][1]
    assert "not at its start pose" in mid and "The gripper is now open" in mid
    assert "The gripper is now closed" in model.calls[2][1]


def test_sparse_prompt_has_no_stepwise_note():
    model = Remaining()
    OpenAgent(SparConfig.from_dict({"open_agent": {"enabled": True}}), FakeRobot(), model).run("lift the cube")
    assert all(STEPWISE_NOTE not in s for s in model.systems)


def test_a_lost_grip_carries_over_between_calls_and_aborts():
    robot, model = FakeRobot(), Remaining()
    widths = iter([0.03] + [0.001] * 20)  # grip closes on the cube, then it slips out during the lift
    robot.gripper_width_m = lambda: next(widths)
    tr = OpenAgent(_cfg(max_rounds=1), robot, model).run("lift the cube")
    log = tr["rounds"][0]["execution"]
    assert log[-1]["name"] == "lift" and log[-1].get("lost_grip") is True


def test_call_cap_ends_the_episode_and_is_recorded():
    tr = OpenAgent(_cfg(max_model_calls=3), FakeRobot(), Remaining()).run("lift the cube")
    assert tr["failure_category"] == "call_cap" and tr["call_cap_hit"] and tr["usage"]["agent_calls"] == 3
