"""Rule-based planner (ablation A1 / offline smoke tests). Produces a SemanticPlan (object queries + typed skill calls), never absolute XYZ.

- RuleBasedAgent : ablation A1 / offline smoke tests (regex over the instruction).
- VLM agents      : see spar.planning.claude (requires a provider API key).
"""
from __future__ import annotations

import re
import time

from spar.types import ObjectQuery, SemanticPlan, SkillCall

_PICK_PLACE = [
    re.compile(r"pick (?:up )?the (?P<obj>.+?) and (?:place|put) it (?:in|into|on|onto) the (?P<dst>.+?)\.?$", re.I),
    re.compile(r"(?:put|place|move) the (?P<obj>.+?) (?:in|into|on|onto|inside) the (?P<dst>.+?)\.?$", re.I),
]


class RulePlanner:
    agent_id = "rule_based_parser_v1"
    model_version = "n/a"

    def plan(self, task_id: str, instruction: str, observation=None, history=None) -> SemanticPlan:
        t0 = time.monotonic()
        text = instruction.strip()
        for pat in _PICK_PLACE:
            m = pat.search(text)
            if m:
                obj, dst = m.group("obj").strip(), m.group("dst").strip()
                return SemanticPlan(
                    task_id=task_id, instruction=instruction,
                    object_queries=[ObjectQuery("obj1", obj, "pick_target"),
                                    ObjectQuery("obj2", dst, "place_target")],
                    ordered_skill_calls=[SkillCall("pick_place", {"pick": "obj1", "place": "obj2"},
                                                   ["obj1 inside obj2"], "obj1 resting in obj2")],
                    agent_id=self.agent_id, model_version=self.model_version,
                    usage={"agent_calls": 1, "latency_s": time.monotonic() - t0, "tokens_in": 0, "tokens_out": 0})
        return SemanticPlan(task_id=task_id, instruction=instruction, object_queries=[], ordered_skill_calls=[],
                            status="unsupported", rationale="instruction does not match pick-and-place patterns",
                            agent_id=self.agent_id, usage={"agent_calls": 1, "latency_s": time.monotonic() - t0})
