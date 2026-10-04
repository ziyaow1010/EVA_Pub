"""Task-level planners: instruction + side image -> SemanticPlan (object queries with 2D prompts, typed skill calls).

Planners never output metric coordinates; geometry comes from perception.
- RulePlanner        : regex over the instruction (ablation A1, offline tests)
- ClaudeAPIPlanner   : Claude through the Anthropic API
- ClaudeCodePlanner  : Claude through the local Claude Code CLI (no API key needed)
Model-backed planners also implement verify(): a self-check of the segmented targets before acting.
"""
from __future__ import annotations

from typing import Optional, Protocol

from spar.config import PlannerConfig
from spar.planning.claude import ClaudeAPIPlanner, ClaudeCodePlanner, plan_from_json
from spar.planning.rule import RulePlanner
from spar.types import SemanticPlan


class Planner(Protocol):
    agent_id: str
    model: str

    def plan(self, task_id: str, instruction: str, observation, history=None) -> SemanticPlan: ...


def make_planner(cfg: PlannerConfig, client=None) -> Planner:
    """Build the planner selected by `agent.planner.kind`."""
    cfg.validate()
    if cfg.kind == "rule":
        return RulePlanner()
    if cfg.kind == "openai_compat":
        from spar.planning.openai_compat import OpenAICompatPlanner
        return OpenAICompatPlanner(base_url=cfg.base_url, model=cfg.model, coord_space=cfg.coord_space,
                                   max_tokens=cfg.max_tokens, temperature=cfg.temperature, timeout_s=cfg.timeout_s,
                                   api_key_env=cfg.api_key_env, structured_output=cfg.structured_output)
    if cfg.kind == "claude_api":
        return ClaudeAPIPlanner(model=cfg.model, effort=cfg.effort, client=client)
    return ClaudeCodePlanner(cli_path=cfg.cli_path, model=cfg.model, work_dir=cfg.local_work_dir,
                             timeout_s=cfg.timeout_s)


def supports_verify(planner) -> bool:
    return callable(getattr(planner, "verify", None))


__all__ = ["Planner", "make_planner", "supports_verify", "RulePlanner", "ClaudeAPIPlanner", "ClaudeCodePlanner",
           "plan_from_json"]
