"""Task-level planners: instruction + side image -> SemanticPlan (object queries with 2D prompts, typed skill calls).

Planners never output metric coordinates; geometry comes from perception.
- RulePlanner          : regex over the instruction (ablations, offline tests)
- ClaudeAPIPlanner     : Claude through the Anthropic API
- ClaudeCodePlanner    : Claude through the local Claude Code CLI (no API key needed)
- OpenAICompatPlanner  : any OpenAI-compatible endpoint (e.g. an open VLM served by vLLM)
The three model-backed planners share prompt, schema and validation (`VLMPlanner`) and differ only in transport.
"""
from __future__ import annotations

from typing import Protocol

from spar.config import PlannerConfig
from spar.planning.claude import ClaudeAPIPlanner, ClaudeCodePlanner
from spar.planning.openai_compat import OpenAICompatPlanner
from spar.planning.rule import RulePlanner
from spar.planning.vlm import VLMPlanner, plan_from_json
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
        return OpenAICompatPlanner(base_url=cfg.base_url, model=cfg.model, coord_space=cfg.coord_space,
                                   max_tokens=cfg.max_tokens, temperature=cfg.temperature, timeout_s=cfg.timeout_s,
                                   api_key_env=cfg.api_key_env, structured_output=cfg.structured_output,
                                   thinking=cfg.thinking, json_retry=cfg.json_retry, schema_unwrap=cfg.schema_unwrap,
                                   coord01_rescale=cfg.coord01_rescale)
    if cfg.kind == "claude_api":
        return ClaudeAPIPlanner(model=cfg.model, effort=cfg.effort, client=client)
    return ClaudeCodePlanner(cli_path=cfg.cli_path, model=cfg.model, work_dir=cfg.local_work_dir,
                             timeout_s=cfg.timeout_s, effort=cfg.effort)


__all__ = ["Planner", "make_planner", "plan_from_json", "RulePlanner", "VLMPlanner", "ClaudeAPIPlanner",
           "ClaudeCodePlanner", "OpenAICompatPlanner"]
