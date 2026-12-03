"""A faster way to ask the planner through the local Claude Code CLI (same account, same prompt, same schema).

`spar.planning.claude.ClaudeCodePlanner` writes the image to a file and lets the model open it with the Read tool,
under Claude Code's full default system prompt and settings: a CLI start-up with every user setting and MCP
server, a tool turn to read the image, and a long system prompt on every request. Here the image travels in the
message itself (`--input-format stream-json`), the planner's prompt is the system prompt, and no tools, MCP
servers, slash commands or session files are loaded (the pinned clean setup of `ClaudeCodePlanner`: no user settings,
no CLAUDE* variables of the session that launched the run, e.g. a voice demo's). `effort` (agent.planner.effort) is passed to the CLI.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time

from spar.planning.claude import ClaudeCodePlanner


class FastClaudeCodePlanner(ClaudeCodePlanner):
    agent_id = "claude_code_cli_agent_v1_fast"

    def __init__(self, cli_path: str, model: str = "opus", work_dir: str = "/tmp/claude_cli_agent_io",
                 timeout_s: float = 600, effort: str = "medium"):
        super().__init__(cli_path, model, work_dir, timeout_s)
        self.effort = effort

    def command(self, system: str, schema) -> list:
        return [self.cli, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                "--json-schema", json.dumps(schema), "--model", self.model, "--effort", self.effort,
                "--system-prompt", system, "--tools", ""] + self.CLEAN_FLAGS

    def _ask(self, system, images_b64, text, schema):
        os.makedirs(self.work_dir, exist_ok=True)
        d = tempfile.mkdtemp(prefix="ask_", dir=self.work_dir)  # empty cwd: nothing for the CLI to pick up
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b}}
                   for b in images_b64] + [{"type": "text", "text": text}]
        message = json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n"
        t0 = time.monotonic()
        try:
            out = subprocess.run(self.command(system, schema), input=message, capture_output=True, text=True,
                                 timeout=self.timeout_s, cwd=d, env=self.clean_env())
        except subprocess.TimeoutExpired:
            return None, {"agent_calls": 1, "latency_s": time.monotonic() - t0, "error": "cli_timeout"}
        usage = {"agent_calls": 1, "latency_s": time.monotonic() - t0, "backend": "claude_code_cli_fast",
                 "effort": self.effort, "io_dir": d}
        res = None
        for line in out.stdout.splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "result":
                res = ev
        if res is None:
            usage["error"] = f"no result from the cli: {out.stdout[-200:]} {out.stderr[-200:]}"
            return None, usage
        u = res.get("usage", {})
        usage.update({"tokens_in": u.get("input_tokens"), "tokens_out": u.get("output_tokens"),
                      "tokens_cache_read": u.get("cache_read_input_tokens"),
                      "tokens_cache_write": u.get("cache_creation_input_tokens"),
                      "served_models": sorted((res.get("modelUsage") or {}).keys()),
                      "cost_usd": res.get("total_cost_usd"), "num_turns": res.get("num_turns"),
                      "cli_duration_api_s": (res.get("duration_api_ms") or 0) / 1000})
        data = res.get("structured_output")
        if data is None:
            usage["error"] = f"no structured output: {str(res.get('result'))[:200]}"
        return data, usage
