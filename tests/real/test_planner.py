"""The fast Claude Code CLI planner: one message with the image inline, no tools, the planner's own system prompt."""
import json
import subprocess

from spar.config import PlannerConfig
from spar.planning.claude import ClaudeCodePlanner
from spar_real.planner import FastClaudeCodePlanner
from spar_real.runner import real_planner


def test_image_goes_in_the_message_and_structured_output_is_read(monkeypatch, tmp_path):
    seen = {}

    def run(cmd, input, **kw):
        seen["cmd"], seen["msg"] = cmd, json.loads(input)
        out = [{"type": "system", "subtype": "init"},
               {"type": "result", "num_turns": 2, "structured_output": {"ok": 1}, "usage": {"output_tokens": 5}}]
        return subprocess.CompletedProcess(cmd, 0, "\n".join(map(json.dumps, out)), "")

    monkeypatch.setattr(subprocess, "run", run)
    p = FastClaudeCodePlanner("claude", "opus", str(tmp_path), effort="low")
    data, usage = p._ask("SYSTEM", ["aW1n"], "Instruction: x", {"type": "object"})
    assert data == {"ok": 1} and usage["tokens_out"] == 5 and "error" not in usage
    cmd = seen["cmd"]
    assert cmd[cmd.index("--system-prompt") + 1] == "SYSTEM" and cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--effort") + 1] == "low" and "--strict-mcp-config" in cmd
    content = seen["msg"]["message"]["content"]
    assert content[0]["type"] == "image" and content[0]["source"]["data"] == "aW1n" and content[1]["text"] == "Instruction: x"


def test_missing_result_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(subprocess, "run", lambda cmd, input, **kw: subprocess.CompletedProcess(cmd, 1, "", "boom"))
    data, usage = FastClaudeCodePlanner("claude", work_dir=str(tmp_path))._ask("s", [], "t", {})
    assert data is None and "no result" in usage["error"]


def test_runner_uses_the_fast_planner_for_the_cli_unless_asked_not_to():
    pc = PlannerConfig(kind="claude_code", model="opus", cli_path="claude", effort="low")
    assert type(real_planner(pc)) is FastClaudeCodePlanner and real_planner(pc).effort == "low"
    assert type(real_planner(pc, fast=False)) is ClaudeCodePlanner
