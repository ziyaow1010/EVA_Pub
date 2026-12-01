"""The Claude Code CLI planner runs in a pinned, clean setup (no model calls: subprocess is faked)."""
import json
import subprocess

from spar.planning.claude import ClaudeCodePlanner


def test_cli_call_pins_effort_ignores_local_config_and_drops_session_env(monkeypatch, tmp_path):
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]
        out = {"structured_output": {"ok": True}, "usage": {}, "modelUsage": {"claude-opus-5-5": {}}}
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out), stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_EFFORT", "high")
    monkeypatch.setenv("MCP_CONNECTION_NONBLOCKING", "true")
    p = ClaudeCodePlanner("/bin/claude", model="opus", work_dir=str(tmp_path), effort="medium")
    data, usage = p._ask("system", [], "text", {"type": "object"})
    cmd = seen["cmd"]
    assert data == {"ok": True} and usage["effort"] == "medium" and usage["clean_setup"]
    assert cmd[cmd.index("--effort") + 1] == "medium" and cmd[cmd.index("--model") + 1] == "opus"
    assert cmd[cmd.index("--setting-sources") + 1] == "" and "--strict-mcp-config" in cmd
    assert "--disable-slash-commands" in cmd
    assert not any(k.startswith("CLAUDE") or k.startswith("MCP_") for k in seen["env"])
    assert "PATH" in seen["env"]
