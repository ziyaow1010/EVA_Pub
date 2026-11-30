"""The Claude Code CLI planner: one CLI turn per call in a pinned, clean setup (no model calls: the CLI is faked)."""
import io
import json
import subprocess

from spar.planning.claude import ClaudeCodePlanner


class _FakeCLI:
    """Stand-in for the CLI process: records the command, environment and user messages; answers from `replies`."""

    def __init__(self, cmd, replies, seen, **kw):
        seen.update(cmd=cmd, env=kw["env"], msgs=[])
        self._replies, self._seen = list(replies), seen
        self.stdin = self
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()

    def write(self, line):
        self._seen["msgs"].append(json.loads(line))
        text = self._replies.pop(0)
        ev = {"type": "result", "subtype": "success", "is_error": False, "result": text, "num_turns": 1,
              "usage": {"input_tokens": 3, "output_tokens": 50, "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 7000},
              "total_cost_usd": 0.05, "modelUsage": {"claude-opus-5-5": {}}}
        pos = self.stdout.tell()
        self.stdout.seek(0, 2)
        self.stdout.write(json.dumps(ev) + "\n")
        self.stdout.seek(pos)

    def flush(self):
        pass

    def close(self):
        pass

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


def _planner(monkeypatch, tmp_path, replies, seen):
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: _FakeCLI(cmd, replies, seen, **kw))
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("CLAUDE_EFFORT", "high")
    monkeypatch.setenv("MCP_CONNECTION_NONBLOCKING", "true")
    return ClaudeCodePlanner("/bin/claude", model="opus", work_dir=str(tmp_path), effort="medium")


SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}


def test_one_turn_inline_images_own_system_prompt_pinned_and_clean(monkeypatch, tmp_path):
    seen = {}
    p = _planner(monkeypatch, tmp_path, ['{"a": 1}'], seen)
    data, usage = p._ask("SYSTEM TEXT", ["AAAA", "BBBB"], "the question", SCHEMA)
    cmd = seen["cmd"]
    assert data == {"a": 1} and usage["num_turns"] == 1 and usage["json_repairs"] == 0
    assert usage["effort"] == "medium" and usage["clean_setup"] and p.agent_id == "claude_code_cli_agent_v3_inline"
    assert cmd[cmd.index("--effort") + 1] == "medium" and cmd[cmd.index("--model") + 1] == "opus"
    assert cmd[cmd.index("--system-prompt") + 1] == "SYSTEM TEXT" and cmd[cmd.index("--tools") + 1] == ""
    assert "--json-schema" not in cmd and cmd[cmd.index("--setting-sources") + 1] == ""
    assert "--strict-mcp-config" in cmd and "--disable-slash-commands" in cmd
    assert not any(k.startswith("CLAUDE") or k.startswith("MCP_") for k in seen["env"]) and "PATH" in seen["env"]
    assert seen["env"]["DISABLE_PROMPT_CACHING"] == "1"
    blocks = seen["msgs"][0]["message"]["content"]
    assert [b["type"] for b in blocks] == ["image", "image", "text"]  # images inline, in order, before the text
    assert blocks[0]["source"]["data"] == "AAAA" and "JSON schema" in blocks[2]["text"]


def test_an_answer_that_is_not_valid_json_gets_one_correction(monkeypatch, tmp_path):
    seen = {}
    p = _planner(monkeypatch, tmp_path, ["I think the answer is one", '{"a": 1}'], seen)
    data, usage = p._ask("S", [], "q", SCHEMA)
    assert data == {"a": 1} and usage["json_repairs"] == 1 and len(seen["msgs"]) == 2


def test_two_invalid_answers_return_no_answer(monkeypatch, tmp_path):
    seen = {}
    p = _planner(monkeypatch, tmp_path, ["nope", "still nope"], seen)
    data, usage = p._ask("S", [], "q", SCHEMA)
    assert data is None and "no valid JSON" in usage["error"]
