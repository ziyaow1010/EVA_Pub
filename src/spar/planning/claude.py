"""Claude backends for the VLM planner: the Anthropic API and the local Claude Code CLI."""
from __future__ import annotations

import base64
import json
import time
from typing import Any, Dict

from spar.planning.vlm import VLMPlanner

DEFAULT_MODEL = "claude-opus-5"  # pin an exact id in the experiment config; never a "latest" alias


def _compat_kwargs(create_fn, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Older SDKs (the newest that supports Python 3.8 is 0.72) lack some request fields; pass those through the
    SDK's own extra_body / extra_headers so the wire request is identical on old and new SDKs."""
    import inspect
    try:
        params = inspect.signature(create_fn).parameters
    except (TypeError, ValueError):
        return kwargs
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kwargs
    out, extra_body, extra_headers = {}, {}, {}
    for k, v in kwargs.items():
        if k in params:
            out[k] = v
        elif k == "betas":
            extra_headers["anthropic-beta"] = ",".join(v)
        else:
            extra_body[k] = v
    if extra_body:
        out["extra_body"] = extra_body
    if extra_headers:
        out["extra_headers"] = extra_headers
    return out


class ClaudeAPIPlanner(VLMPlanner):
    """Claude through the Anthropic API (credentials from the environment)."""
    agent_id = "claude_vlm_planner_v1"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str = "medium", client=None):
        self.model = model
        self.effort = effort
        self._client = client  # injectable for tests

    @property
    def client(self):
        if self._client is None:
            import anthropic  # resolves credentials from env / `ant auth login` profile
            self._client = anthropic.Anthropic()
        return self._client

    def _ask(self, system, images_b64, text, schema):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b}}
                   for b in images_b64] + [{"type": "text", "text": text}]
        t0 = time.monotonic()
        resp = self.client.beta.messages.create(**_compat_kwargs(self.client.beta.messages.create, dict(
            model=self.model,
            max_tokens=16000,
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": content}],
        )))
        usage = {"agent_calls": 1, "latency_s": time.monotonic() - t0, "tokens_in": resp.usage.input_tokens,
                 "tokens_out": resp.usage.output_tokens, "served_model": resp.model, "stop_reason": resp.stop_reason}
        if resp.stop_reason != "end_turn":
            usage["error"] = f"stop_reason={resp.stop_reason}"
            return None, usage
        return json.loads(next(b.text for b in resp.content if b.type == "text")), usage


class ClaudeCodePlanner(VLMPlanner):
    """Claude through the local Claude Code CLI in headless mode (`claude -p`), for running the agent without an
    API key (uses the user's Claude Code account quota). One CLI turn per call: the images are sent inline
    (stream-json input), the system prompt is the agent's own (it replaces the CLI's), no tool is available, and the
    answer is a JSON object in the text, checked against the schema; an answer that is not valid JSON gets one
    correction request in the same session.

    Earlier versions (agent_id v1/v2) wrote the images to files for the CLI's Read tool and constrained the answer with
    --json-schema: 3 CLI turns per call, each resending the whole context (the CLI's own system prompt and tool
    definitions included), so a call's input was 3-4x its content. v1 also inherited the launching session's settings,
    plugins and environment, with effort not pinned."""
    agent_id = "claude_code_cli_agent_v3_inline"

    # The CLI is run in a clean, pinned setup so that the planner's context does not depend on the machine's Claude
    # Code configuration: effort given explicitly, no user/project settings (hooks, plugins, model overrides), no MCP
    # servers, no skills, and none of the CLAUDE* environment variables of whatever session launched the job.
    CLEAN_FLAGS = ["--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--no-session-persistence"]

    def __init__(self, cli_path: str, model: str = "opus", work_dir: str = "/tmp/claude_cli_agent_io",
                 timeout_s: float = 600, effort: str = "medium"):
        # work_dir must be on a local disk: the CLI hangs when its working directory is on the NFS home
        self.cli = cli_path
        self.model = model
        self.work_dir = work_dir
        self.timeout_s = timeout_s
        self.effort = effort
        self._n = 0

    @staticmethod
    def clean_env():
        import os
        env = {k: v for k, v in os.environ.items()
               if not (k.startswith("CLAUDE") or k.startswith("MCP_") or k in ("AI_AGENT", "ANTHROPIC_MODEL"))}
        # Every call is a fresh context (new images, object table and log; the system prompt carries the steps left), so
        # almost no prefix is ever re-read from the cache, and writing it costs 1.25x the input price: caching off.
        env["DISABLE_PROMPT_CACHING"] = "1"
        return env

    def _ask(self, system, images_b64, text, schema):
        import os
        import subprocess
        from spar.planning.openai_compat import extract_json
        os.makedirs(self.work_dir, exist_ok=True)
        prompt = (text + "\n\nAnswer with one JSON object only (no other text), matching this JSON schema:\n"
                  + json.dumps(schema))
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b}}
                   for b in images_b64] + [{"type": "text", "text": prompt}]
        cmd = [self.cli, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--model", self.model, "--effort", self.effort, "--tools", "", "--system-prompt", system] + self.CLEAN_FLAGS
        usage = {"agent_calls": 1, "latency_s": 0.0, "backend": "claude_code_cli_inline", "effort": self.effort,
                 "cli": os.path.basename(self.cli), "clean_setup": True, "tokens_in": 0, "tokens_out": 0,
                 "tokens_cache_read": 0, "tokens_cache_write": 0, "num_turns": 0, "json_repairs": 0}
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                cwd=self.work_dir, env=self.clean_env(), bufsize=1)

        def turn(blocks):
            proc.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": blocks}}) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    return None
                ev = json.loads(line)
                if ev.get("type") == "result":
                    return ev
                if time.monotonic() - t0 > self.timeout_s:
                    return None

        data, served = None, set()
        try:
            for attempt in range(2):
                ev = turn(content if attempt == 0 else [{"type": "text", "text":
                          "That was not one valid JSON object with all required fields. Answer again with the JSON "
                          "object only."}])
                if ev is None:
                    usage["error"] = "cli_session_ended_or_timeout"
                    break
                u = ev.get("usage") or {}
                usage["tokens_in"] += u.get("input_tokens") or 0
                usage["tokens_out"] += u.get("output_tokens") or 0
                usage["tokens_cache_read"] += u.get("cache_read_input_tokens") or 0
                usage["tokens_cache_write"] += u.get("cache_creation_input_tokens") or 0
                usage["num_turns"] += ev.get("num_turns") or 0
                usage["cost_usd"] = ev.get("total_cost_usd")  # cumulative for the session
                served |= set((ev.get("modelUsage") or {}).keys())
                if ev.get("is_error"):
                    usage["error"] = f"cli_error: {str(ev.get('result'))[:200]}"
                    break
                cand = extract_json(ev.get("result") or "")
                if cand is not None and all(k in cand for k in schema.get("required", [])):
                    data = cand
                    break
                usage["json_repairs"] += 1
            else:
                usage["error"] = "no valid JSON answer after one correction"
        finally:
            try:
                proc.stdin.close()
                proc.wait(timeout=30)
            except Exception:
                proc.kill()
        usage["latency_s"] = time.monotonic() - t0
        usage["served_models"] = sorted(served)
        return data, usage
