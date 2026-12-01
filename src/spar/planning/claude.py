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
    API key. Images are written to files the CLI reads with its Read tool; output is constrained by --json-schema.
    Uses the user's Claude Code account quota."""
    agent_id = "claude_code_cli_agent_v2_clean"  # v1: inherited settings, plugins and session env; effort not pinned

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
        return {k: v for k, v in os.environ.items()
                if not (k.startswith("CLAUDE") or k.startswith("MCP_") or k in ("AI_AGENT", "ANTHROPIC_MODEL"))}

    def _ask(self, system, images_b64, text, schema):
        import os
        import subprocess
        import tempfile
        os.makedirs(self.work_dir, exist_ok=True)
        d = tempfile.mkdtemp(prefix="ask_", dir=self.work_dir)
        paths = []
        for n, b in enumerate(images_b64):
            path = os.path.abspath(os.path.join(d, f"image_{n}.png"))
            with open(path, "wb") as f:
                f.write(base64.standard_b64decode(b))
            paths.append(path)
        prompt = (system + "\n\nRead these images in order with the Read tool, then answer with the structured "
                  "output only.\n" + "\n".join(f"Image {n + 1}: {pth}" for n, pth in enumerate(paths)) +
                  "\n\n" + text)
        cmd = [self.cli, "-p", prompt, "--output-format", "json", "--json-schema", json.dumps(schema),
               "--model", self.model, "--effort", self.effort, "--tools", "Read", "--allowedTools", "Read",
               "--add-dir", os.path.abspath(d)] + self.CLEAN_FLAGS
        t0 = time.monotonic()
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, cwd=os.path.abspath(d),
                                 stdin=subprocess.DEVNULL, env=self.clean_env())
        except subprocess.TimeoutExpired:
            return None, {"agent_calls": 1, "latency_s": time.monotonic() - t0, "error": "cli_timeout"}
        usage = {"agent_calls": 1, "latency_s": time.monotonic() - t0, "backend": "claude_code_cli", "io_dir": d,
                 "effort": self.effort, "cli": os.path.basename(self.cli), "clean_setup": True}
        try:
            res = json.loads(out.stdout)
        except json.JSONDecodeError:
            usage["error"] = f"cli_output_not_json: {out.stdout[:200]} {out.stderr[:200]}"
            return None, usage
        u = res.get("usage", {})
        usage.update({"tokens_in": u.get("input_tokens"), "tokens_out": u.get("output_tokens"),
                      "tokens_cache_read": u.get("cache_read_input_tokens"),
                      "tokens_cache_write": u.get("cache_creation_input_tokens"),
                      # the alias in `model` resolves per account and CLI version: keep what actually answered
                      "served_models": sorted((res.get("modelUsage") or {}).keys()),
                      "cost_usd": res.get("total_cost_usd"), "num_turns": res.get("num_turns")})
        data = res.get("structured_output")
        if data is None:  # fall back to parsing the result text
            try:
                data = json.loads(res.get("result", ""))
            except (json.JSONDecodeError, TypeError):
                usage["error"] = f"no structured output: {str(res.get('result'))[:200]}"
                return None, usage
        return data, usage
