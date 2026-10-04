"""Planner backed by any OpenAI-compatible chat-completions endpoint (e.g. vLLM serving an open VLM).

Uses only the standard library, so it runs inside the LIBERO Python 3.8 environment while the model is served
from a separate process/environment.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

from spar.planning.vlm import VLMPlanner

_THINK = re.compile(r"<think>.*?</think>", re.S)


def extract_json(text: str) -> Optional[Dict]:
    """First JSON object in a model reply (reasoning blocks and code fences removed)."""
    if not text:
        return None
    t = _THINK.sub("", text)
    if "</think>" in t:  # unterminated opening tag: keep what follows the reasoning
        t = t.split("</think>")[-1]
    t = re.sub(r"```(?:json)?", "", t)
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(t[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = t.find("{", start + 1)
    return None


class OpenAICompatPlanner(VLMPlanner):
    agent_id = "openai_compat_planner_v1"

    def __init__(self, base_url: str, model: str, coord_space: str = "pixel", max_tokens: int = 8192,
                 temperature: float = 0.0, timeout_s: float = 600.0, api_key_env: Optional[str] = None,
                 structured_output: bool = True, opener=None):
        self.base_url = os.path.expandvars(base_url).rstrip("/")
        self.model = model
        self.coord_space = coord_space
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.structured_output = structured_output
        self._open = opener or urllib.request.urlopen  # injectable for tests

    def _post(self, body: Dict) -> Dict:
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})})
        with self._open(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode())

    def _ask(self, system: str, images_b64: List[str], text: str, schema: Dict) -> Tuple[Optional[Dict], Dict]:
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}} for b in images_b64]
        content.append({"type": "text", "text": text})
        base = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        usage: Dict = {"agent_calls": 0, "latency_s": 0.0, "tokens_in": 0, "tokens_out": 0, "backend": "openai_compat",
                       "served_model": self.model}
        attempts = []
        if self.structured_output:
            attempts.append(dict(base, response_format={"type": "json_schema", "json_schema": {
                "name": "spar_output", "schema": schema, "strict": True}}))
        # fallback: plain completion with the schema in the prompt
        fb = json.loads(json.dumps(base))
        fb["messages"][0]["content"] = (system + "\n\nAnswer with one JSON object only, matching this JSON schema:\n"
                                        + json.dumps(schema))
        attempts.append(fb)
        last_err = ""
        for body in attempts:
            t0 = time.monotonic()
            try:
                resp = self._post(body)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
                detail = ""
                if isinstance(e, urllib.error.HTTPError):
                    try:
                        detail = e.read().decode()[:300]
                    except Exception:
                        pass
                last_err = f"request_failed: {e!r} {detail}"
                usage["latency_s"] += time.monotonic() - t0
                continue
            usage["agent_calls"] += 1
            usage["latency_s"] += time.monotonic() - t0
            u = resp.get("usage") or {}
            usage["tokens_in"] += u.get("prompt_tokens") or 0
            usage["tokens_out"] += u.get("completion_tokens") or 0
            msg = (resp.get("choices") or [{}])[0].get("message") or {}
            usage["finish_reason"] = (resp.get("choices") or [{}])[0].get("finish_reason")
            text = msg.get("content") or ""
            usage["reasoning_chars"] = len(msg.get("reasoning_content") or msg.get("reasoning") or "")
            data = extract_json(text)
            # a truncated reply can still contain a complete nested object: accept only the full top-level answer
            if data is not None and all(k in data for k in schema.get("required", [])):
                return data, usage
            last_err = (f"no complete JSON answer (finish_reason={usage['finish_reason']}, {len(text)} chars): "
                        f"{text[:150]!r} ... {text[-150:]!r}")
        usage["agent_calls"] = max(usage["agent_calls"], 1)
        usage["error"] = last_err
        return None, usage
