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


_SCHEMA_KEYS = {"type", "properties", "items", "required", "additionalProperties", "enum", "description"}


def unwrap_schema_shaped(data: Optional[Dict], schema: Dict, usage: Dict) -> Optional[Dict]:
    """Recover a complete answer that a small model wrote in the wrong nesting.

    Small open models (e.g. Qwen3.5-9B) sometimes write every required field but inside a copy of the schema's own
    shape ({"type": "object", "properties": {...}}), or with a misplaced brace that puts every later key inside the
    first object (e.g. "task_understanding"). Each missing required key is lifted from the first nested object
    (breadth first) that has it; values that are themselves schema descriptors are skipped. Returns the answer
    unchanged when it is already complete or when some required key cannot be found.
    """
    req = schema.get("required", [])
    if not isinstance(data, dict) or all(k in data for k in req):
        return data

    def descriptor(v):
        return isinstance(v, dict) and v.get("type") in ("object", "array", "string", "number") and set(v) <= _SCHEMA_KEYS

    found, queue = {k: data[k] for k in req if k in data and not descriptor(data[k])}, [data]
    while queue and len(found) < len(req):
        d = queue.pop(0)
        for k, v in d.items():
            if k in req and k not in found and not descriptor(v):
                found[k] = v
            if isinstance(v, dict):
                queue.append(v)
    if len(found) < len(req):
        return data
    usage["schema_unwrapped"] = usage.get("schema_unwrapped", 0) + 1
    return {k: found[k] for k in req}


class OpenAICompatPlanner(VLMPlanner):
    agent_id = "openai_compat_planner_v1"
    # Opt-in robustness for small models, both off by default (switched on by the json_repair / json_retry add-ons,
    # spar.addons): repair a complete answer written in the wrong nesting, and ask again this many times when no
    # complete JSON answer came back.
    json_repair: bool = False
    json_retries: int = 0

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
            if self.json_repair:
                data = unwrap_schema_shaped(data, schema, usage)
            # a truncated reply can still contain a complete nested object: accept only the full top-level answer
            if data is not None and all(k in data for k in schema.get("required", [])):
                return data, usage
            last_err = (f"no complete JSON answer (finish_reason={usage['finish_reason']}, {len(text)} chars): "
                        f"{text[:150]!r} ... {text[-150:]!r}")
        # Opt-in (json_retries > 0): a small model sometimes stops mid-JSON or returns a malformed object; ask the
        # plain request again with the requirement restated instead of giving up on the episode. Not after a
        # transport failure.
        for _ in range(int(self.json_retries)):
            if last_err.startswith("request_failed"):
                break
            rb = json.loads(json.dumps(fb))
            rb["messages"][1]["content"][-1]["text"] += (
                "\n\nIMPORTANT: your previous reply was not one complete JSON object with all required keys ("
                + ", ".join(schema.get("required", [])) + "). Reply again with exactly one JSON object and nothing "
                "else. Keep every string field short (one or two sentences).")
            t0 = time.monotonic()
            try:
                resp = self._post(rb)
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as e:
                last_err = f"request_failed: {e!r}"
                usage["latency_s"] += time.monotonic() - t0
                break
            usage["agent_calls"] += 1
            usage["latency_s"] += time.monotonic() - t0
            usage["json_retries"] = usage.get("json_retries", 0) + 1
            u = resp.get("usage") or {}
            usage["tokens_in"] += u.get("prompt_tokens") or 0
            usage["tokens_out"] += u.get("completion_tokens") or 0
            text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            data = extract_json(text)
            if self.json_repair:
                data = unwrap_schema_shaped(data, schema, usage)
            if data is not None and all(k in data for k in schema.get("required", [])):
                usage["json_retry_ok"] = True
                return data, usage
        usage["agent_calls"] = max(usage["agent_calls"], 1)
        usage["error"] = last_err
        return None, usage
