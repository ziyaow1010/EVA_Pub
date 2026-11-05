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


def unwrap_schema_shaped(data, schema: Dict, usage: Dict):
    """A small model often writes a complete answer in the wrong nesting: inside a copy of the schema's shape
    ({"type": "object", "properties": {...}}) or with a misplaced brace that puts every later key inside the first one.
    Lift each missing required key from the first nested object (breadth first) that has it; values that are
    themselves schema descriptors are skipped. (Ported from the coevo Qwen3.5-9B runs, where it was on.)"""
    req = schema.get("required", [])
    if not isinstance(data, dict) or all(k in data for k in req):
        return data
    meta = {"type", "properties", "items", "required", "additionalProperties", "enum", "description"}

    def descriptor(v):
        return isinstance(v, dict) and v.get("type") in ("object", "array", "string", "number") and set(v) <= meta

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


def rescale_coord01(data: Dict) -> bool:
    """A pick-and-place plan whose coordinates (objects' point_px and bbox_px, skill calls' grasp_point_px) are all
    within [0, 1] is answered in fractions of the image: scale them to the 0-1000 grid. Returns whether it did. The
    coevo CaPtain-4B runs in SPAR (11-02) did the same; without it no plan of that model could be used."""
    found = []
    for key, fields in (("objects", ("point_px", "bbox_px")), ("skill_calls", ("grasp_point_px",))):
        for d in data.get(key) or [] if isinstance(data, dict) else []:
            if isinstance(d, dict):
                found += [(d, f) for f in fields if isinstance(d.get(f), list) and d[f]
                          and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in d[f])]
    if not found or not all(0.0 <= v <= 1.0 for d, f in found for v in d[f]):
        return False
    for d, f in found:
        d[f] = [v * 1000.0 for v in d[f]]
    return True


class OpenAICompatPlanner(VLMPlanner):
    agent_id = "openai_compat_planner_v1"

    def __init__(self, base_url: str, model: str, coord_space: str = "pixel", max_tokens: int = 8192,
                 temperature: float = 0.0, timeout_s: float = 600.0, api_key_env: Optional[str] = None,
                 structured_output: bool = True, opener=None, thinking: Optional[bool] = None, json_retry: int = 0,
                 schema_unwrap: bool = False, coord01_rescale: bool = False):
        self.base_url = os.path.expandvars(base_url).rstrip("/")
        self.model = model
        self.coord_space = coord_space
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.api_key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.structured_output = structured_output
        self.thinking, self.json_retry, self.schema_unwrap = thinking, int(json_retry), bool(schema_unwrap)
        self.coord01_rescale = bool(coord01_rescale)
        self._open = opener or urllib.request.urlopen  # injectable for tests

    def _post(self, body: Dict) -> Dict:
        req = urllib.request.Request(self.base_url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})})
        with self._open(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode())

    def _coords(self, data: Dict, usage: Dict) -> Dict:
        if self.coord01_rescale and rescale_coord01(data):
            usage["coord01_rescaled"] = 1
        return data

    def _ask(self, system: str, images_b64: List[str], text: str, schema: Dict) -> Tuple[Optional[Dict], Dict]:
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}} for b in images_b64]
        content.append({"type": "text", "text": text})
        base = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}
        if self.thinking is not None:  # explicit, so the result does not depend on how the server was started
            base["chat_template_kwargs"] = {"enable_thinking": bool(self.thinking)}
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
            if self.schema_unwrap:
                data = unwrap_schema_shaped(data, schema, usage)
            # a truncated reply can still contain a complete nested object: accept only the full top-level answer
            if data is not None and all(k in data for k in schema.get("required", [])):
                return self._coords(data, usage), usage
            last_err = (f"no complete JSON answer (finish_reason={usage['finish_reason']}, {len(text)} chars): "
                        f"{text[:150]!r} ... {text[-150:]!r}")
        # ask again with the requirement restated instead of giving up on the episode (json_retry > 0)
        for _ in range(self.json_retry):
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
            if self.schema_unwrap:
                data = unwrap_schema_shaped(data, schema, usage)
            if data is not None and all(k in data for k in schema.get("required", [])):
                usage["json_retry_ok"] = True
                return self._coords(data, usage), usage
        usage["agent_calls"] = max(usage["agent_calls"], 1)
        usage["error"] = last_err
        return None, usage
