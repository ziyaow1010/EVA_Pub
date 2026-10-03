"""Central VLM agent (Claude) -> SemanticPlan.

The VLM sees the side RGB image + instruction and returns, under a strict JSON schema:
object queries (description, role, optional 2D point hint in pixels) and typed skill calls.
It never returns metric coordinates; plans containing XYZ-like fields are rejected.
"""
from __future__ import annotations

import base64
import io
import json
import time
from typing import Any, Dict, List

import numpy as np

from robot_agent.schemas import ObjectQuery, SemanticPlan, SkillCall

DEFAULT_MODEL = "claude-opus-5"  # pin exact id in configs/models; never a "latest" alias

SKILLS_DOC = {
    "pick_place": {"slots": {"pick": "object to grasp", "place": "container/support to put it in or on"},
                   "use_when": "move one rigid object into/onto a container or support region"},
}

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok", "ambiguous", "unsupported"]},
        "rationale": {"type": "string"},
        "objects": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "object_id": {"type": "string"},
                "description": {"type": "string"},
                "role": {"type": "string", "enum": ["pick_target", "place_target", "reference", "distractor"]},
                "point_px": {"type": "array", "items": {"type": "number"}},
                "bbox_px": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["object_id", "description", "role", "point_px", "bbox_px"],
            "additionalProperties": False}},
        "skill_calls": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "enum": sorted(SKILLS_DOC)},
                "pick": {"type": "string"},
                "place": {"type": "string"},
                "relation_constraints": {"type": "array", "items": {"type": "string"}},
                "termination": {"type": "string"},
            },
            "required": ["skill_name", "pick", "place", "relation_constraints", "termination"],
            "additionalProperties": False}},
    },
    "required": ["status", "rationale", "objects", "skill_calls"],
    "additionalProperties": False,
}

SYSTEM = (
    "You are the task-level planner of a robot manipulation system. You see one image from a fixed side camera "
    "and a task instruction. Identify the objects the task needs and choose skills from the library. "
    "Geometry is measured by a separate 3D module, so give no metric coordinates. For each object give a short "
    "visual description that distinguishes it from other objects in the scene, and point_px = [u, v], the pixel at "
    "the centre of the object's visible surface in this image (image width {w}, height {h}; origin top-left), and "
    "bbox_px = [u0, v0, u1, v1], a tight box around the whole object. Boxes matter most for containers and support "
    "surfaces, whose walls and interior look like separate pieces in depth. "
    "If the instruction is ambiguous given the scene, set status=ambiguous. If no skill in the library can do it, "
    "set status=unsupported. Skill library: {skills}"
)


def encode_png_b64(rgb: np.ndarray) -> str:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


def plan_from_json(task_id: str, instruction: str, data: Dict[str, Any], width: int, height: int,
                   agent_id: str, model: str, usage: Dict[str, Any]) -> SemanticPlan:
    """Validate the VLM JSON and convert it to a SemanticPlan."""
    text = json.dumps(data).lower()
    for banned in ('"xyz"', '"position_m"', '"x_m"', '"z_m"', '"pose"'):
        if banned in text:
            return SemanticPlan(task_id, instruction, [], [], status="error",
                                rationale=f"plan contains metric field {banned}", agent_id=agent_id,
                                model_version=model, usage=usage)
    objs: List[ObjectQuery] = []
    for o in data.get("objects", []):
        pt = o.get("point_px") or None
        if pt is not None and (len(pt) != 2 or not (0 <= pt[0] < width and 0 <= pt[1] < height)):
            pt = None  # out-of-image hints are dropped, not clamped
        q = ObjectQuery(o["object_id"], o["description"], o["role"], pt)
        bb = o.get("bbox_px") or None
        if bb is not None and len(bb) == 4 and 0 <= bb[0] < bb[2] <= width and 0 <= bb[1] < bb[3] <= height:
            q.bbox_hint_px = list(bb)
        objs.append(q)
    ids = {o.object_id for o in objs}
    calls = []
    for c in data.get("skill_calls", []):
        if c["pick"] not in ids or c["place"] not in ids:
            return SemanticPlan(task_id, instruction, objs, [], status="error",
                                rationale="skill call references unknown object_id", agent_id=agent_id,
                                model_version=model, usage=usage)
        calls.append(SkillCall(c["skill_name"], {"pick": c["pick"], "place": c["place"]},
                               list(c.get("relation_constraints", [])), c.get("termination", "")))
    status = data.get("status", "error")
    if status == "ok" and not calls:
        status = "error"
    return SemanticPlan(task_id, instruction, objs, calls, status=status, rationale=data.get("rationale", ""),
                        agent_id=agent_id, model_version=model, usage=usage)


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


class ClaudeVLMAgent:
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

    def plan(self, task_id: str, instruction: str, observation, history=None) -> SemanticPlan:
        cam = observation.cameras["side"]
        h, w = cam.rgb.shape[:2]
        system = SYSTEM.format(w=w, h=h, skills=json.dumps(SKILLS_DOC))
        t0 = time.monotonic()
        resp = self.client.beta.messages.create(**_compat_kwargs(self.client.beta.messages.create, dict(
            model=self.model,
            max_tokens=16000,
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": PLAN_SCHEMA}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": encode_png_b64(cam.rgb)}},
                {"type": "text", "text": f"Instruction: {instruction}"},
            ]}],
        )))
        latency = time.monotonic() - t0
        usage = {"agent_calls": 1, "latency_s": latency, "tokens_in": resp.usage.input_tokens,
                 "tokens_out": resp.usage.output_tokens, "served_model": resp.model,
                 "stop_reason": resp.stop_reason}
        if resp.stop_reason != "end_turn":
            return SemanticPlan(task_id, instruction, [], [], status="error",
                                rationale=f"stop_reason={resp.stop_reason}", agent_id=self.agent_id,
                                model_version=self.model, usage=usage)
        text = next(b.text for b in resp.content if b.type == "text")
        return plan_from_json(task_id, instruction, json.loads(text), w, h, self.agent_id, self.model, usage)
