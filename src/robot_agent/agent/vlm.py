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
from typing import Any, Dict, List, Optional, Tuple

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


VERIFY_SCHEMA = {
    "type": "object",
    "properties": {"targets": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "object_id": {"type": "string"},
            "is_correct": {"type": "boolean"},
            "corrected_point_px": {"type": "array", "items": {"type": "number"}},
            "reason": {"type": "string"},
        },
        "required": ["object_id", "is_correct", "corrected_point_px", "reason"],
        "additionalProperties": False}}},
    "required": ["targets"],
    "additionalProperties": False,
}

VERIFY_SYSTEM = (
    "You check the target selection of a robot before it acts. The first image is the full side view with each "
    "selected object's segmentation highlighted in a colour. The following images are zoomed crops, one per "
    "object, in the order listed in the text. For each object decide whether the highlighted region is exactly "
    "the described object: not a neighbouring object, and not two objects merged. If it is wrong, give "
    "corrected_point_px = [u, v] in full-image pixels (width {w}, height {h}) on the correct object; "
    "otherwise give []."
)

_COLOURS = [(255, 60, 60), (60, 160, 255), (60, 220, 60), (240, 200, 0)]


def _overlay_png_b64(rgb: np.ndarray, masks: List[np.ndarray]) -> str:
    img = rgb.astype(np.float32).copy()
    for i, m in enumerate(masks):
        if m is not None:
            img[m] = 0.45 * img[m] + 0.55 * np.array(_COLOURS[i % len(_COLOURS)])
    return encode_png_b64(img.clip(0, 255).astype(np.uint8))


def _crop_png_b64(rgb: np.ndarray, mask: np.ndarray, scale: int = 4, pad: int = 12) -> str:
    from PIL import Image
    vs, us = np.nonzero(mask)
    v0, v1 = max(vs.min() - pad, 0), min(vs.max() + pad, rgb.shape[0] - 1)
    u0, u1 = max(us.min() - pad, 0), min(us.max() + pad, rgb.shape[1] - 1)
    crop = rgb[v0:v1 + 1, u0:u1 + 1].astype(np.float32)
    edge = mask[v0:v1 + 1, u0:u1 + 1] & ~__import__("scipy").ndimage.binary_erosion(mask[v0:v1 + 1, u0:u1 + 1])
    crop[edge] = [255, 255, 0]
    im = Image.fromarray(crop.clip(0, 255).astype(np.uint8))
    im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


class _AskAgent:
    """Shared planning / self-check logic. Subclasses implement _ask(system, images_b64, text, schema)."""
    agent_id = "claude_agent"
    model = DEFAULT_MODEL

    def _ask(self, system: str, images_b64: List[str], text: str, schema: Dict) -> Tuple[Optional[Dict], Dict]:
        raise NotImplementedError

    def plan(self, task_id: str, instruction: str, observation, history=None) -> SemanticPlan:
        cam = observation.cameras["side"]
        h, w = cam.rgb.shape[:2]
        data, usage = self._ask(SYSTEM.format(w=w, h=h, skills=json.dumps(SKILLS_DOC)), [encode_png_b64(cam.rgb)],
                                f"Instruction: {instruction}", PLAN_SCHEMA)
        if data is None:
            return SemanticPlan(task_id, instruction, [], [], status="error", rationale=usage.get("error", ""),
                                agent_id=self.agent_id, model_version=self.model, usage=usage)
        return plan_from_json(task_id, instruction, data, w, h, self.agent_id, self.model, usage)

    def verify(self, observation, objects: List[ObjectQuery], masks: List[np.ndarray],
               scene_objects: Optional[List[ObjectQuery]] = None) -> Dict:
        """Self-check of segmented targets on the full view plus zoomed crops. scene_objects (the full plan,
        distractors included) is given as context so a correction cannot silently swap in a known distractor."""
        cam = observation.cameras["side"]
        h, w = cam.rgb.shape[:2]
        images = [_overlay_png_b64(cam.rgb, masks)]
        lines = []
        for n, (o, m) in enumerate(zip(objects, masks)):
            if m is None or not m.any():
                lines.append(f"{n + 1}. object_id={o.object_id}: '{o.description}' (no segmentation)")
                continue
            images.append(_crop_png_b64(cam.rgb, m))
            lines.append(f"{n + 1}. object_id={o.object_id}: '{o.description}', colour {_COLOURS[n % len(_COLOURS)]}")
        ctx = ""
        if scene_objects:
            ctx = ("\n\nYour earlier reading of the scene (all objects, with their points):\n" + "\n".join(
                f"- {o.object_id} ({o.role}): '{o.description}' at {o.point_hint_px}" for o in scene_objects) +
                "\nOnly mark a target wrong if the highlighted region is clearly not the described object. A "
                "correction must not point at an object you identified above as something else.")
        data, usage = self._ask(VERIFY_SYSTEM.format(w=w, h=h), images,
                                "Selected objects:\n" + "\n".join(lines) + ctx, VERIFY_SCHEMA)
        if data is None:
            return {"targets": [], "usage": usage, "error": usage.get("error", "")}
        for t in data.get("targets", []):
            cp = t.get("corrected_point_px") or []
            t["corrected_point_px"] = cp if len(cp) == 2 and 0 <= cp[0] < w and 0 <= cp[1] < h else []
        data["usage"] = usage
        return data


class ClaudeVLMAgent(_AskAgent):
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


class ClaudeCodeAgent(_AskAgent):
    """Claude through the local Claude Code CLI in headless mode (`claude -p`), for running the agent without an
    API key. Images are written to files the CLI reads with its Read tool; output is constrained by --json-schema.
    Uses the user's Claude Code account quota."""
    agent_id = "claude_code_cli_agent_v1"

    def __init__(self, cli_path: str, model: str = "opus", work_dir: str = "/tmp/claude_cli_agent_io",
                 timeout_s: float = 600):
        # work_dir must be on a local disk: the CLI hangs when its working directory is on the NFS home
        self.cli = cli_path
        self.model = model
        self.work_dir = work_dir
        self.timeout_s = timeout_s
        self._n = 0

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
               "--model", self.model, "--tools", "Read", "--allowedTools", "Read", "--add-dir", os.path.abspath(d)]
        t0 = time.monotonic()
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout_s, cwd=os.path.abspath(d),
                                 stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return None, {"agent_calls": 1, "latency_s": time.monotonic() - t0, "error": "cli_timeout"}
        usage = {"agent_calls": 1, "latency_s": time.monotonic() - t0, "backend": "claude_code_cli", "io_dir": d}
        try:
            res = json.loads(out.stdout)
        except json.JSONDecodeError:
            usage["error"] = f"cli_output_not_json: {out.stdout[:200]} {out.stderr[:200]}"
            return None, usage
        u = res.get("usage", {})
        usage.update({"tokens_in": u.get("input_tokens"), "tokens_out": u.get("output_tokens"),
                      "cost_usd": res.get("total_cost_usd"), "num_turns": res.get("num_turns")})
        data = res.get("structured_output")
        if data is None:  # fall back to parsing the result text
            try:
                data = json.loads(res.get("result", ""))
            except (json.JSONDecodeError, TypeError):
                usage["error"] = f"no structured output: {str(res.get('result'))[:200]}"
                return None, usage
        return data, usage


def verify_targets(agent: _AskAgent, observation, objects: List[ObjectQuery], masks: List[np.ndarray],
                   scene_objects: Optional[List[ObjectQuery]] = None) -> Dict:
    return agent.verify(observation, objects, masks, scene_objects)
