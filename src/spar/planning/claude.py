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

from spar.types import ObjectQuery, SemanticPlan, SkillCall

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
            "chosen_object_id": {"type": "string"},
            "mask_ok": {"type": "boolean"},
            "reason": {"type": "string"},
        },
        "required": ["object_id", "chosen_object_id", "mask_ok", "reason"],
        "additionalProperties": False}}},
    "required": ["targets"],
    "additionalProperties": False,
}

VERIFY_SYSTEM = (
    "You double-check which object a robot is about to manipulate. Image 1 is the full side view with the "
    "currently selected target(s) highlighted in colour. The remaining images are zoomed crops of every object "
    "you listed when planning, labelled in the text by object_id. For each target, look at all the crops side by "
    "side and choose the object_id that best matches the target's role in the instruction (it may be a different "
    "object than the one currently selected). Also say whether the highlighted region in image 1 covers exactly "
    "that one object (mask_ok=false if it is a different object or two objects merged)."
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


class _AskPlanner:
    """Shared planning / self-check logic. Subclasses implement _ask(system, images_b64, text, schema)."""
    agent_id = "claude_agent"
    model = DEFAULT_MODEL

    def _ask(self, system: str, images_b64: List[str], text: str, schema: Dict) -> Tuple[Optional[Dict], Dict]:
        raise NotImplementedError

    view_upscale: int = 3  # LIBERO images are 256 px; labels are a few pixels wide without upscaling

    def plan(self, task_id: str, instruction: str, observation, history=None) -> SemanticPlan:
        cam = observation.cameras["side"]
        h, w = cam.rgb.shape[:2]
        k = max(int(self.view_upscale), 1)
        img = _upscale(cam.rgb, k)
        data, usage = self._ask(SYSTEM.format(w=w * k, h=h * k, skills=json.dumps(SKILLS_DOC)), [encode_png_b64(img)],
                                f"Instruction: {instruction}", PLAN_SCHEMA)
        if data is None:
            return SemanticPlan(task_id, instruction, [], [], status="error", rationale=usage.get("error", ""),
                                agent_id=self.agent_id, model_version=self.model, usage=usage)
        usage["view_upscale"] = k
        plan = plan_from_json(task_id, instruction, data, w * k, h * k, self.agent_id, self.model, usage)
        for o in plan.object_queries:  # back to camera pixels
            if o.point_hint_px:
                o.point_hint_px = [o.point_hint_px[0] / k, o.point_hint_px[1] / k]
            if o.bbox_hint_px:
                o.bbox_hint_px = [v / k for v in o.bbox_hint_px]
        return plan

    def verify(self, observation, objects: List[ObjectQuery], masks: List[np.ndarray],
               scene_objects: Optional[List[ObjectQuery]] = None) -> Dict:
        """Discriminative self-check: the model re-chooses each target among crops of all plan objects (less
        prone to confirming its first answer than a yes/no check) and checks the target masks."""
        cam = observation.cameras["side"]
        scene = list(scene_objects or objects)
        images = [encode_png_b64(_upscale(_decode_overlay(cam.rgb, masks), self.view_upscale))]
        listing = []
        for o in scene:
            crop = _object_crop(cam.rgb, o)
            if crop is None:
                continue
            images.append(crop)
            listing.append(f"image {len(images)}: object_id={o.object_id} ({o.role}) '{o.description}'")
        targets = "\n".join(f"- target object_id={o.object_id} role={o.role} '{o.description}' (highlighted "
                            f"colour {_COLOURS[n % len(_COLOURS)]})" for n, o in enumerate(objects))
        data, usage = self._ask(VERIFY_SYSTEM, images, "Crops:\n" + "\n".join(listing) + "\n\nTargets:\n" + targets,
                                VERIFY_SCHEMA)
        if data is None:
            return {"targets": [], "usage": usage, "error": usage.get("error", "")}
        ids = {o.object_id for o in scene}
        for t in data.get("targets", []):
            if t.get("chosen_object_id") not in ids:
                t["chosen_object_id"] = t.get("object_id")
            t["is_correct"] = t["chosen_object_id"] == t.get("object_id") and bool(t.get("mask_ok", True))
        data["usage"] = usage
        return data


def _upscale(rgb: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return rgb
    from PIL import Image
    return np.asarray(Image.fromarray(rgb).resize((rgb.shape[1] * k, rgb.shape[0] * k), Image.BICUBIC))


def _decode_overlay(rgb: np.ndarray, masks: List[np.ndarray]) -> np.ndarray:
    img = rgb.astype(np.float32).copy()
    for i, m in enumerate(masks):
        if m is not None:
            img[m] = 0.45 * img[m] + 0.55 * np.array(_COLOURS[i % len(_COLOURS)])
    return img.clip(0, 255).astype(np.uint8)


def _object_crop(rgb: np.ndarray, o: ObjectQuery, scale: int = 5, pad: int = 6, half: int = 24) -> Optional[str]:
    """Zoomed crop around a plan object (its box if given, else a window around its point)."""
    from PIL import Image
    h, w = rgb.shape[:2]
    if o.bbox_hint_px:
        u0, v0, u1, v1 = o.bbox_hint_px
    elif o.point_hint_px:
        u, v = o.point_hint_px
        u0, v0, u1, v1 = u - half, v - half, u + half, v + half
    else:
        return None
    u0, v0 = int(max(u0 - pad, 0)), int(max(v0 - pad, 0))
    u1, v1 = int(min(u1 + pad, w - 1)), int(min(v1 + pad, h - 1))
    if u1 <= u0 or v1 <= v0:
        return None
    im = Image.fromarray(rgb[v0:v1 + 1, u0:u1 + 1]).resize(((u1 - u0 + 1) * scale, (v1 - v0 + 1) * scale), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode("utf-8")


class ClaudeAPIPlanner(_AskPlanner):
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


class ClaudeCodePlanner(_AskPlanner):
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


def verify_targets(agent: "_AskPlanner", observation, objects: List[ObjectQuery], masks: List[np.ndarray],
                   scene_objects: Optional[List[ObjectQuery]] = None) -> Dict:
    return agent.verify(observation, objects, masks, scene_objects)
