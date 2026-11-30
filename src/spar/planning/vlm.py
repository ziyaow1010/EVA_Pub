"""Model-backed planning shared by every VLM backend: prompt, output schema, validation -> SemanticPlan.

The VLM sees the side RGB image + instruction and returns, under a strict JSON schema:
object queries (description, role, optional 2D point hint in pixels) and typed skill calls.
It never returns metric coordinates; plans containing XYZ-like fields are rejected.
"""
from __future__ import annotations

import base64
import io
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from spar.types import ObjectQuery, SemanticPlan, SkillCall

SKILLS_DOC = {
    "pick_place": {"slots": {"pick": "object to grasp", "place": "container/support to put it in or on"},
                   "use_when": "move one rigid object into/onto a container or support region"},
}

# How the gripper can take hold of the object. The planner chooses; geometry is measured from depth.
GRASP_STRATEGIES = {
    "top_down_center": "close the fingers across the object's narrow width at its centre, from above "
                       "(boxes, cans, bottles, cartons: anything narrower than the gripper opening)",
    "top_down_rim": "pinch the wall at the rim of an open container from above, one finger inside and one "
                    "outside (bowls, cups, pots, plates with a lip: objects wider than the gripper opening)",
}
# From which direction the gripper comes in. The planner proposes; geometry verifies reach and collisions.
APPROACHES = {
    "top_down": "the gripper comes straight down; the default for objects within comfortable reach",
    "angled_toward_robot": "the gripper is tilted so that the wrist leans back toward the robot base while the "
                           "fingers still point down and forward; use it when the target stands far from the "
                           "robot base (near the limit of its reach), especially if it is tall",
}
DEFAULT_GRIPPER = ("a parallel-jaw gripper that approaches from above; maximum opening 8 cm; the fingers reach "
                   "about 2 cm below the grasp point")

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "task_understanding": {
            "type": "object",
            "properties": {
                "goal_state": {"type": "string"},
                "constraints": {"type": "array", "items": {"type": "string"}},
                "target_object_analysis": {"type": "string"},
                "steps": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["goal_state", "constraints", "target_object_analysis", "steps"],
            "additionalProperties": False},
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
                "grasp_strategy": {"type": "string", "enum": sorted(GRASP_STRATEGIES)},
                "grasp_point_px": {"type": "array", "items": {"type": "number"}},
                "grasp_reason": {"type": "string"},
                "approach": {"type": "string", "enum": sorted(APPROACHES)},
                "approach_reason": {"type": "string"},
                "placement": {"type": "string", "enum": ["inside", "on_top"]},
                "relation_constraints": {"type": "array", "items": {"type": "string"}},
                "termination": {"type": "string"},
            },
            "required": ["skill_name", "pick", "place", "grasp_strategy", "grasp_point_px", "grasp_reason",
                         "approach", "approach_reason", "placement", "relation_constraints", "termination"],
            "additionalProperties": False}},
        "status": {"type": "string", "enum": ["ok", "ambiguous", "unsupported"]},
        "rationale": {"type": "string"},
    },
    "required": ["task_understanding", "objects", "skill_calls", "status", "rationale"],
    "additionalProperties": False,
}

SYSTEM = (
    "You are the task-level planner of a robot manipulation system. You see one image from a fixed side camera "
    "and a task instruction. The robot has {gripper}. A separate 3D module measures geometry from depth, so give "
    "no metric coordinates; you give image coordinates [u, v] with u to the right and v downward from the "
    "top-left corner, on a grid {w} wide and {h} high that spans the whole image.\n\n"
    "Work through the task before choosing actions, and record it in task_understanding:\n"
    "- goal_state: what the scene must look like when the task is done.\n"
    "- constraints: what must hold while doing it (which object, relations in the instruction such as "
    "'next to' or 'between', keep upright, inside versus on top).\n"
    "- target_object_analysis: the pick target's shape and rough size compared with the gripper opening, which "
    "parts the gripper could hold from above, and which part is the best one to hold and why.\n"
    "- steps: the short sequence of actions.\n\n"
    "Then list every distinct object you see (objects), each with a description that separates it from "
    "look-alikes, point_px = [u, v] at the centre of its visible surface, and bbox_px = [u0, v0, u1, v1], a "
    "tight box around the whole object. Boxes matter most for containers and support surfaces, whose walls and "
    "interior look like separate pieces in depth. When two objects look alike, compare their labels, colours, "
    "caps and sizes explicitly before deciding which one the instruction names.\n\n"
    "For each skill call choose grasp_strategy from: {grasps}. Give grasp_point_px: the pixel on the object "
    "where the gripper should take hold (the object's centre for top_down_center; a point on the rim for "
    "top_down_rim, preferably on the side of the rim that is clear of other objects). Choose approach from: "
    "{approaches}. The robot base is the grey pedestal at the far side of the scene (top of the image); its arm "
    "reaches about {reach_cm} cm from the base, so objects at the near edge of the layout, closest to the camera, "
    "are the far ones for the robot. Give approach_reason. Give placement: 'inside' a container or 'on_top' of a "
    "support.\n\n"
    "If the instruction is ambiguous given the scene, set status=ambiguous. If no skill in the library can do "
    "it, set status=unsupported. Skill library: {skills}"
)


def compact_request(system: str, schema: Dict) -> Tuple[str, Dict]:
    """The same plan request without written reasoning (opt-in: the compact_plan add-on, spar.addons): about a
    quarter of the output tokens. Drops task_understanding, rationale and the grasp_reason, approach_reason,
    relation_constraints and termination fields of the skill calls, and asks for short descriptions of only the
    objects that matter. Applied to the formatted prompt and the schema as they are sent (after any add-on that
    extends them)."""
    s = json.loads(json.dumps(schema))
    for k in ("task_understanding", "rationale"):
        s["properties"].pop(k, None)
    s["required"] = [k for k in s["required"] if k not in ("task_understanding", "rationale")]
    sc = s["properties"]["skill_calls"]["items"]
    for k in ("grasp_reason", "approach_reason", "relation_constraints", "termination"):
        sc["properties"].pop(k, None)
    sc["required"] = [k for k in sc["required"] if k in sc["properties"]]
    i0 = system.index("Work through the task")
    i1 = system.index("Then list every distinct object")
    system = (system[:i0] + "Be brief: no explanations or reasoning text in the answer.\n\n"
              + system[i1:].replace("Then list every distinct object you see (objects), each with a description that "
                                    "separates it from look-alikes",
                                    "List only the objects the instruction names, their look-alikes and the "
                                    "destination (objects), each with a description of at most 8 words that "
                                    "separates it from look-alikes").replace(" Give approach_reason.", ""))
    return system, s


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
        gp = c.get("grasp_point_px") or None
        if gp is not None and (len(gp) != 2 or not (0 <= gp[0] < width and 0 <= gp[1] < height)):
            gp = None
        strategy = c.get("grasp_strategy") or "top_down_center"
        calls.append(SkillCall(c["skill_name"], {"pick": c["pick"], "place": c["place"]},
                               list(c.get("relation_constraints", [])), c.get("termination", ""),
                               grasp_strategy=strategy if strategy in GRASP_STRATEGIES else "top_down_center",
                               grasp_point_px=gp, grasp_reason=c.get("grasp_reason", ""),
                               placement=c.get("placement") or "inside",
                               approach=c.get("approach") if c.get("approach") in APPROACHES else "top_down",
                               approach_reason=c.get("approach_reason", "")))
    status = data.get("status", "error")
    if status == "ok" and not calls:
        status = "error"
    return SemanticPlan(task_id, instruction, objs, calls, status=status, rationale=data.get("rationale", ""),
                        agent_id=agent_id, model_version=model, usage=usage,
                        task_understanding=data.get("task_understanding") or {})


class VLMPlanner:
    """One model call per plan. Subclasses implement _ask(system, images_b64, text, schema) -> (json, usage)."""
    agent_id = "vlm_planner"
    model = ""
    gripper_description: str = DEFAULT_GRIPPER  # the agent overwrites both from the robot config
    reach_cm: int = 75
    compact_plan: bool = False  # opt-in (compact_plan add-on): ask for the plan without written reasoning

    def _ask(self, system: str, images_b64: List[str], text: str, schema: Dict) -> Tuple[Optional[Dict], Dict]:
        raise NotImplementedError

    view_upscale: int = 3  # LIBERO images are 256 px; labels are a few pixels wide without upscaling
    # "pixel": the model answers in pixels of the image it is shown. "norm1000": it answers on a 0-1000 grid on
    # both axes regardless of image size (the native grounding format of the Qwen-VL family).
    coord_space: str = "pixel"

    def plan(self, task_id: str, instruction: str, observation, history=None) -> SemanticPlan:
        cam = observation.cameras["side"]
        h, w = cam.rgb.shape[:2]
        img, k = _planner_view(cam, self.view_upscale)
        vh, vw = img.shape[:2]
        kx = ky = k
        if self.coord_space == "norm1000":
            vw, vh = 1000, 1000  # answers are on a 0-1000 grid; map back with the camera size
            kx, ky = 1000.0 / w, 1000.0 / h
        system = SYSTEM.format(w=vw, h=vh, skills=json.dumps(SKILLS_DOC), grasps=json.dumps(GRASP_STRATEGIES),
                               approaches=json.dumps(APPROACHES), reach_cm=self.reach_cm,
                               gripper=self.gripper_description)
        schema = PLAN_SCHEMA
        if self.compact_plan:
            system, schema = compact_request(system, schema)
        data, usage = self._ask(system, [encode_png_b64(img)], f"Instruction: {instruction}", schema)
        if data is None:
            return SemanticPlan(task_id, instruction, [], [], status="error", rationale=usage.get("error", ""),
                                agent_id=self.agent_id, model_version=self.model, usage=usage)
        usage["view_scale"] = k
        usage["view_px"] = [vw, vh]
        usage["view_is_native_hires"] = cam.rgb_hires is not None
        plan = plan_from_json(task_id, instruction, data, vw, vh, self.agent_id, self.model, usage)
        usage["coord_space"] = self.coord_space
        for o in plan.object_queries:  # back to camera pixels
            if o.point_hint_px:
                o.point_hint_px = [o.point_hint_px[0] / kx, o.point_hint_px[1] / ky]
            if o.bbox_hint_px:
                b = o.bbox_hint_px
                o.bbox_hint_px = [b[0] / kx, b[1] / ky, b[2] / kx, b[3] / ky]
        for c in plan.ordered_skill_calls:
            if c.grasp_point_px:
                c.grasp_point_px = [c.grasp_point_px[0] / kx, c.grasp_point_px[1] / ky]
        return plan

def _planner_view(cam, upscale: int):
    """Image shown to the planner and its scale relative to the geometry image: the native high-resolution
    view when the backend provides one, otherwise the geometry image upscaled."""
    if cam.rgb_hires is not None:
        return cam.rgb_hires, cam.rgb_hires.shape[1] / cam.rgb.shape[1]
    k = max(int(upscale), 1)
    return _upscale(cam.rgb, k), float(k)


def _upscale(rgb: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return rgb
    from PIL import Image
    return np.asarray(Image.fromarray(rgb).resize((rgb.shape[1] * k, rgb.shape[0] * k), Image.BICUBIC))
