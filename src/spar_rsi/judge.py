"""A VLM looks at the scene before and after an episode and says whether the task was done.

One judge for every arm (the experiment's `judge:`), so the arms are judged alike; `judge: {own: true}` makes each
arm's own model judge its own episodes instead (self-improvement with no person at all). The person can confirm or
correct any verdict later; what the updates learn from is the experiment's `label` (human | judge | self).

The same model also checks the set-up before an episode (the scene now against the first set-up of the task in the
round) and, for a failed episode, watches the recording and says what went wrong and from which moment the task could
no longer succeed (the note for the agent's review and the end of the episode, instead of the person's).
"""
from __future__ import annotations

import base64
import io
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

JUDGE_SYSTEM = (
    "You check whether a robot arm did a tabletop task. You are shown camera images of the robot cell: first the "
    "scene before the robot started, then the scene after it finished (the side camera, and the wrist camera when "
    "given). Compare them. The task is done only if its end state is reached exactly as instructed: the right "
    "object(s), in or on the right place, upright when that matters, nothing that should have stayed in place knocked "
    "over or moved off the table. An object held in the gripper is not placed. Judge only from what the images show; "
    "if they cannot show it (occluded, out of view), say so and answer with low confidence.")

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "done": {"type": "boolean", "description": "true if the task's end state is reached exactly as instructed"},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "reason": {"type": "string", "description": "one or two sentences: what the after image shows"},
        "scene_changed": {"type": "string",
                          "description": "what else moved, fell or broke compared with before (empty if nothing)"},
    },
    "required": ["done", "confidence", "reason", "scene_changed"],
    "additionalProperties": False,
}

Ask = Callable[[str, List[str], str, Dict[str, Any]], Any]


def png_b64(rgb: np.ndarray, width: int = 800) -> str:
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(rgb[..., :3]))
    if width and im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def judge_episode(ask: Ask, instruction: str, before: Optional[np.ndarray], after: Dict[str, np.ndarray]
                  ) -> Dict[str, Any]:
    """{"done", "confidence", "reason", "scene_changed", "judge_s"} or {"error": ...}."""
    images, lines = [], []
    if before is not None:
        images.append(png_b64(before))
        lines.append(f"Image {len(images)}: side camera, before the robot started.")
    for name in ("side", "wrist"):
        if after.get(name) is not None:
            images.append(png_b64(after[name]))
            lines.append(f"Image {len(images)}: {name} camera, after the robot finished.")
    if not any(after.get(n) is not None for n in ("side", "wrist")):
        return {"error": "no image after the episode"}
    text = "\n".join(lines) + f"\n\nTask: {instruction}\nWas the task done?"
    t = time.monotonic()
    try:
        data, usage = ask(JUDGE_SYSTEM, images, text, JUDGE_SCHEMA)
    except Exception as e:
        return {"error": repr(e)[:300], "judge_s": round(time.monotonic() - t, 1)}
    if not isinstance(data, dict) or not isinstance(data.get("done"), bool):
        return {"error": f"no verdict: {(usage or {}).get('error', data)!s:.200}",
                "judge_s": round(time.monotonic() - t, 1)}
    return {"done": data["done"], "confidence": data.get("confidence") or "low", "reason": str(data.get("reason", "")),
            "scene_changed": str(data.get("scene_changed", "")), "judge_s": round(time.monotonic() - t, 1)}


def judge_ask(exp, arm) -> Optional[Ask]:
    """The judge's model: the experiment's `judge` config (+ planner overrides), or the arm's own model with
    `own: true`; None without a judge."""
    from spar_rsi.cell import arm_config
    from spar_rsi.experiment import Arm
    from spar_real.runner import real_planner
    j = exp.judge or {}
    if not j:
        return None
    if j.get("own"):
        cfg = arm_config(arm, j.get("planner") or {})
    else:
        cfg = arm_config(Arm(id="judge", config=j["config"], planner=j.get("planner") or {}))
    return real_planner(cfg.agent.planner, True)._ask


# ------------------------------------------------------------------------------------- set-up check, failure moment
SETUP_SYSTEM = (
    "You check how a robot cell's table is set up before an attempt at a task. You are shown the side camera now, and "
    "when given, the same camera at the start of an earlier attempt of the same task (the reference set-up; every "
    "attempt must start from the same scene). Compare the objects on the table: the same objects, each in about the "
    "same place (within about 2 cm) and the same orientation, nothing extra, nothing missing. Ignore the robot arm, "
    "light and shadows. Without a reference, say whether the scene has what the set-up description asks for. Name "
    "each difference concretely as seen in the image (which object, left / right / closer / further, about how far).")

SETUP_SCHEMA = {
    "type": "object",
    "properties": {
        "matches": {"type": "boolean", "description": "true if the attempt can start from this scene as it is"},
        "differences": {"type": "string", "description": "what to change, object by object (empty if it matches)"},
    },
    "required": ["matches", "differences"],
    "additionalProperties": False,
}

FAILURE_SYSTEM = (
    "You watch the recording of a robot arm's failed attempt at a tabletop task: frames of the side camera with their "
    "times, and the arm's motions with their times. Say in one or two sentences what went wrong, concretely (what "
    "the gripper did with which object, when), and the moment, in seconds, from which the task could no longer "
    "succeed in this attempt (e.g. the object fell, the wrong object was placed, the arm gave up).")

FAILURE_SCHEMA = {
    "type": "object",
    "properties": {
        "what_went_wrong": {"type": "string"},
        "moment_s": {"type": "number", "description": "seconds since the start of the recording"},
    },
    "required": ["what_went_wrong", "moment_s"],
    "additionalProperties": False,
}


def check_setup(ask: Ask, instruction: str, setup: str, live: np.ndarray, reference: Optional[np.ndarray] = None
                ) -> Dict[str, Any]:
    """{"matches", "differences", "check_s"} or {"error"}."""
    images = [png_b64(live)]
    lines = ["Image 1: side camera now."]
    if reference is not None:
        images.append(png_b64(reference))
        lines.append("Image 2: side camera at the start of an earlier attempt of this task (the reference set-up).")
    text = "\n".join(lines) + f"\n\nTask: {instruction}\nSet-up: {setup or '(not described)'}\nCan the attempt start?"
    t = time.monotonic()
    try:
        data, usage = ask(SETUP_SYSTEM, images, text, SETUP_SCHEMA)
    except Exception as e:
        return {"error": repr(e)[:300]}
    if not isinstance(data, dict) or not isinstance(data.get("matches"), bool):
        return {"error": f"no answer: {(usage or {}).get('error', data)!s:.200}"}
    return {"matches": data["matches"], "differences": str(data.get("differences", "")),
            "with_reference": reference is not None, "check_s": round(time.monotonic() - t, 1)}


def describe_failure(ask: Ask, instruction: str, frames: List[Any], actions: List[Dict[str, Any]],
                     judge_reason: str = "") -> Dict[str, Any]:
    """`frames`: [(t, rgb)] of the side camera. {"what_went_wrong", "moment_s"} or {"error"}."""
    if not frames:
        return {"error": "no frames"}
    images = [png_b64(rgb, 640) for _, rgb in frames]
    lines = [f"Image {i + 1}: t = {t:.1f} s" for i, (t, _) in enumerate(frames)]
    acts = [f"{a.get('start', a.get('t', 0)):.1f}-{a.get('t', 0):.1f} s: "
            + ({"close": "gripper closed", "open": "gripper opened"}.get(a.get("kind"))
               or f"move to {a.get('target_xyz_m')} m, {'arrived' if a.get('arrived') else 'did not arrive'}")
            for a in actions[:60]]
    text = ("\n".join(lines) + "\n\nThe arm's motions:\n" + ("\n".join(acts) or "(none recorded)")
            + f"\n\nTask: {instruction}\nThe task was not done." + (f" At the end: {judge_reason}" if judge_reason else "")
            + "\nWhat went wrong, and from which moment could it no longer succeed?")
    t = time.monotonic()
    try:
        data, usage = ask(FAILURE_SYSTEM, images, text, FAILURE_SCHEMA)
    except Exception as e:
        return {"error": repr(e)[:300]}
    if not isinstance(data, dict) or not data.get("what_went_wrong"):
        return {"error": f"no answer: {(usage or {}).get('error', data)!s:.200}"}
    try:
        moment = float(data.get("moment_s"))
    except (TypeError, ValueError):
        moment = None
    last = frames[-1][0]
    if moment is not None:
        moment = round(min(max(moment, 0.0), last), 2)
    return {"what_went_wrong": str(data["what_went_wrong"]), "moment_s": moment,
            "describe_s": round(time.monotonic() - t, 1)}
