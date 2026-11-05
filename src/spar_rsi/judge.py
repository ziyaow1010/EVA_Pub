"""A VLM looks at the scene before and after an episode and says whether the task was done.

One judge for every arm (the experiment's `judge:`), so the arms are judged alike; `judge: {own: true}` makes each
arm's own model judge its own episodes instead (self-improvement with no person at all). The person can confirm or
correct any verdict later; what the updates learn from is the experiment's `label` (human | judge | self).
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
