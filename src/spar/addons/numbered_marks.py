"""numbered_selection add-on: the planner confirms the pick target by number on a view with numbered objects.

Why: a small planner can point at the wrong one of two look-alike objects (two bowls, two mugs) or at the edge of
the right one. Choosing a number on a marked view is a second, simpler question that catches such mistakes.

How: after the plan (and before each later call of a multi-call plan), the objects standing above the table are
segmented from depth (class-agnostic, as SPAR's point segmentation), each gets a white numbered mark just above it
on the planner's view, and the planner is shown the clean and the marked view and answers which number to pick.
If the chosen object is not the one the plan pointed at, the planner points again on a view where that object is
circled; the pick prompt moves only if the new point lies on the chosen object, otherwise the plan is kept.
Geometry is still measured from depth. Needs a planner that talks to an OpenAI-compatible server (it sends its
own requests through the planner's `_post`); with another planner the step records the failed request and the
plan is kept.
"""
from __future__ import annotations

import json
import re
import time
from typing import Dict, List, Optional

import numpy as np
from scipy import ndimage

from spar.perception.scene import _base_points_image, estimate_table_z
from spar.planning.vlm import _planner_view, encode_png_b64

PROMPT = """Instruction: {instruction}

You control a robot arm that picks one object and places it somewhere. The first image shows the scene. The second image is the same scene where every separate object found on the table has a white numbered mark just above it.
First name the object to pick and the destination as the instruction describes them, and say how you tell them apart from look-alike objects (label, colour, shape, or position relative to other objects). Then give the mark numbers.
Answer with JSON only: {{"pick_object": "...", "destination": "...", "how_to_tell_apart": "...", "pick": <number>, "place": <number>}}"""


def objects_from_depth(obs, min_px: int = 20, merge_m: float = 0.03) -> List[Dict]:
    """Above-table depth components cut at depth edges; the robot's base (near the base-frame origin), far walls
    and high floating parts (the robot hand) dropped; parts of one object merged: centroids within merge_m in the
    table plane AND overlapping height ranges (so a bowl standing on a box, ramekin or cabinet stays separate).
    Depth edges can still cut a bowl into a big part and a thin rim piece; so the mark only says WHICH object, and
    the planner points at it again (repoint) to say WHERE."""
    cam = obs.cameras["side"]
    pb = _base_points_image(cam)
    h = np.nan_to_num(pb[..., 2], nan=-1) - estimate_table_z(obs)
    d = np.nan_to_num(cam.depth_m, nan=0.0)
    seed = (h > 0.01) & (h < 0.30) & (ndimage.maximum_filter(d, 3) - ndimage.minimum_filter(d, 3) < 0.015)
    lab, n = ndimage.label(seed)
    comps = []
    for c in range(1, n + 1):
        m = lab == c
        if m.sum() < min_px:
            continue
        ctr = np.nanmean(pb[m], 0)
        if not 0.2 < np.linalg.norm(ctr[:2]) < 1.0 or np.nanmin(h[m]) > 0.27:
            continue
        hz = h[m]
        hz = hz[np.isfinite(hz)]
        p3 = pb[m]
        p3 = p3[np.isfinite(p3).all(1)]
        comps.append({"mask": m, "main": m, "centroid": ctr, "pts": p3[:: max(1, len(p3) // 400)],
                      "z": (float(np.percentile(hz, 5)), float(np.percentile(hz, 95)))})
    merged = True
    while merged:
        merged = False
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i], comps[j]
                ov = min(a["z"][1], b["z"][1]) - max(a["z"][0], b["z"][0])
                short = min(a["z"][1] - a["z"][0], b["z"][1] - b["z"][0]) + 1e-3
                if ov <= 0.5 * short:
                    continue
                if np.linalg.norm(a["centroid"][:2] - b["centroid"][:2]) < merge_m:
                    m = a["mask"] | b["mask"]
                    main = a["main"] if a["main"].sum() >= b["main"].sum() else b["main"]
                    comps[i] = {"mask": m, "main": main, "centroid": np.nanmean(pb[m], 0),
                                "pts": np.concatenate([a["pts"], b["pts"]]),
                                "z": (min(a["z"][0], b["z"][0]), max(a["z"][1], b["z"][1]))}
                    comps.pop(j)
                    merged = True
                    break
            if merged:
                break
    out = []
    for c in comps:
        vs, us = np.nonzero(c["main"])  # point inside the largest part, near its centre (what pointing would hit)
        k = np.argmin((us - us.mean()) ** 2 + (vs - vs.mean()) ** 2)
        mv, mu = np.nonzero(c["mask"])
        out.append({"uv": [float(us[k]), float(vs[k])], "top": [float(mu[mv == mv.min()].mean()), float(mv.min())],
                    "bbox": [float(mu.min()), float(mv.min()), float(mu.max()), float(mv.max())],
                    "mask": c["mask"], "centroid": c["centroid"].tolist(),
                    "extent_m": float(np.ptp(c["pts"][:, :2], 0).max()) if len(c["pts"]) else 0.0})
    out.sort(key=lambda o: (o["uv"][1], o["uv"][0]))
    return out


def draw_marks(img: np.ndarray, objs: List[Dict], scale: float) -> np.ndarray:
    """The planner's view with a white box holding each object's number just above the object."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", int(6 * scale))
    except Exception:
        font = ImageFont.load_default()
    for i, o in enumerate(objs, 1):
        s = str(i)
        w, hh = dr.textbbox((0, 0), s, font=font)[2:]
        x, y = o["top"][0] * scale, o["top"][1] * scale - hh / 2 - 6
        dr.rectangle([x - w / 2 - 3, y - hh / 2 - 3, x + w / 2 + 3, y + hh / 2 + 3], fill="white", outline="black",
                     width=2)
        dr.text((x - w / 2, y - hh / 2 - 1), s, fill="black", font=font)
    return np.asarray(im)


def choose_pick(planner, obs, instruction: str, call, q: Dict, tr: Dict, hint: Optional[str] = None,
                key: str = "numbered_selection") -> None:
    """Ask for the pick target by number; move the plan's pick prompt there if it differs. Records tr[key].
    hint (multi-call plans): the plan's description of what this call picks, so that "put both A and B ..." is
    not answered with the other object."""
    rec: Dict = {}
    tr[key] = rec
    t0 = time.monotonic()
    try:
        objs = objects_from_depth(obs)
    except Exception as e:  # never break the episode over this
        rec["status"] = f"segmentation_failed: {e!r}"
        return
    rec["n_marks"] = len(objs)
    if not objs:
        rec["status"] = "no_objects"
        return
    cam = obs.cameras["side"]
    img, k = _planner_view(cam, planner.view_upscale)
    marked = draw_marks(img, objs, k)
    body = {"model": planner.model, "temperature": 0.0, "max_tokens": 600, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encode_png_b64(img)}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encode_png_b64(marked)}},
        {"type": "text", "text": PROMPT.format(instruction=instruction)
         + (f"\n\nThis is one step of the task: in this step the object to pick is {hint}." if hint else "")}]}]}
    try:
        resp = planner._post(body)
        text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
        m = re.search(r"\{.*\}", text, re.S)
        ans = json.loads(m.group(0)) if m else None
    except Exception as e:
        rec["status"] = f"request_failed: {e!r}"
        return
    n = ans.get("pick") if isinstance(ans, dict) else None
    rec["latency_s"] = time.monotonic() - t0
    rec["answer"] = ans
    if not isinstance(n, int) or not 1 <= n <= len(objs):
        rec["status"] = "no_valid_number"
        return
    o = objs[n - 1]
    pk = q[call.semantic_targets["pick"]]
    old = pk.point_hint_px
    near = ndimage.binary_dilation(o["mask"], iterations=3)
    same = False
    if old and 0 <= int(round(old[1])) < near.shape[0] and 0 <= int(round(old[0])) < near.shape[1]:
        u, v = int(round(old[0])), int(round(old[1]))
        p = _base_points_image(cam)[v, u]
        same = bool(near[v, u]) or (bool(np.isfinite(p).all())
                                    and float(np.linalg.norm(p[:2] - np.asarray(o["centroid"][:2]))) < 0.06)
    rec.update(status="ok", chosen=n, chosen_uv=o["uv"], chosen_centroid_m=o["centroid"], planner_uv=old,
               agrees_with_plan=same)
    if not same:
        # The planner points again on a view where the chosen object is circled; the prompt moves only if the new
        # point lands on the chosen object. Otherwise the original plan stays: a failed repoint usually means the
        # original point was already on the target (another depth piece of the same object, or a wrong mark),
        # while the mark's own point can sit on a thin rim piece.
        rp = _repoint(planner, obs, instruction, o, k)
        rec["repoint"] = {x: y for x, y in rp.items() if x != "usage"}
        if rp.get("ok"):
            rec["overridden"] = True
            pk.point_hint_px, pk.bbox_hint_px = rp["point_px"], rp.get("bbox_px") or list(o["bbox"])
            call.grasp_point_px = rp.get("grasp_point_px")
            call.grasp_strategy = rp.get("grasp_strategy") or call.grasp_strategy
        else:
            rec["kept_plan"] = True


def _circled(img: np.ndarray, o: Dict, scale: float) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(img).convert("RGB")
    dr = ImageDraw.Draw(im)
    u0, v0, u1, v1 = [x * scale for x in o["bbox"]]
    cx, cy = (u0 + u1) / 2, (v0 + v1) / 2
    r = max(u1 - u0, v1 - v0) / 2 + 6 * scale
    dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 0, 0), width=max(3, int(scale)))
    return np.asarray(im)


def _repoint(planner, obs, instruction: str, o: Dict, k: float) -> Dict:
    """Plan again on the view where the chosen object is circled in red; accept the new pick point if it lies on
    the chosen object (on its mask dilated by 3 px, or within 6 cm of it in the table plane)."""
    cam = obs.cameras["side"]
    saved = cam.rgb_hires
    try:
        img, kk = _planner_view(cam, planner.view_upscale)
        cam.rgb_hires = _circled(img, o, kk)  # without a native high-res view this is the upscaled one: same scale
        p = planner.plan("", instruction + " (The object to pick is the one inside the red circle.)", obs)
    except Exception as e:
        return {"ok": False, "error": repr(e)}
    finally:
        cam.rgb_hires = saved
    if p.status != "ok" or not p.ordered_skill_calls:
        return {"ok": False, "error": f"plan status {p.status}"}
    c = p.ordered_skill_calls[0]
    q = {x.object_id: x for x in p.object_queries}
    pk = q.get(c.semantic_targets.get("pick"))
    if pk is None or not pk.point_hint_px:
        return {"ok": False, "error": "no pick point"}
    u, v = int(round(pk.point_hint_px[0])), int(round(pk.point_hint_px[1]))
    pb = _base_points_image(cam)
    if not (0 <= v < pb.shape[0] and 0 <= u < pb.shape[1]) or not np.isfinite(pb[v, u]).all():
        return {"ok": False, "error": "pick point off the depth image"}
    d = float(np.linalg.norm(pb[v, u, :2] - np.asarray(o["centroid"][:2])))
    out = {"point_px": list(pk.point_hint_px), "bbox_px": list(pk.bbox_hint_px) if pk.bbox_hint_px else None,
           "grasp_point_px": list(c.grasp_point_px) if c.grasp_point_px else None, "grasp_strategy": c.grasp_strategy,
           "dist_to_mark_m": d, "usage": p.usage}
    out["ok"] = d < 0.06 or bool(ndimage.binary_dilation(o["mask"], iterations=3)[v, u])
    return out
