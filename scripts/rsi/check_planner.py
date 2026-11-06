#!/usr/bin/env python3
"""One planning call of the cell's agent on a saved image, without the robot: is the served model answering the way
the agent needs (a usable plan, points on the right objects), and how long does it take. The image is shown to the
planner as the cell shows its side camera (a 1280x720 frame is the planner view, half of it the geometry image);
the plan's points are drawn on a copy of the image.

  python scripts/rsi/check_planner.py --image side.png "put the carrot in the blue bowl"
  python scripts/rsi/check_planner.py --image side.png --url http://127.0.0.1:8301/v1 --n 3 "put the corn in the bowl"
Run from the repo root. The model is the one of --config (default: the 9B pick-and-place config); --url overrides
SPAR_VLM_URL. Point two servers at the same image to compare them: with the same weights and settings they pick the
same objects for the same roles, with points within a few tens of pixels (temperature 0, but a batching server is not
bit-for-bit repeatable: on the coevo server two calls differed in wording and by up to 26 px of 1280).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("instruction")
    ap.add_argument("--image", required=True, help="a side-camera frame (spar-real snapshot saves one), or any photo")
    ap.add_argument("--config", default="configs/experiments/uf850_pickplace_qwen35_9b.yaml")
    ap.add_argument("--url", default=None, help="model server, e.g. http://127.0.0.1:8301/v1 (sets SPAR_VLM_URL)")
    ap.add_argument("--n", type=int, default=1, help="repeat the call (timing; the answers should not change)")
    ap.add_argument("--out", default=None, help="annotated image (default: <image>_plan.png)")
    a = ap.parse_args()
    if a.url:
        os.environ["SPAR_VLM_URL"] = a.url
    from spar import SparConfig
    from spar_real.runner import real_planner

    cfg = SparConfig.from_yaml(a.config)
    planner = real_planner(cfg.agent.planner)
    full = np.asarray(Image.open(a.image).convert("RGB"))
    small = full[::2, ::2] if full.shape[1] >= 1000 else full  # the cell: 1280x720 planner view, 640x360 geometry
    k = full.shape[1] / small.shape[1]
    obs = SimpleNamespace(cameras={"side": SimpleNamespace(rgb=small, rgb_hires=full if k > 1 else None)})
    print(f"model {cfg.agent.planner.model} at {os.path.expandvars(cfg.agent.planner.base_url or '')}; "
          f"image {full.shape[1]}x{full.shape[0]}")

    plan, rows = None, []
    for i in range(a.n):
        t = time.monotonic()
        try:
            plan = planner.plan("check", a.instruction, obs)
        except Exception as e:  # what an episode would record as an agent error
            print(f"call {i + 1}: FAILED after {time.monotonic() - t:.1f} s: {e!r}"[:400])
            return 1
        dt = time.monotonic() - t
        objs = [(o.object_id, o.role, o.description, [round(v * k) for v in (o.point_hint_px or [])])
                for o in plan.object_queries]
        rows.append({"call": i + 1, "status": plan.status, "wall_s": round(dt, 1), "objects": objs,
                     "tokens": plan.usage.get("tokens_out")})
        print(f"call {i + 1}: {plan.status} in {dt:.1f} s, {rows[-1]['tokens']} tokens")
    usable = plan.status == "ok" and plan.ordered_skill_calls and all(o.point_hint_px for o in plan.object_queries)
    print(f"rationale: {plan.rationale[:300]}")
    for oid, role, desc, pt in rows[-1]["objects"]:
        print(f"  {oid} ({role}): {desc}  point {pt}")
    for c in plan.ordered_skill_calls:
        print(f"  {c.skill_name} {c.semantic_targets} grasp {c.grasp_strategy}, placement {c.placement}, "
              f"approach {c.approach}")
    if a.n > 1:
        roles = [[(o[0], o[1]) for o in r["objects"]] for r in rows]
        same = all(x == roles[0] for x in roles)
        far = max((float(np.hypot(p[0] - q[0], p[1] - q[1])) for r in rows[1:]
                   for (_, _, _, p), (_, _, _, q) in zip(r["objects"], rows[0]["objects"]) if p and q), default=0.0)
        print(f"same objects and roles in all {a.n} calls: {same}; points at most {far:.0f} px from the first call's")
    print("USABLE plan" if usable else "NOT usable: no skill call, or an object without a point")

    im = Image.fromarray(full).convert("RGB")
    d = ImageDraw.Draw(im)
    colors = {"pick_target": (255, 60, 60), "place_target": (60, 160, 255)}
    for o in plan.object_queries:
        col = colors.get(o.role, (240, 200, 0))
        if o.bbox_hint_px:
            d.rectangle([v * k for v in o.bbox_hint_px], outline=col, width=2)
        if o.point_hint_px:
            u, v = o.point_hint_px[0] * k, o.point_hint_px[1] * k
            d.ellipse([u - 7, v - 7, u + 7, v + 7], outline=col, width=3)
            d.text((u + 10, v - 8), f"{o.object_id} {o.role}: {o.description}"[:60], fill=col)
    out = Path(a.out or Path(a.image).with_name(Path(a.image).stem + "_plan.png"))
    im.save(out)
    (out.with_suffix(".json")).write_text(json.dumps({"instruction": a.instruction, "image": a.image,
                                                      "usable": bool(usable), "calls": rows}, indent=1))
    print(f"annotated image: {out}")
    return 0 if usable else 2


if __name__ == "__main__":
    sys.exit(main())
