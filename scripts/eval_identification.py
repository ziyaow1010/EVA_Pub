"""Offline target-identification benchmark (no simulation): does the planner point at the right object,
and does the self-check help or hurt?

For each saved initial observation it runs plan() and verify(), then compares the pick point with a reference
pixel whose correctness was confirmed by the LIBERO evaluator in an earlier run.

    python scripts/eval_identification.py --config configs/experiments/libero_object_claude_code.yaml \
        --runs outputs/runs/regress_annotations --out outputs/identification/claude_code
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spar import SparConfig  # noqa: E402
from spar.agent.targets import PromptLocator, prompts_from_plan  # noqa: E402
from spar.config import REPO_ROOT  # noqa: E402
from spar.planning import make_planner, supports_verify  # noqa: E402
from spar.types import CameraFrame, CameraIntrinsics, CameraStatus, Observation, Pose, RobotState  # noqa: E402

# Reference pick pixels: the session annotations (each confirmed by an evaluator success), except t08 i0,
# where the annotation was wrong; the corrected pixel is the box the oracle run picked successfully.
REFERENCE_OVERRIDES = {"libero_object:8:0": [67, 124]}
TOL_PX = 12.0


def load_obs(npz_path):
    z = np.load(npz_path)
    K = z["K"]
    h, w = z["rgb"].shape[:2]
    intr = CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], width=w, height=h)
    depth = z["depth_m"]
    cam = CameraFrame("side", CameraStatus.AVAILABLE, float(z["timestamp"]), rgb=z["rgb"], rgb_intrinsics=intr,
                      depth_m=depth, depth_intrinsics=intr, validity_mask=np.isfinite(depth) & (depth > 0.05),
                      T_base_camera=z["T_base_camera"])
    return Observation("offline", cam.timestamp, {"side": cam},
                       RobotState(cam.timestamp, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--runs", required=True, help="run directory with episode.json + obs_initial_side_*.npz")
    ap.add_argument("--annotations", default="benchmarks/agent_points/claude_session_points_i000.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--hires-dir", default=None, help="PNG views from scripts/render_initial_views.py")
    ap.add_argument("--no-check", action="store_true", help="plan only")
    a = ap.parse_args()
    cfg = SparConfig.from_yaml(a.config)
    planner = make_planner(cfg.agent.planner)
    ann_path = a.annotations if os.path.isabs(a.annotations) else str(REPO_ROOT / a.annotations)
    ref = {k: v["pick"] for k, v in json.load(open(ann_path)).items() if not k.startswith("_")}
    ref.update(REFERENCE_OVERRIDES)
    os.makedirs(a.out, exist_ok=True)
    out_file = os.path.join(a.out, "identification.jsonl")
    done = {json.loads(l)["key"] for l in open(out_file)} if os.path.exists(out_file) else set()
    eps = sorted(glob.glob(os.path.join(a.runs, "*", "episode.json")))[: a.limit]
    for ep in eps:
        r = json.load(open(ep))
        key = f"{r['task_id']}:{r['init_state_id']}"
        if key in done or key not in ref:
            continue
        npz = glob.glob(os.path.join(os.path.dirname(ep), "obs_initial_side_*.npz"))
        if not npz:
            continue
        obs = load_obs(npz[0])
        if a.hires_dir:
            from PIL import Image
            name = os.path.basename(os.path.dirname(ep)).rsplit("_s", 1)[0] + ".png"
            hp = os.path.join(a.hires_dir, name)
            if os.path.exists(hp):
                obs.cameras["side"].rgb_hires = np.asarray(Image.open(hp).convert("RGB"))
        row = {"key": key, "instruction": r["instruction"], "reference_px": ref[key]}
        plan = planner.plan(key, r["instruction"], obs)
        row["plan_status"] = plan.status
        row["plan_usage"] = {k: v for k, v in (plan.usage or {}).items() if k not in ("io_dir", "calls")}
        dist = lambda p: float(np.linalg.norm(np.array(p, float) - np.array(ref[key], float)))  # noqa: E731
        if plan.status == "ok" and plan.ordered_skill_calls:
            st = plan.ordered_skill_calls[0].semantic_targets
            byid = {o.object_id: o for o in plan.object_queries}
            pk = byid.get(st["pick"])
            row["plan_pick_px"] = pk.point_hint_px if pk else None
            row["plan_correct"] = bool(pk and pk.point_hint_px and dist(pk.point_hint_px) <= TOL_PX)
            row["final_pick_px"], row["final_correct"] = row["plan_pick_px"], row["plan_correct"]
            prompts = prompts_from_plan(plan, st["pick"], st["place"])
            if not a.no_check and supports_verify(planner) and prompts and st["place"] in byid:
                loc = PromptLocator(prompts)
                objs = [pk, byid[st["place"]]]
                masks = [loc.locate("pick", objs[0], obs)[0], loc.locate("place", objs[1], obs)[0]]
                chk = planner.verify(obs, objs, masks, plan.object_queries)
                row["check_usage"] = {k: v for k, v in chk.get("usage", {}).items() if k != "io_dir"}
                t = next((x for x in chk.get("targets", []) if x.get("object_id") == pk.object_id), None)
                if t:
                    chosen = byid.get(t.get("chosen_object_id"))
                    row["check_chosen"], row["check_mask_ok"] = t.get("chosen_object_id"), t.get("mask_ok")
                    row["check_reason"] = t.get("reason", "")[:300]
                    row["check_switched"] = bool(chosen and chosen.object_id != pk.object_id)
                    if row["check_switched"] and chosen.point_hint_px:
                        row["final_pick_px"] = chosen.point_hint_px
                        row["final_correct"] = dist(chosen.point_hint_px) <= TOL_PX
        else:
            row["plan_correct"] = row["final_correct"] = False
        with open(out_file, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"{key}: plan_correct={row['plan_correct']} switched={row.get('check_switched')} "
              f"final_correct={row['final_correct']}", flush=True)
    rows = [json.loads(l) for l in open(out_file)]
    sw = [x for x in rows if x.get("check_switched")]
    summary = {"scenes": len(rows), "plan_correct": sum(x["plan_correct"] for x in rows),
               "final_correct": sum(x["final_correct"] for x in rows), "check_switches": len(sw),
               "switch_fixed": sum((not x["plan_correct"]) and x["final_correct"] for x in sw),
               "switch_broke": sum(x["plan_correct"] and not x["final_correct"] for x in sw),
               "wrong_scenes_after_plan": [x["key"] for x in rows if not x["plan_correct"]],
               "wrong_scenes_final": [x["key"] for x in rows if not x["final_correct"]]}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
