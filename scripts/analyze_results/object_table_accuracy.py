"""Accuracy of the open agent's free object table against simulator ground truth, offline (no simulator, no model).

Input: recorded round-0 observations (`obs_round0_*.npz`, copied as <run>__<episode_id>.npz into one directory) and
the ground truth written by perception_bias.py. For every movable object: how many table entries fall on it (a
hollow object split at its rim gives two), and how far the centre the table reports is from the centre of the
object's geometry.

    python scripts/analyze_results/object_table_accuracy.py <obs_dir> <perception_bias.json> [--field centre_xy_m]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re

import numpy as np

from spar.open.measure import scene_objects
from spar.perception.scene import estimate_table_z
from spar.types import CameraFrame, CameraIntrinsics, CameraStatus, Observation


def load_obs(path: str) -> Observation:
    d = np.load(path)
    K, depth = d["K"], d["depth_m"]
    h, w = depth.shape
    intr = CameraIntrinsics(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], width=w, height=h)
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
    cam = CameraFrame(camera_id="side", status=CameraStatus.AVAILABLE, timestamp=0.0, rgb=d["rgb"],
                      rgb_intrinsics=intr, depth_m=depth, depth_intrinsics=intr, validity_mask=valid,
                      T_base_camera=d["T_base_camera"])
    return Observation(observation_id="o", timestamp=0.0, cameras={"side": cam}, robot=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("obs_dir")
    ap.add_argument("truth")
    ap.add_argument("--field", default="top_centre_xy_m", help="the table field the agent takes as the centre")
    ap.add_argument("--detail", default=None, help="print every row of this object kind")
    a = ap.parse_args()
    truth = collections.defaultdict(list)
    for r in json.load(open(a.truth)):
        truth[f"{r['run']}__{r['episode']}"].append(r)
    stats = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.obs_dir, "*.npz"))):
        key = os.path.basename(f)[:-4]
        obs = load_obs(f)
        table = scene_objects(obs, estimate_table_z(obs))
        for g in truth[key]:
            c, half = np.array(g["bbox_centre"][:2]), np.array(g["size"][:2]) / 2 + 0.015
            on = []
            for e in table:  # entries whose own middle lies on the object's footprint
                mid = (np.array(e["bounds_min_m"][:2]) + np.array(e["bounds_max_m"][:2])) / 2
                if np.all(np.abs(mid - c) < half):
                    on.append(e)
            kind = re.sub(r"_\d+$", "", g["object"])
            errs = [float(np.linalg.norm(np.array(e.get(a.field) or e["top_centre_xy_m"]) - c)) for e in on]
            stats[kind].append((len(on), min(errs) if errs else None, max(errs) if errs else None))
            if a.detail == kind:
                print(key, len(on), [round(100 * x, 1) for x in errs],
                      [(e["id"], e.get(a.field), e.get("round_diameter_m")) for e in on])
    print(f"{'object':30s}   n  seen  entries/object | centre error cm: best entry median, p90 | worst entry median")
    tot = []
    for kind, v in sorted(stats.items()):
        seen = [x for x in v if x[0]]
        if not seen:
            print(f"{kind:30s} {len(v):3d}     0")
            continue
        best = np.array([x[1] for x in seen]) * 100
        worst = np.array([x[2] for x in seen]) * 100
        tot += list(worst)
        print(f"{kind:30s} {len(v):3d} {len(seen):5d} {np.mean([x[0] for x in seen]):8.2f}        | "
              f"{np.median(best):5.1f} {np.percentile(best, 90):5.1f} | {np.median(worst):5.1f}")
    tot = np.array(tot)
    print(f"all seen objects: worst-entry error median {np.median(tot):.1f} cm, p90 {np.percentile(tot, 90):.1f} cm, "
          f"over 2 cm: {100 * np.mean(tot > 2):.0f}%")


if __name__ == "__main__":
    main()
