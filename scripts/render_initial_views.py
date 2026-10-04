"""Render a high-resolution side-camera RGB of each scene's initial state (no robot motion) for offline
identification studies. Saves <out>/<suite>_t<task>_i<init>.png.

    $LIBERO_PY scripts/render_initial_views.py --tasks 0-9 --inits 0-2 --size 1024 --out outputs/hires_views
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spar_bench.libero import LiberoTaskSpec, make_libero_environment  # noqa: E402


def rng(s):
    a, b = s.split("-") if "-" in s else (s, s)
    return range(int(a), int(b) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--tasks", default="0-9")
    ap.add_argument("--inits", default="0-2")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--out", default="outputs/hires_views")
    a = ap.parse_args()
    from PIL import Image
    os.makedirs(a.out, exist_ok=True)
    for t in rng(a.tasks):
        sim = None
        for i in rng(a.inits):
            spec = LiberoTaskSpec(a.suite, t, i)
            if sim is None:
                sim, robot, _, _ = make_libero_environment(spec, False)
            sim.spec = spec
            sim.reset(i)
            m = sim.sim.model
            print("offscreen buffer", m.vis.global_.offwidth, m.vis.global_.offheight, flush=True)
            img = sim.sim.render(camera_name=spec.camera, width=a.size, height=a.size, depth=False)
            img = np.ascontiguousarray(img[::-1])
            path = os.path.join(a.out, f"{a.suite}_t{t:02d}_i{i:03d}.png")
            Image.fromarray(img).save(path)
            print("saved", path, img.shape, flush=True)
        if sim is not None:
            sim.env.close()


if __name__ == "__main__":
    main()
