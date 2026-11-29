"""Use case: replace the simulator depth in a LIBERO pipeline with fair stereo depth, and check it on one scene.

What it does:
  1. builds a LIBERO task with camera_depths=False (so the method cannot read the depth buffer by accident);
  2. renders a stereo pair for the side and the wrist camera and turns it into depth (fair_depth);
  3. compares it with the simulator's perfect depth (reference only) and reports error and seconds per call;
  4. shows the optional point-cloud clean-up (outlier removal) used before collision checks.

usage (model in the same process):
  FOUNDATION_STEREO_REPO=/path/to/FoundationStereo python example_libero.py --suite libero_goal --task 0
usage (model in its own environment, started with server.py):
  python example_libero.py --remote http://127.0.0.1:8931
"""
import argparse
import os
import time

import numpy as np

import fair_depth as FD

ap = argparse.ArgumentParser()
ap.add_argument("--suite", default="libero_goal")
ap.add_argument("--task", type=int, default=0)
ap.add_argument("--init", type=int, default=0, help="index of the benchmark's initial state")
ap.add_argument("--settle", type=int, default=60, help="no-op steps first, so objects have settled")
ap.add_argument("--size", type=int, default=512, help="render size given to the stereo model")
ap.add_argument("--remote", default="", help="URL of server.py; empty = load the model in this process")
ap.add_argument("--out", default="example_out")
args = ap.parse_args()

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()[args.suite]()
task = suite.get_task(args.task)
bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256, camera_depths=False)
env.seed(0)
env.reset()
obs = env.set_init_state(suite.get_task_init_states(args.task)[args.init])
for _ in range(args.settle):
    obs, *_ = env.step([0.0] * 6 + [-1.0])
sim = env.sim
print(f"task: {task.language}")

stereo = FD.RemoteStereoDepth(args.remote) if args.remote else FD.FoundationStereoDepth(iters=8)


def fair_depth_for(cam: str, out_size: int = 256) -> np.ndarray:
    """Drop-in for obs[f"{cam}_depth"]: z-depth in metres at the observation size, NaN = invalid.
    (LIBERO observations are bottom-up; flip the result with [::-1] if your code uses the raw obs orientation.)"""
    left, right, K, B = FD.render_stereo_pair(sim, cam, size=args.size)
    d = stereo(left, right, K, B)
    idx = (np.arange(out_size) * args.size // out_size)
    return d[idx][:, idx]                                             # nearest resample to the obs grid


os.makedirs(args.out, exist_ok=True)
for cam in ("agentview", "robot0_eye_in_hand"):
    before = sim.render(camera_name=cam, width=args.size, height=args.size, depth=False).copy()
    left, right, K, B = FD.render_stereo_pair(sim, cam, size=args.size)
    after = sim.render(camera_name=cam, width=args.size, height=args.size, depth=False)
    assert (before == after).all(), "rendering the right view changed the scene"

    stereo(left, right, K, B)                                         # warm-up (first call builds CUDA kernels)
    t0 = time.time()
    depth = stereo(left, right, K, B)
    sec = time.time() - t0
    ref = FD.sim_depth(sim, cam, size=args.size)                      # reference only
    err = FD.depth_error_cm(depth, ref)
    # error away from object edges: drop pixels next to a > 2 cm jump in the reference
    from scipy import ndimage
    edge = (ndimage.maximum_filter(ref, 3) - ndimage.minimum_filter(ref, 3)) > 0.02
    inner = FD.depth_error_cm(np.where(edge, np.nan, depth), np.where(edge, np.nan, ref))
    print(f"{cam:20s} baseline {B * 1000:.0f} mm | error {err['mae_cm']:.2f} cm mean, {err['median_cm']:.2f} cm median, "
          f"{inner['mae_cm']:.2f} cm away from edges | valid {err['valid_frac']:.1%} | {sec:.2f} s per depth map")
    np.savez_compressed(f"{args.out}/{cam}.npz", left=left, right=right, K=K, baseline_m=B, depth=depth, sim_depth=ref)

    if cam == "agentview":
        pts = FD.backproject(depth, K)
        kept = FD.remove_outliers(pts)
        print(f"{'':20s} point cloud: {len(pts)} points, {len(pts) - len(kept)} isolated points removed")

d256 = fair_depth_for("agentview")
print(f"drop-in depth at the observation size: {d256.shape}, {np.isfinite(d256).mean():.1%} valid")
env.close()
print(f"saved images and depth maps to {args.out}/")
