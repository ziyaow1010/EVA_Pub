"""fair_depth: metric depth for MuJoCo / robosuite / LIBERO without reading the simulator's depth buffer.

A real robot has no perfect depth. Here the depth comes from a stereo RGB pair: the existing camera (left) plus the same
camera shifted sideways by a fixed baseline (right), rendered by the simulator as an extra RGB sensor. An off-the-shelf
stereo model (FoundationStereo, NVlabs, CVPR 2025, no fine-tuning) turns the pair into disparity, and
depth = fx * baseline / disparity. Nothing else from the simulator is read.

Three pieces, each replaceable on its own:
  render_stereo_pair(sim, cam)       -> left RGB, right RGB, intrinsics K, baseline   (the "sensor")
  FoundationStereoDepth / RemoteStereoDepth
                                     -> depth (H, W) float32 metres, NaN = invalid    (the "model")
  backproject + remove_outliers      -> 3D points with flying pixels removed          (optional post-processing)
plus sim_depth(sim, cam) = the perfect depth, for measuring error only. Never give it to the method.

Numbers behind the defaults (8 refinement iterations, 512 px, baselines 50 / 18 mm) are in README.md.
"""
from __future__ import annotations

import io
import os
import sys
import time
from typing import Optional, Tuple

import numpy as np

# Baseline of the virtual right camera, per LIBERO camera name. 50 mm = Intel RealSense D435 (side camera),
# 18 mm = D405 (wrist camera). Wider (120 mm) did not lower the error in our tests.
BASELINE_M = {"agentview": 0.050, "robot0_eye_in_hand": 0.018}
DEFAULT_BASELINE_M = 0.050


# ------------------------------------------------------------------------------------------------ sensor (simulator)
def camera_intrinsics(sim, cam: str, size: int) -> np.ndarray:
    """Pinhole K (3, 3) of a square size x size render of a MuJoCo camera (same formula as robosuite)."""
    fovy = float(sim.model.cam_fovy[sim.model.camera_name2id(cam)])
    f = 0.5 * size / np.tan(np.deg2rad(fovy) / 2.0)
    return np.array([[f, 0.0, size / 2.0], [0.0, f, size / 2.0], [0.0, 0.0, 1.0]])


def render_stereo_pair(sim, cam: str, size: int = 512, baseline_m: Optional[float] = None, flip: bool = True
                       ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """RGB of `cam` (left) and of the same camera moved by +baseline along its own x (right) axis.

    Only the rendered camera position is moved for one render and put back afterwards; physics is not touched, so
    the episode is unchanged. flip=True returns images in the usual top-row-first order (MuJoCo renders bottom-up;
    LIBERO observations are bottom-up as well, flip them the same way if you mix the two).
    """
    B = float(BASELINE_M.get(cam, DEFAULT_BASELINE_M) if baseline_m is None else baseline_m)
    cid = sim.model.camera_name2id(cam)
    left = sim.render(camera_name=cam, width=size, height=size, depth=False)
    p0 = sim.data.cam_xpos[cid].copy()
    R = sim.data.cam_xmat[cid].reshape(3, 3)
    try:
        sim.data.cam_xpos[cid] = p0 + R[:, 0] * B          # camera x axis = image right
        right = sim.render(camera_name=cam, width=size, height=size, depth=False)
    finally:
        sim.data.cam_xpos[cid] = p0
    if flip:
        left, right = left[::-1], right[::-1]
    return np.ascontiguousarray(left), np.ascontiguousarray(right), camera_intrinsics(sim, cam, size), B


def sim_depth(sim, cam: str, size: int = 512, flip: bool = True) -> np.ndarray:
    """Perfect z-depth (metres) from the simulator depth buffer. REFERENCE ONLY: use it to measure the error of the
    fair depth, never as an input of the method."""
    from robosuite.utils.camera_utils import get_real_depth_map
    _, d = sim.render(camera_name=cam, width=size, height=size, depth=True)
    d = get_real_depth_map(sim, d)
    d = np.asarray(d, dtype=np.float32).reshape(size, size)
    return np.ascontiguousarray(d[::-1]) if flip else d


# ------------------------------------------------------------------------------------------------ model (stereo -> depth)
def disparity_to_depth(disp: np.ndarray, K: np.ndarray, baseline_m: float) -> np.ndarray:
    """z = fx * B / d. Pixels with d <= 0.05 or no match inside the right image (x - d < 0) become NaN."""
    h, w = disp.shape
    xx = np.arange(w)[None, :].repeat(h, 0)
    bad = (disp <= 0.05) | (xx - disp < 0)
    depth = (K[0, 0] * baseline_m / np.maximum(disp, 1e-6)).astype(np.float32)
    depth[bad] = np.nan
    return depth


class FoundationStereoDepth:
    """In-process FoundationStereo. Needs the NVlabs/FoundationStereo repo (its `core` package) and a checkpoint folder
    with model_best_bp2.pth + cfg.yaml. 23-51-11 = ViT-L (what we used); 11-33-40 = ViT-S (similar error, not faster
    in our tests). ~3.7 GB GPU memory for ViT-L in fp16."""

    def __init__(self, repo: Optional[str] = None, ckpt_dir: Optional[str] = None, iters: int = 8,
                 device: str = "cuda", fp16: bool = True):
        import torch
        from omegaconf import OmegaConf
        repo = repo or os.environ.get("FOUNDATION_STEREO_REPO")
        if not repo or not os.path.isdir(os.path.join(repo, "core")):
            raise FileNotFoundError("set FOUNDATION_STEREO_REPO to a clone of https://github.com/NVlabs/FoundationStereo")
        ckpt_dir = ckpt_dir or os.path.join(repo, "pretrained_models", "23-51-11")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from core.foundation_stereo import FoundationStereo
        from core.utils.utils import InputPadder
        cfg = OmegaConf.load(os.path.join(ckpt_dir, "cfg.yaml"))
        if "vit_size" not in cfg:
            cfg["vit_size"] = "vitl"
        cfg["valid_iters"], cfg["hiera"], cfg["scale"] = 32, 0, 1
        net = FoundationStereo(OmegaConf.create(cfg))
        net.load_state_dict(torch.load(os.path.join(ckpt_dir, "model_best_bp2.pth"), map_location="cpu",
                                       weights_only=False)["model"])
        self.net, self.torch, self.padder_cls = net.to(device).eval(), torch, InputPadder
        self.iters, self.device, self.fp16 = int(iters), device, fp16
        self.seconds, self.calls = 0.0, 0

    def __call__(self, left: np.ndarray, right: np.ndarray, K: np.ndarray, baseline_m: float) -> np.ndarray:
        torch = self.torch
        t0 = time.time()
        h, w = left.shape[:2]
        a = torch.as_tensor(np.ascontiguousarray(left)).to(self.device).float()[None].permute(0, 3, 1, 2)
        b = torch.as_tensor(np.ascontiguousarray(right)).to(self.device).float()[None].permute(0, 3, 1, 2)
        pad = self.padder_cls(a.shape, divis_by=32, force_square=False)
        a, b = pad.pad(a, b)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            disp = self.net.forward(a, b, iters=self.iters, test_mode=True)
        disp = pad.unpad(disp.float()).cpu().numpy().reshape(h, w)
        self.calls += 1
        self.seconds += time.time() - t0
        return disparity_to_depth(disp, np.asarray(K, np.float64), float(baseline_m))


class RemoteStereoDepth:
    """Same interface, model in another process (server.py). Use it when FoundationStereo's dependencies clash with
    your simulator environment (that is how we ran it)."""

    def __init__(self, url: str = "http://127.0.0.1:8931", timeout_s: float = 120.0):
        self.url, self.timeout_s = url.rstrip("/"), timeout_s
        self.seconds, self.calls = 0.0, 0

    def __call__(self, left: np.ndarray, right: np.ndarray, K: np.ndarray, baseline_m: float) -> np.ndarray:
        import urllib.request
        t0 = time.time()
        buf = io.BytesIO()
        np.savez(buf, left=left.astype(np.uint8), right=right.astype(np.uint8), K=np.asarray(K, np.float64),
                 baseline_m=np.float64(baseline_m))
        req = urllib.request.Request(f"{self.url}/depth", data=buf.getvalue(),
                                     headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            depth = np.load(io.BytesIO(r.read()))["depth"].astype(np.float32)
        self.calls += 1
        self.seconds += time.time() - t0
        return depth


# ------------------------------------------------------------------------------------------------ post-processing (optional)
def backproject(depth: np.ndarray, K: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """(N, 3) points in the camera optical frame (x right, y down, z forward) for valid pixels (inside mask)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w]
    ok = np.isfinite(depth) & (depth > 0)
    if mask is not None:
        ok &= mask.astype(bool)
    z = depth[ok]
    return np.stack([(u[ok] - K[0, 2]) * z / K[0, 0], (v[ok] - K[1, 2]) * z / K[1, 1], z], axis=1)


def remove_outliers(points: np.ndarray, radius_m: float = 0.01, min_neighbors: int = 4) -> np.ndarray:
    """Drop isolated points (fewer than min_neighbors other points within radius_m). Stereo errors sit almost all on
    object edges ("flying pixels"); in our tests this step, applied before collision checking, is what made stereo
    depth match perfect depth. Do NOT instead invalidate edge pixels in the image: that hurt every depth source."""
    if len(points) == 0:
        return points
    from scipy.spatial import cKDTree
    n = cKDTree(points).query_ball_point(points, r=radius_m, return_length=True)
    return points[n >= min_neighbors + 1]                # the count includes the point itself


def depth_error_cm(depth: np.ndarray, ref: np.ndarray, max_range_m: float = 3.0) -> dict:
    """Mean / median absolute error (cm) against the reference and the share of valid pixels."""
    ok = np.isfinite(ref) & (ref > 0) & (ref < max_range_m)
    v = ok & np.isfinite(depth)
    e = np.abs(depth[v] - ref[v]) * 100.0
    return {"mae_cm": float(e.mean()) if e.size else float("nan"), "median_cm": float(np.median(e)) if e.size else float("nan"),
            "valid_frac": float(v.sum() / max(ok.sum(), 1))}
