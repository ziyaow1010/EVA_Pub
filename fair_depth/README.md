# fair_depth: stereo depth instead of the simulator's perfect depth

**In one line:** render a second, virtual RGB camera next to each existing camera, and compute depth from the stereo pair with an off-the-shelf model, FoundationStereo (no fine-tuning). This replaces the simulator depth buffer. On SPAR it matches perfect depth in success rate, at about 0.2 s per depth map.

## Why

SPAR's LIBERO backend currently reads the simulator depth buffer, which is noise-free, hole-free depth:

- `src/spar/backends/libero.py:79`: `depth = get_real_depth_map(sim, o[f"{cam}_depth"])...`
- `src/spar_bench/libero/env.py:103`: the environment is built with `camera_depths=True`.

A real robot has no such depth. On public leaderboards (LIBERO, LIBERO-Plus, LIBERO-PRO), reading the depth buffer counts as privileged simulator information, the same as reading object poses or the simulator's segmentation. Results that use it are not comparable with methods that only see camera images, and reviewers will flag it.

## Files

| File | What it is |
|---|---|
| `fair_depth.py` | All the code, in one file and three replaceable parts:<br>(1) **sensor**: `render_stereo_pair` renders the left and right RGB images;<br>(2) **model**: `FoundationStereoDepth` (same process) or `RemoteStereoDepth` (separate process) turns them into depth;<br>(3) **optional post-processing**: `backproject` and `remove_outliers`.<br>`sim_depth` returns the perfect depth, **for measuring error only, never as an input of the method**. |
| `example_libero.py` | Use case. Builds one LIBERO task, computes fair depth for the side and wrist cameras, compares it with perfect depth, times it, and shows the drop-in replacement. |
| `server.py` | Optional. Runs the stereo model in its own process or Python environment, for when its dependencies clash with the simulator's. |
| `requirements.txt` | Packages for the stereo model. The simulator side needs only numpy, scipy and the usual LIBERO install. |

## Setup and check

```bash
git clone https://github.com/NVlabs/FoundationStereo
# Download the ViT-L checkpoint 23-51-11 as described in its README into
#   FoundationStereo/pretrained_models/23-51-11/  (model_best_bp2.pth + cfg.yaml)
pip install -r fair_depth/requirements.txt      # the first run downloads DINOv2 through torch hub (needs internet)
export FOUNDATION_STEREO_REPO=/path/to/FoundationStereo

cd fair_depth
python example_libero.py --suite libero_goal --task 0             # model in the same process
# or, with the model in another environment:
CUDA_VISIBLE_DEVICES=0 python server.py 8931 8                    # in the environment from requirements.txt
python example_libero.py --remote http://127.0.0.1:8931           # in the LIBERO environment
```

Our output on 2026-11-29 (libero_goal task 0, 60 no-op steps first so that objects settle):

```
agentview            baseline 50 mm | error 0.72 cm mean, 0.09 cm median, 0.25 cm away from edges | valid 94.1%
robot0_eye_in_hand   baseline 18 mm | error 0.09 cm mean, 0.03 cm median, 0.07 cm away from edges | valid 93.0%
                     point cloud: 246745 points, 766 isolated points removed
```

## Switching SPAR to fair depth

**1. In `src/spar/backends/libero.py`, `_camera_frame`, replace line 79:**

```python
import fair_depth as FD                      # make fair_depth/ importable (PYTHONPATH or move it under src/)
_STEREO = None

def _stereo():
    global _STEREO
    if _STEREO is None:
        _STEREO = FD.FoundationStereoDepth(iters=8)   # or FD.RemoteStereoDepth("http://127.0.0.1:8931")
    return _STEREO

# was: depth = get_real_depth_map(sim, o[f"{cam}_depth"])[::-1, :, 0].astype(np.float32)
left, right, K512, B = FD.render_stereo_pair(sim, cam, size=512)
d512 = _stereo()(left, right, K512, B)
idx = np.arange(n) * 512 // n
depth = d512[idx][:, idx]                    # same row order and pixel grid as `rgb` above; NaN = invalid
```

- `render_stereo_pair` returns images top row first, the same orientation as `rgb` after the existing `[::-1]`.
- Only `fx` and the baseline enter the depth, so SPAR's principal-point offset (`PP_OFFSET_PX`) is unaffected.
- The existing `valid = np.isfinite(depth) & ...` line already drops the NaN pixels.

**2. In `src/spar_bench/libero/env.py:103`, set `camera_depths=False`.** Any code that still reads the depth buffer then fails loudly instead of silently using perfect depth.

**3. Recommended: remove outliers before the collision check.** In `src/spar/perception/grounding.py:126`, after `scene_pts = ...`:

```python
scene_pts = FD.remove_outliers(scene_pts, radius_m=0.01, min_neighbors=4)
```

Stereo errors sit almost entirely on object edges ("flying pixels"). Without this step, those points block grasps in the collision check. Do **not** invalidate edge pixels in the image instead: in our tests that hurt every depth source.

**4. Re-run the baselines and the main results with fair depth**, so that every number in the paper uses the same setting.

## Effect

### Depth error against perfect depth

| Camera | Error | Notes |
|---|---|---|
| Side (`agentview`, 50 mm baseline) | about 1.2 cm over all pixels, about 0.5 cm in the workspace | 85% of the error is within one pixel of an object edge; inside objects it is about 0.25 cm |
| Wrist (18 mm baseline) | about 0.3 cm in the workspace | |

The leftmost ~15 pixel columns of the side view have no depth, because the right camera cannot see them. They come back as NaN.

### Success rate

Measured on SPAR with a Qwen3.5-9B planner and no VLA, on LIBERO-90:
- every episode starts with 60 no-op steps so objects settle;
- at most 400 steps per episode;
- all settings run on the same episodes, compared episode by episode (exact McNemar test).

| Depth source | New scenes of training tasks (280 episodes) | Held-out tasks (200 episodes) |
|---|---|---|
| Perfect depth | 170 (60.7%) | — |
| **Stereo (this package)** | **176 (62.9%)**, p = 0.46 vs. perfect depth | — |
| Perfect depth + outlier removal + SAM target masks | 195 (69.6%) | 155 (77.5%) |
| **Stereo + outlier removal + SAM target masks** | **186 (66.4%)**, p = 0.18 vs. the row above | **156 (78.0%)** |

- **Switching only the depth source does not change success in a measurable way** (within ±3 points, not significant). Expect the paper's numbers to stay about the same, or drop slightly.
- **The gains in the lower rows come from post-processing, not from stereo.** Outlier removal and SAM target masks help perfect depth just as much (170 → 195).
- **Outlier removal is included here** (`remove_outliers`). SAM masks are not: they replace SPAR's depth-based target segmentation and need a SAM service, so they are a separate change.
- **Where stereo still loses a few episodes:** tasks that need precise geometry, such as the moka pot, a book into a shelf slot, or objects into a drawer.

### Speed

| Mode | Time per depth map |
|---|---|
| Same process, 8 refinement iterations, 512 × 512, fp16 | 0.18 s |
| Through `server.py` (includes HTTP transfer) | 0.36–0.44 s |
| Same process, 32 iterations (the model's default) | 0.33 s, same error as 8 iterations |

- Measured on an RTX 6000 Ada shared with other jobs. GPU memory is about 3.7 GB (ViT-L).
- **How much slower an episode gets depends on how often depth is computed.** SPAR's `observe()` builds both cameras, so it costs about 0.36 s per call in the same process.
  - In our runs, depth was computed only when the planner asked for an observation. Episodes became 4–6 s longer, about 10–15%.
  - In a team protocol (VLM and VLA taking turns), the mean went from 30.9 s to 38.3 s per episode, about 24%.
- **Computing depth at every control step would be much slower** (400 steps × 0.36 s is over 2 minutes per episode). Compute it only when a decision needs it, or cache it per decision.

## Alternatives we tried and do not recommend

| Option | Result |
|---|---|
| Perfect depth with a depth-camera error model (RealSense D435 / D405 noise, flying pixels, holes) | −26 points: flying pixels blocked grasp planning. Even with outlier removal, 6–15 points below perfect depth |
| Monocular depth (Depth Anything V2, MoGe-2, UniDepth V2, Metric3D v2, Depth Pro) | 12–21 cm error, 2–14% success |
| Monocular depth + table-height calibration | 17% success |
| Invalidating depth-edge pixels in the image | Hurt every depth source; remove outliers in the point cloud instead |
| Wider baseline (5 → 12 cm), higher resolution (512 → 1024), left-right consistency check | Error did not drop, or dropped without any gain in success |

## What to state in the paper

- **Input:** "a stereo RGB pair". Each camera gets one extra virtual camera, with a 50 mm baseline for the side camera and 18 mm for the wrist camera, matching an Intel RealSense D435 / D405. This is one more sensor than a single RGB image; say so when comparing with RGB-only methods.
- **Model:** off-the-shelf FoundationStereo ViT-L (checkpoint 23-51-11), not fine-tuned on LIBERO data.
- **Simulator access:**
  - Allowed: camera calibration (intrinsics and extrinsics) and robot proprioception.
  - Not allowed inside the method: object poses, simulator segmentation, contacts and the success check. The success check may only score and end episodes.
- **License:** FoundationStereo is under the NVIDIA Source Code License, for non-commercial research use only.
