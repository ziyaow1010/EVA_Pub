# SPAR — Sparse Planning for Agentic Robotics

A semantic agent, metric 3D grounding and sparse skill contracts, with no VLA action head and no world-model video.
The Python package is `robot_agent`.
This repository implements **P0/P1** of the project plan. The first runnable target is **LIBERO-Object**,
built on the official LIBERO code ([Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)) with robosuite 1.4.0 and mujoco 2.3.7.

## Pipeline (one episode)
```
observe() -> plan(instruction) -> ground(pick: grasp_pose, place: support_region)
          -> compile_contract() [2 key poses] -> execute pick_place skill -> verify() -> evaluator (LIBERO BDDL)
```
- The agent emits object queries + typed skill calls only; it never emits XYZ.
- Grounding: mask → registered depth → base-frame points → grasp pose / container opening, with quality features.
- The skill receives only `pick` and `place`; pre-grasp, descend, close, lift, transport, lower, release and retreat
  are skill-internal and logged as segments.
- The success label comes only from LIBERO's `check_success()` and is computed in the harness, never inside the method.

## Status of components
| component | v1 implementation | note |
|---|---|---|
| agent | `RuleBasedAgent` (regex) | = ablation A1. A VLM provider adapter is the next step (needs an API key) |
| segmentation | `LiberoOracleSegmenter` | **ORACLE** (simulator instance masks + object names). Ablation only |
| 3D grounding | `GeometricGrounder` | legal inputs only: RGB-D, intrinsics/extrinsics, robot kinematics |
| skill | `pick_place` (S0) | OSC_POSE closed-loop servo, empty-grasp check, 1 local retry |
| evaluator | `robot_eval.evaluate_libero` | LIBERO BDDL predicate |

Results produced with the oracle segmenter validate geometry → contract → execution only and are not main-method results.

## Setup
See `docs/setup/README.md`. In short:
```bash
source scripts/libero_env.sh        # conda env + EGL (Mesa llvmpipe on CPU nodes)
$LIBERO_PY -m robot_agent.run_episode --config configs/experiments/libero_object_pick_place.yaml --task-id 0 --init-state 0
$LIBERO_PY -m robot_agent.run_suite --manifest benchmarks/splits/dev_libero_object.json --out outputs/runs/dev
$LIBERO_PY -m robot_agent.analyze_results --runs outputs/runs/dev --output outputs/report
python3 -m pytest tests
```
Every Python command takes absolute or repo-relative paths. No step requires `cd`.
