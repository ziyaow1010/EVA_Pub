# Real robot: UFACTORY 850 + RealSense

The agent is the same as in simulation. What changes is the backend (`spar.backends.xarm.XArmBackend`), the
cameras (`spar.backends.realsense`), and where the camera poses come from (`spar-real calibrate`).

## Cell (verified 2026-10-05)

- Arm: UFACTORY 850, firmware 2.7.1, at `192.168.1.230`, xArm Gripper. The controller's TCP offset is zero (it
  reports the flange); the backend converts to the fingertip TCP in software and changes nothing on the controller.
  The controller's reduced mode (100 mm/s, flange z >= 160 mm) stays in force.
- Cameras: two RealSense D435 on USB 3. `215222079781` is fixed across the table facing the robot ("side");
  `845112070404` is on the gripper's camera bracket ("wrist").
- Host: Jetson (Ubuntu 22.04, aarch64). PyPI's `pyrealsense2` for Python 3.12 needs glibc 2.38; use Python 3.10
  with `pyrealsense2==2.56.5.9235`. OpenCV 5 has no `calibrateHandEye`; the solver here does not need it.

```bash
python3.10 -m venv .venv && .venv/bin/pip install "pyrealsense2==2.56.5.9235" -e ".[real,dev]"
```

Cell description: `configs/real/uf850_lab.yaml` (arm address, camera serials, scene bounds). Robot geometry:
`configs/robot/uf850_xarm_gripper.yaml`. Experiment: `configs/experiments/uf850_claude_code.yaml`.

## Calibration

There is no ground-truth camera pose. Two ways to get it:

**Without a board (`spar-real calibrate --markerless`, nothing moves).** The wrist camera's pose on the flange is
the bracket's nominal one from the cell config. The side camera is located from what both cameras see of the same
table: its table plane fixes its height and two rotations; at least three objects under the wrist camera, matched
by their layout and aligned point to point, fix the rest (`spar_real/markerless.py`). As a check that does not
use those objects, it reports where the side camera sees the fingertips against where the arm says they are.
On this cell (2026-10-05): 4 objects matched, alignment rms 3.1 mm, fingertips within 1 mm horizontally and
6 mm vertically. Good for about a centimetre, which is enough because the grasp is confirmed by the wrist camera.

**With one printed sheet (`spar_real/handeye.py`), when millimetres matter:**

1. `spar-real board --out calibration/board.pdf`; print on A4 at 100% and check the 100 mm line with a ruler
   (if it is off, measure a marker and pass `--marker-mm`).
2. Lay the sheet flat on the table where the robot works, fully visible to the side camera.
3. Bring the wrist camera above it, looking down from 35-45 cm (hand-guide the arm or jog it in UFACTORY Studio).
4. `spar-real calibrate --config configs/experiments/uf850_claude_code.yaml`. It checks that both cameras see the
   sheet, asks once, then moves the wrist camera through about 15 poses around the sheet at 60 mm/s and returns.

It solves the wrist camera's pose on the flange (AX = XB, then reprojection refinement over all views), which
also gives the sheet's pose in the base frame; the side camera's pose follows from its own view of the same
sheet. For each camera it also measures the bias of the depth reading at the sheet (the backend subtracts it).
The result is `calibration/<name>.yaml`; the printed summary lists reprojection error, the depth biases, and the
table's height and tilt as seen through the result. Recalibrate whenever a camera or its bracket is touched.

**A calibration is kept while nothing has moved.** After either procedure a reference is recorded next to the
calibration file (`calibration/<name>.ref.npz`, `spar_real/reuse.py`). `spar-real calibrate` first compares the
cell with it, without moving: the fixed camera's table plane (tilt <= 1 deg, distance <= 5 mm) and depth image
(>= 85% of pixels within 2 cm, so objects moved on the table do not matter), where it sees the fingertips against
the arm's own pose (change <= 8 mm; catches the arm or the camera moved, including a turn about the vertical), and
the table height through the wrist camera (<= 8 mm). All pass: the calibration is kept. Anything fails or cannot
be checked (the gripper must be in the fixed camera's view, as at HOME): it calibrates. `--force` always
calibrates. On this cell (2026-10-30) repeated checks varied by at most 0.05 deg, 0.7 mm, 1.7 mm and 1.3 mm.

`spar-real check-calibration` compares the two cameras on the same scene without the solver (same corners
through both cameras; table plane); `--hover` moves the fingertips 5 cm above the sheet's centre for a look.
`spar-real snapshot` saves the current observation with a 10 cm base-frame grid drawn on the table.

## Running

```bash
spar-real status --config configs/experiments/uf850_claude_code.yaml
spar-real run    --config configs/experiments/uf850_claude_code.yaml "put the corn in the bowl" --dry-run
spar-real run    --config configs/experiments/uf850_claude_code.yaml "put the corn in the bowl" --step
```
`--dry-run` perceives, plans and compiles the skill command and moves nothing. Without it the arm is enabled; by
default the first arm move is shown and must be confirmed, `--step` asks before every move, `--yes` never asks.
Start with the gripper raised and out of the side camera's view of the objects: the start pose is "home".
Records go to `outputs/real/<timestamp>/` (same layout as benchmark episodes; there is no evaluator, only the
agent's own `claimed_success`).

## What differs from LIBERO

| | LIBERO | this cell |
|---|---|---|
| geometry image | 256x256, exact depth | 640x360 pooled from 1280x720 (5-frame median, 2x2 block median); about 2 mm depth noise at 0.9 m |
| planner image | 1024 px render | the 1280x720 colour frame of the same instant |
| camera poses | simulator model | hand-eye calibration; depth bias removed |
| robot in the depth image | present | gripper and everything outside `scene_bounds_m` marked invalid |
| clock | control steps | wall clock; `max_observation_age_s` is 300 s because the planner call sits between image and grasp |
| `servo_to` | OSC steps until within tolerance | one straight-line position move; step budgets are time (`control_period_s`) |
| wrist look | when the side view is doubtful | always (side view underestimates widths; wrist depth is cleaner) |

## Safety behaviour of the backend

- Nothing moves until `enable_motion()`; `--dry-run` never calls it.
- Targets outside `robot.workspace_bounds_m` are refused before any command is sent.
- Controller errors 21-25 and 35 (kinematics, self-collision check, joint/speed limits, planning, safety boundary)
  mean the pose is not reachable: cleared, reported to the skill as not reached.
- Any other controller error (e.g. 31, collision) latches a fault: all further motion is refused and the agent
  stops retrying, until a person has looked at the arm and restarted.
- Ctrl-C stops the arm (`set_state(4)`).

## Not yet measured on this cell

- Gripper occupancy in `configs/robot/uf850_xarm_gripper.yaml` (used for collision checks) is estimated from
  the product drawing.
- The fingertip height of the xArm Gripper changes with its opening (parallel linkage): measured 182 mm below the
  flange fully open, 192 mm fully closed (2026-11-03). The TCP is 190 mm, right for grasps, which happen near closed.
- Skill parameters (`configs/skills/pick_place_uf850.yaml`) are first values, not tuned.
