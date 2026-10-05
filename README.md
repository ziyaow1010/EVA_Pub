# SPAR — Sparse Planning for Agentic Robotics

SPAR is a robot manipulation agent with no VLA action head and no world-model video. A VLM plans the task once,
metric 3D grounding turns its 2D target prompts into poses from RGB-D, and reusable skills execute a sparse
contract (a few key poses) with closed-loop control. It uses zero task demonstrations.

```
instruction + side RGB-D
   │  plan (1 model call): objects, 2D point/box prompts, typed skill calls — never XYZ
   ▼
 attempt loop (up to 3)
   ground: prompt → depth-region mask → base-frame grasp pose / container opening
   look:   if the side view is unreliable (tall or occluded object), move the wrist camera above the target and re-ground
   relocate: if every grasp is blocked, move the blocking object to a free table spot
   execute: pick_place skill — 2 agent-level key poses; ~9 internal segments, all logged
   verify:  3D before/after check from the cameras → on failure: go home, re-observe, re-seed the target, retry
```

## Install

```bash
pip install -e .                 # spar + spar_bench, and the `spar` command
bash scripts/setup_libero.sh     # clones official LIBERO into third_party/ and writes .libero/config.yaml
source scripts/libero_env.sh     # LIBERO python + CPU (Mesa EGL) rendering; sets $LIBERO_PY and PYTHONPATH
```
LIBERO needs its own Python 3.8 environment (robosuite 1.4.0, mujoco 2.3.7); see `docs/setup/README.md`.

## Use

```bash
spar check-config --config configs/experiments/libero_object_claude_code.yaml
spar run    --config configs/experiments/libero_object_claude_code.yaml --task-id 0 --init-state 0
spar suite  --manifest benchmarks/splits/dev_libero_object.json --config configs/experiments/libero_object_claude_code.yaml \
            --out outputs/runs/dev                                                           # resumes if interrupted
spar report --runs outputs/runs/dev --output outputs/report
spar skills                                                                                  # skill contracts
```
Inside the LIBERO environment, call the same commands as `$LIBERO_PY -m spar_bench.cli <command> ...`.

From Python:
```python
from spar import SparAgent, SparConfig
agent = SparAgent(SparConfig.from_yaml("configs/experiments/libero_object_claude_code.yaml"), robot)
trace = agent.run("pick up the ketchup and place it in the basket")
trace["claimed_success"], trace["attempts"], trace["usage"]
```
`robot` is any `spar.backends.RobotBackend`: the LIBERO driver, or `XArmBackend` for a UFACTORY arm with RealSense
cameras.

## Real robot

```bash
pip install -e ".[real]"
spar-real calibrate --config configs/experiments/uf850_claude_code.yaml --markerless   # camera poses; nothing moves
spar-real run       --config configs/experiments/uf850_claude_code.yaml "put the corn in the bowl" --dry-run
spar-real run       --config configs/experiments/uf850_claude_code.yaml "put the corn in the bowl"
```
Setup, calibration method and safety behaviour: `docs/setup/real_robot.md`.

## Experiment configs

| config | planner | target prompts | purpose |
|---|---|---|---|
| `libero_object_claude_code.yaml` | Claude via the local Claude Code CLI | planner | main method, no API key needed |
| `libero_object_claude_api.yaml` | Claude via the Anthropic API | planner | main method with `ANTHROPIC_API_KEY` |
| `libero_object_annotations.yaml` | rule (regex) | annotation file | ablation: perception and control without planner errors |
| `libero_object_oracle.yaml` | rule (regex) | simulator masks | **oracle** ablation; never a main result |

Unknown config keys are errors. Credentials come from the environment, never from config files.

## Package layout

| path | contents |
|---|---|
| `src/spar/agent` | `SparAgent` (episode controller), target locators |
| `src/spar/planning` | shared prompt and plan schema (`VLMPlanner`); backends: Claude API, Claude Code CLI, any OpenAI-compatible server (vLLM); `RulePlanner` |
| `src/spar/perception` | geometric grounding, class-agnostic depth segmentation, active perception |
| `src/spar/skills` | `Skill` base class and registry: `pick_place`, `pick`, `place`, `look`, `go_home`, `move_to` |
| `src/spar/backends` | `RobotBackend` interface; drivers: LIBERO, UFACTORY xArm/850 (`xarm.py`), RealSense (`realsense.py`) |
| `src/spar_bench` | LIBERO environment, evaluator, oracle, runner, suite, report, CLI |
| `src/spar_real` | real robot cell: hand-eye calibration, cell construction, runner, `spar-real` CLI |

`spar` never imports `spar_bench`: success labels, simulator state and oracle masks are unreachable from the
method (enforced by `tests/benchmark_isolation`).

## Tests

```bash
python -m pytest tests                                  # unit tests, no simulator
$LIBERO_PY -m pytest -m libero tests/integration        # end-to-end LIBERO episodes (about 45 s each on CPU)
```

## Status

Validated on LIBERO-Object pick-and-place only. The real-robot path (UFACTORY 850) has been run end to end
without motion (perception, planning and skill compilation on live cameras); it has not yet executed a grasp. Skills for contact and articulated tasks (push, press, pull, rotate)
are not implemented; they will be added with the LIBERO-Goal tasks that need them. Results (held-out
LIBERO-Object, LIBERO-PRO, LIBERO-plus) and their caveats are in `docs/results.md`. Docs: `docs/architecture.md`, `docs/adding_a_skill.md`, `docs/method/frames_and_units.md`.
