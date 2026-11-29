# SPAR — Sparse Planning for Agentic Robotics

SPAR is a robot manipulation agent with no VLA action head, no task demonstrations and no task-specific training.
A vision-language model decides what to do; every metric number it uses is measured from RGB-D, never guessed from
pixels; and it acts through a sparse program of waypoints, a few model calls per episode instead of one per step.

The repository holds two agents built on the same perception, control and robot interface:

| agent | scope | status |
|---|---|---|
| **Open agent** (`spar.open`, version 9.1) | any tabletop task stated in language: pick and place, drawers, doors, knobs, pushing, multi-step tasks | current main method, evaluated on LIBERO and LIBERO-PRO |
| **Pick-and-place agent** (`spar.agent`) | pick and place with a fixed skill contract | frozen (`method-v2-frozen`); the one that runs on the real robot |

## Open agent

There is no task-specific skill. The framework gives the model three things and leaves the rest to its reasoning:

```
instruction + side RGB-D
   │
   ▼  round (up to 3)
 free perception     the image with every free-standing object numbered, and a table of their measured 3D geometry
                     (position, size, orientation; round objects centred on their axis) in the robot base frame
 perception on request   the model marks pixels on anything else (a handle, a knob, a spot on a surface) and gets
                     the measured position, surface normal and local shape of each
 triage + knowledge  the model names what the task involves and gets the matching short notes
                     (src/spar/open/knowledge: articulated parts, containers, pushing, grip security, ...)
 waypoint program    written by the model from those numbers: how many waypoints, where, gripper orientation,
                     open/close, and a contract per waypoint: required precision, what to do if blocked,
                     must-hold (abort if the grip is lost), until-blocked (run to the end stop and report travel)
 execute             closed-loop control; the log records what each waypoint reached, resistance, finger gap
   │
   ▼  next round sees the scene before and after, the log and a new object table,
      and either declares the task done (after measuring, not from the image) or tries again
```

The method never sees benchmark success, simulator state or object identities: `spar` cannot import `spar_bench`
(enforced by `tests/benchmark_isolation`).

### Results (open agent, Claude Opus via the Claude Code CLI, zero demonstrations)

| benchmark | version | episodes | success |
|---|---|---|---|
| LIBERO, four suites, standard protocol (50 trials per task) | v9.1 | 2000 | **90.0%** (95% CI 88.6–91.2): Spatial 93.0, Object 96.2, Goal 84.2, Long 86.6 |
| same | v9 | 2000 | 89.7% (95% CI 88.3–91.0): Spatial 93.0, Object 96.2, Goal 83.8, Long 86.0 |
| LIBERO-PRO, position perturbation (Object / Spatial / Goal), 50 trials per task | v9 | 1500 | **78.5%**: 91.6 / 72.6 / 71.4 |
| LIBERO-PRO, task perturbation (Object / Spatial / Goal), 50 trials per task | v9 | 1500 | **87.9%**: 98.2 / 85.4 / 80.0 |
| LIBERO-PRO, the other 10 conditions, 10 trials per task | v9 | 1000 | 73.3% (per condition below) |
| LIBERO-plus, stratified subset (72 tasks per suite × perturbation category, 1 trial each) | v9 | 2016 | **77.4%** (1560/2016): Spatial 86.9, Object 91.7, Goal 70.2, Long 60.7 |

About 4 model calls per episode. Success follows the standard LIBERO protocol (the goal predicate held at some
control step within the suite's step budget); the stricter final-state reading is reported next to it in
`docs/results.md`, together with per-task numbers, the failure analysis and the comparison with published methods.
The LIBERO rows are the full standard protocol. Under the stricter final-state reading LIBERO is 86.2% (v9.1) /
85.9% (v9).

LIBERO-PRO (all 16 conditions, 4000 episodes, 3229 successes = 80.7%). The six position/task conditions on
Object, Spatial and Goal (the ones reported by CaP-X and Guava) use 50 trials per task, initial states 0–49:
2496/3000 = 83.2%. The other ten conditions use 10 trials per task (initial states 0–9):

| suite | language rewrite | object appearance | position | task |
|---|---|---|---|---|
| Object | 96 | 84 | 91.6 | 98.2 |
| Spatial | 88 | 89 | 72.6 | 85.4 |
| Goal | 79 | 74 | 71.4 | 80.0 |
| Long | 68 | 43 | 59 | 53 |

Success differs between initial states: on the six main conditions initial states 0–9 reach 89.2%, 10–19 84.0%,
20–29 80.0%, 30–39 83.3%, 40–49 79.5%.
Long-horizon tasks are the weak spot under every perturbation; language rewrites barely affect Object and Spatial.

Reasoning effort: LIBERO-PRO episodes run at effort medium. Paired reruns found no effect of the effort level
(LIBERO-plus, 474 identical episodes: medium 424 vs high 429 successes; LIBERO-PRO, 450: medium 366 vs high 365; the last 100 LIBERO-PRO episodes: medium 61 vs high 62).

LIBERO-plus: the subset is `benchmarks/splits/liberoplus_stratified_2016.json` (72 of the fork's tasks drawn from each
suite × perturbation cell, initial state 0); it is not the full 10,030-task benchmark, so the numbers are not directly
comparable with its leaderboard. By perturbation category: sensor noise 85.1, background textures 78.8, objects
layout 77.4, light 77.4, robot initial state 77.1, language 75.7, camera viewpoints 70.1. Camera viewpoints are the
weak spot. The camera model is not the cause: the pose is read from the simulator every step, and depth back-projection
matches ray casting to under 1 mm in the perturbed scenes. The failures are mostly wrong completion judgements from the
256×256 third-person image when the camera is pulled back or moved to the side (false "done" claims 12.5% vs 3.0% on
Object).

How the v9.1 number was obtained: v9.1 differs from v9 only in the body of one knowledge note (`pushing_sliding`:
check the room for the palm before pushing from a side; drag by a pinched rim when that side is crowded). The note's
id and description, which every episode sees in the knowledge catalog, are unchanged, so an episode that does not load
the note receives exactly the v9 input. The 65 LIBERO episodes that loaded it under v9 were all rerun with v9.1
(10 → 15 successes); the other 1935 keep their v9 results. The gain is within noise: on the task the note targets
(pushing the plate to the front of the stove) it went from 7/50 to 6/50, and the extra successes come from other
tasks with 1–5 episodes each.

Known weak spots: turning the stove knob, taking the bowl out of the top drawer, pushing the plate next to the
cabinet. Most failures are a first attempt that fails mechanically and a retry that runs out of the step budget.

### Ablation: sparse vs stepwise execution (2026-11-29)

Same model (Opus via the Claude Code CLI, effort medium), RGB-D input, waypoint format, IK, controller and control-step
budget; only the execution mode differs. **Sparse** (the method): the model writes the whole waypoint program, the
controller runs it to the end or to an abort, then the model is called again. **Stepwise**: after every waypoint the
scene is observed again and the model rewrites the remaining program from the current pose; only its first waypoint
runs. Between waypoints the arm stays where it is and the gripper and grip state carry over; both modes return to the
start pose and look again when a program ends or aborts. Both modes allow 3 planning rounds; stepwise calls inside a
round are not capped by it (a guard of 80 model calls per episode was never reached).

LIBERO-PRO position perturbation, `libero_spatial_swap` and `libero_goal_swap`, all 10 tasks × initial states 0–4,
the same 100 scenes for both modes (200 episodes).

| | sparse | stepwise |
|---|---|---|
| success | **67/100** (Spatial 31/50, Goal 36/50) | 65/100 (Spatial 30/50, Goal 35/50) |
| model calls per episode | 4.8 (median 4) | 10.5 (median 9, max 22) |
| model calls per planning round | 2.8 | 6.1 |
| time waiting for the model per episode | 145 s | 264 s |
| episode wall time | 218 s (median 163) | 350 s (median 261) |
| API-equivalent cost, 100 episodes | $94 | $203 |

Success is the same within noise (paired: 11 scenes only sparse solves, 9 only stepwise; exact McNemar p = 0.82).
Sparse needs fewer than half the model calls and about 62% of the wall time; the difference is almost all model
waiting (+119 s of the +132 s mean). The gap is larger on Goal (multi-step tasks: 12.1 vs 5.6 calls, 431 vs 258 s).

Caveat: the sparse result here (67/100) is below what v9 reached on the same 100 scenes in October (82/100) with the
same method code and prompt; the cause has not been investigated. The comparison between the two modes is unaffected
(run concurrently), but these absolute numbers should not be mixed with the October results.

Code: branch `exp/stepwise` (`open_agent.execution: sparse | stepwise`, `open_agent.max_model_calls`), configs
`configs/experiments/ablation_exec_{sparse,stepwise}.yaml`; runs in `outputs/runs/abl_exec_{sparse,stepwise}`.

## Install

```bash
pip install -e .                 # spar + spar_bench, and the `spar` command
bash scripts/setup_libero.sh     # clones official LIBERO into third_party/ and writes .libero/config.yaml
source scripts/libero_env.sh     # LIBERO python + CPU (Mesa EGL) rendering; sets $LIBERO_PY and PYTHONPATH
```
LIBERO needs its own Python 3.8 environment (robosuite 1.4.0, mujoco 2.3.7); see `docs/setup/README.md`.
The paths in `scripts/libero_env.sh`, `scripts/slurm/` and the `cli_path` of the configs are those of our cluster:
set them for your machine.

## Use

One episode, and a multi-suite evaluation (resumable, shardable, waits out model rate limits):

```bash
spar run  --config configs/experiments/libero_goal_open_claude_code.yaml --task-id 0 --init-state 0
spar eval --out outputs/runs/my_eval --init-states 0-49                    # the four LIBERO suites, tasks 0-9
spar eval --out outputs/runs/my_eval --shard 0/8 ...                       # one of 8 parallel jobs
spar eval-report --runs outputs/runs/my_eval --output outputs/report/my_eval
```
Inside the LIBERO environment, call the same commands as `$LIBERO_PY -m spar_bench.cli <command> ...`.
`scripts/slurm/eval_chain.sh <out> <shards> [eval args]` submits the shards as SLURM jobs and resubmits until
nothing is left.

Perturbation benchmarks use the same command with other suite names:

| benchmark | suites | needs |
|---|---|---|
| LIBERO-PRO: position, task, instruction | `libero_{object,goal,spatial,10}_{swap,task,lan}` | its bddl/init files in `third_party/LIBERO-PRO-data` |
| LIBERO-PRO: appearance | `libero_*_object` | its fork of `libero`: `source scripts/libero_pro_env.sh` |
| LIBERO-plus | `libero_*_plus`, with `--config configs/experiments/libero_plus_open_claude_code.yaml --init-states 0` and `--tasks all` or a subset file such as `benchmarks/splits/liberoplus_stratified_2016.json` | its fork, assets and env: `source scripts/libero_plus_env.sh` |

Failure analysis without the model: `scripts/analyze_results/replay_episode.py` replays recorded episodes
deterministically and explains every goal atom with the simulator's numbers;
`scripts/analyze_results/object_table_accuracy.py` scores the object table against ground truth on recorded scenes.

## Pick-and-place agent

```
plan (1 model call): objects, 2D point/box prompts, typed skill calls — never XYZ
attempt loop (up to 3): ground prompt → grasp pose / container opening; look with the wrist camera if the side view
is unreliable; relocate a blocking object; execute pick_place (2 key poses); verify in 3D; on failure re-observe and retry
```

```bash
spar run   --config configs/experiments/libero_object_claude_code.yaml --task-id 0 --init-state 0
spar suite --manifest benchmarks/splits/dev_libero_object.json --config configs/experiments/libero_object_claude_code.yaml \
           --out outputs/runs/dev
```
```python
from spar import SparAgent, SparConfig
agent = SparAgent(SparConfig.from_yaml("configs/experiments/libero_object_claude_code.yaml"), robot)
trace = agent.run("pick up the ketchup and place it in the basket")
```
`robot` is any `spar.backends.RobotBackend`: the LIBERO driver, or `XArmBackend` for a UFACTORY arm with RealSense
cameras. Held-out LIBERO-Object, LIBERO-PRO and LIBERO-plus results of this agent are in `docs/results.md`.

### Real robot (UFACTORY 850 + RealSense)

```bash
pip install -e ".[real]"
spar-real calibrate --config configs/experiments/uf850_claude_code.yaml --markerless   # camera poses; nothing moves
spar-real run       --config configs/experiments/uf850_claude_code.yaml "put the corn in the bowl" --dry-run
spar-real run       --config configs/experiments/uf850_claude_code.yaml "put the corn in the bowl"
```
Setup, calibration method and safety behaviour: `docs/setup/real_robot.md`. Quantitative real-robot results are not
recorded in this repository yet.

## Experiment configs

| config | agent | planner | purpose |
|---|---|---|---|
| `libero_open_claude_code.yaml` | open | Claude via the local Claude Code CLI | base config of `spar eval` (suite and step budget filled in per suite) |
| `libero_plus_open_claude_code.yaml` | open | same | LIBERO-plus |
| `libero_object_claude_code.yaml` | pick-and-place | Claude Code CLI | no API key needed |
| `libero_object_claude_api.yaml` | pick-and-place | Anthropic API | with `ANTHROPIC_API_KEY` |
| `libero_object_annotations.yaml` | pick-and-place | rule (regex) + annotation file | ablation: perception and control without planner errors |
| `libero_object_oracle.yaml` | pick-and-place | rule + simulator masks | **oracle** ablation; never a main result |
| `uf850_claude_code.yaml` | pick-and-place | Claude Code CLI | real robot |

Unknown config keys are errors. Credentials come from the environment, never from config files.

## Package layout

| path | contents |
|---|---|
| `src/spar/open` | open agent: `agent.py` (rounds), `measure.py` (object table, point measurement), `program.py` (waypoint programs and their contracts), `knowledge/` (short notes retrieved by triage) |
| `src/spar/agent` | pick-and-place agent (`SparAgent`), target locators |
| `src/spar/planning` | model backends: Claude API, Claude Code CLI, any OpenAI-compatible server (vLLM); `RulePlanner` |
| `src/spar/perception` | geometric grounding, class-agnostic depth segmentation, active perception |
| `src/spar/skills` | `Skill` base class and registry: `pick_place`, `pick`, `place`, `look`, `go_home`, `move_to` |
| `src/spar/backends` | `RobotBackend` interface; drivers: LIBERO, UFACTORY xArm/850, RealSense |
| `src/spar_bench` | LIBERO environments (official, LIBERO-PRO, LIBERO-plus), evaluator, `spar eval`, reports, CLI |
| `src/spar_real` | real robot cell: hand-eye calibration, cell construction, runner, `spar-real` CLI |

## Tests

```bash
python -m pytest tests                                  # unit tests, no simulator
$LIBERO_PY -m pytest -m libero tests/integration        # end-to-end LIBERO episodes (about 45 s each on CPU)
```

## Docs

`docs/results.md` (all results, version by version, with caveats), `docs/architecture.md`, `docs/adding_a_skill.md`,
`docs/method/frames_and_units.md`, `docs/setup/`.
