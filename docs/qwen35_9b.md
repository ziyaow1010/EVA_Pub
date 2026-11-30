# Qwen3.5-9B as SPAR's planner

**In one line:** run SPAR's pick-and-place agent with the open Qwen3.5-9B, served locally by vLLM, as its planner,
and switch on three tiers of opt-in add-ons that make the 9B run reliably, execute whole plans and handle more
kinds of tasks. In our own evaluation the add-ons took the 9B from 30.3% to 54.0% success.

## What it is

SPAR's pick-and-place agent (`spar.agent.SparAgent`) asks a VLM for a plan (objects with 2D points and boxes,
typed skill calls) and measures everything metric from RGB-D. With a strong model this is enough. A 9B model makes
other mistakes: replies in the wrong JSON nesting, plans with more than one move, invented place ids for "to the left
of", grasp strategies that do not fit, and tasks the skill library has no skill for (drawers, knobs, doors).

This branch adds:

- `configs/experiments/qwen35_9b_tier{0,1,2}.yaml`: the 9B planner settings of our runs, one config per tier;
- `scripts/serve_qwen35_9b.sh`: the vLLM server settings of our runs;
- `src/spar/addons/`: the add-ons, selected by one config key (`addons:`). Every add-on is off unless selected;
  without an `addons` section SPAR behaves exactly as before (and the config hash of existing configs is unchanged).

The add-ons only use what SPAR itself may use: RGB-D, calibration, the robot's own state, the instruction and the
planner's answer. They never read simulator object state or benchmark success.

## Requirements

- SPAR and LIBERO installed as in the main README (`pip install -e .`, `scripts/setup_libero.sh`,
  `source scripts/libero_env.sh`). The planner talks to the model server over HTTP with the standard library, so it
  runs inside the LIBERO Python environment.
- A separate Python environment with vLLM (our runs used vLLM 0.31.0) and the weights of `Qwen/Qwen3.5-9B` from
  Hugging Face (we used revision `c2022362`).
- One GPU for the model server. The weights take about 19 GB; our runs gave vLLM 47% of a 48 GB GPU, which left
  room for the simulator on the same GPU.

## Serve the 9B with vLLM

```bash
scripts/serve_qwen35_9b.sh Qwen/Qwen3.5-9B 8000       # or a local weights directory; in the vLLM environment
export SPAR_VLM_URL=http://127.0.0.1:8000/v1           # where SPAR runs
```

The script runs `vllm serve` with `--served-model-name Qwen3.5-9B` (must match `agent.planner.model`), thinking off
(`--default-chat-template-kwargs '{"enable_thinking": false}'`), `--max-model-len 16384`,
`--limit-mm-per-prompt '{"image": 4}'` and `VLLM_USE_FLASHINFER_SAMPLER=0`. `GPU_MEM`, `HOST`, `VLLM` and
`VLLM_EXTRA_ARGS` override its defaults (see the script's header).

Planner settings shared by the three configs: `kind: openai_compat`, `coord_space: norm1000` (the Qwen-VL family
answers on a 0-1000 grid), `temperature: 0.0`, `max_tokens: 8192`, `timeout_s: 600`, `view_px: 1024`, and
`structured_output: false`: vLLM's schema-constrained decoding pads the finished JSON with whitespace up to
`max_tokens` (measured: 8192 tokens, 190 s, truncated), while unconstrained replies stop by themselves after about
2500 tokens (about 60 s); the schema is then given in the prompt.

## The three tiers

Each tier includes the lower ones. Select a tier, or name add-ons explicitly (e.g. for an ablation); the add-ons
are always installed in the order of the tables below:

```yaml
addons:
  tier: 2
# or
addons:
  features: [json_repair, json_retry, compact_plan, multi_step, relative_placement]
```

### Tier 0: run the 9B reliably

| add-on | what it fixes |
|---|---|
| `json_repair` | the 9B sometimes writes a complete plan inside a copy of the schema's shape (`{"type": "object", "properties": {...}}`) or with a misplaced brace that pushes every later key into `task_understanding`; each missing required key is lifted from the first nested object that has it |
| `json_retry` | when a reply is still not one complete JSON object (e.g. it stopped mid-JSON), the request is sent once more with the requirement restated |
| `compact_plan` | the plan is asked for without written reasoning: no `task_understanding`, `rationale`, `grasp_reason`, `approach_reason`, `relation_constraints` or `termination` fields, and short descriptions of only the objects that matter (the ones the instruction names, their look-alikes and the destination). About a quarter of the output tokens; shorter replies are also less often cut off mid-JSON. Applied to the prompt and schema as finally sent, after the add-ons that extend them, as in our runs |

Execution is SPAR's own: in simulation only the first call of a plan is executed.

### Tier 1: execute the whole plan and recover

| add-on | what it fixes |
|---|---|
| `multi_step` | SPAR executes only the first call of a plan in simulation, so two-step tasks ("put both ... in the basket") cannot succeed; now every call is executed in order, each grounded in a fresh observation |
| `numbered_selection` | the 9B can point at the wrong one of two look-alike objects; the objects above the table are segmented from depth and numbered on its view, it answers which number to pick, and if that differs from where it pointed it points again on a view with that object circled (the new point is used only if it lies on that object) |
| `relative_placement` | "put X to the left of / right of / in front of / behind Y": SPAR only places inside or on top, so the 9B invented place ids such as `left_of_plate` and the plan was rejected; the prompt and schema now offer these placements, invented ids are normalised, and the object is set down on the first free table spot beside the reference |
| `grasp_fallback` | when the planned grasp strategy (centre or rim) finds no collision-free or reachable grasp, the other one is tried before the episode ends as "unsupported" |

### Tier 2: more skills

| add-on | what it fixes |
|---|---|
| `container_center` | the middle of a bowl's visible points lies toward its far inner wall; the drop point is the centre of the fitted rim circle when the rim is a clean ring of bowl size |
| `compartments` | "the front / back / left / right compartment of the caddy": the place point moves into that compartment, the held object's long side is aligned with the container, and it is lowered into the compartment before release |
| `elevated_object_grasp` | an object standing on another object (a bowl on a microwave) is segmented above its local support, not above the table |
| `relation_reference` | the reference of "to the right of the plate" is the plate, not the microwave the bowl stands on |
| `drawer_place` | placing into an open drawer: its cavity (floor and walls) is found from depth inside the 9B's box |
| `close_drawer` | a `close_drawer` skill (push the open drawer shut), appended for "... and close it"; a close the instruction did not ask for is dropped |
| `look_fix` | after a look with the wrist camera: a pick grounding that became too old is grounded again, and a wrong support height measured in the wrist view is replaced by the side view's |
| `wrist_reject` | a wrist-camera grounding that saw less than half of the object is ignored |
| `descend_tolerance` | a grasp descent that stops within 2 cm of its target (fingers on the table) counts as reached instead of "unreachable" |
| `high_place` | "on top of" a tall support (a cabinet) is the centre of its top surface |
| `articulated_skills` | `turn_on` / `turn_off` (rotary knob, checked by the appliance's indicator), `open_drawer` / `close_drawer` by the handle, `open_door` / `close_door` (hinged doors) |
| `low_object_pick` | a pick point on a part level with the support (inside a frying pan): the object's box selects its depth region |
| `handle_grasp` | a wide, low object with a long narrow end (a pan) is lifted by its handle |

A plan that combines a drawer close or an articulated skill with other calls runs every call for that episode, and
`numbered_selection` is skipped for those calls.

## Run an evaluation

In the shell that runs SPAR (LIBERO environment, `SPAR_VLM_URL` set):

```bash
# one episode
$LIBERO_PY -m spar_bench.cli run --config configs/experiments/qwen35_9b_tier2.yaml --task-id 0 --init-state 0
# LIBERO, four suites (standard step budgets), resumable and shardable
$LIBERO_PY -m spar_bench.cli eval --config configs/experiments/qwen35_9b_tier2.yaml --out outputs/runs/qwen9b_tier2 \
    --suites libero_spatial,libero_object,libero_goal,libero_10 --init-states 0-9
# LIBERO-PRO perturbations (data in third_party/LIBERO-PRO-data), e.g. position swaps
$LIBERO_PY -m spar_bench.cli eval --config configs/experiments/qwen35_9b_tier2.yaml --out outputs/runs/qwen9b_tier2_pro \
    --suites libero_object_swap,libero_spatial_swap,libero_goal_swap --init-states 0-9
# LIBERO-plus (source scripts/libero_plus_env.sh first)
$LIBERO_PY -m spar_bench.cli eval --config configs/experiments/qwen35_9b_tier2.yaml --out outputs/runs/qwen9b_tier2_plus \
    --suites libero_object_plus --init-states 0 --tasks benchmarks/splits/liberoplus_stratified_2016.json
$LIBERO_PY -m spar_bench.cli eval-report --runs outputs/runs/qwen9b_tier2 --output outputs/report/qwen9b_tier2
```

Use `qwen35_9b_tier0.yaml` or `qwen35_9b_tier1.yaml` for the other tiers. `spar check-config --config <file>`
prints the resolved settings, including the `addons` selection. `spar eval` runs the pick-and-place agent whenever
the config does not enable the open agent (the tier configs do not). From Python:

```python
from spar import SparAgent, SparConfig
agent = SparAgent(SparConfig.from_yaml("configs/experiments/qwen35_9b_tier2.yaml"), robot)  # installs tier 2
trace = agent.run("put the black bowl in the top drawer and close it")
```

To match the depth input of our measured runs, switch the LIBERO backend to stereo depth as described in
`fair_depth/README.md`.

## Measured effect

Measured in our own evaluation harness, not through `spar_bench`: 620 held-out episodes from LIBERO-90, LIBERO-Plus
and LIBERO-PRO, stereo depth instead of the simulator's depth, the 9B alone (no other model), temperature 0.

| setting | all (620 episodes) | LIBERO-90 | LIBERO-Plus | LIBERO-PRO |
|---|---|---|---|---|
| tier 0 | 30.3% | 22.2% | 32.1% | 36.2% |
| tier 2 | **54.0%** | 66.7% | 47.5% | 51.2% |

Two-step tasks went from 0% to 26%. Tier 1 was not measured on its own.

Feature-level diagnostics, on a small development set:

- relative placement removed the plan failure ("unknown object id") of 30 of 70 episodes;
- the grasp fallback addresses the 18 of 70 episodes that had ended "unsupported" because the planned grasp strategy
  found no feasible grasp;
- the tier-2 skills raised 11 task types that had been failing from 7/55 to 41/55 successes.

The numbers come from our own harness and perception settings, which differ from SPAR's evaluation path in this
repository (episode start and step budget, depth source, segmentation of the point and box prompts); absolute
success rates through `spar eval` will differ. This branch was checked on CPU (the test suite, imports, loading the
tier configs through `spar_bench`'s config path, installing each tier on SPAR's classes, and runs of `SparAgent` with
a fake robot and a scripted model server), not re-run end to end in the simulator.

## Known limitations

- Directions follow LIBERO's own region definitions (its bddl "left region" of an object lies at -y): left = -y,
  right = +y, front = +x, behind = -x in the world (table) frame, rotated into the robot base frame with the
  backend's `T_base_world`. Check them against your frames on another cell.
- The tier-2 skills were built against LIBERO-style scenes (a desk caddy's compartments, cabinet drawers, a stove
  knob whose indicator lights up red-orange, microwave doors, frying pans). The knob skill reads the robot's wrist
  joint angle from the LIBERO backend when it is available, to choose a wrist orientation with room to turn.
- Instruction phrases are matched in English ("to the left of", "compartment", "close the drawer").
- `numbered_selection` sends its own request through the OpenAI-compatible planner; with another planner kind it
  records the failed request and keeps the plan.
- The add-ons apply to the pick-and-place agent only (a config with both `addons` and `open_agent.enabled` is
  rejected). They are installed process-wide when a `SparAgent` is constructed, so one process runs one selection
  at a time; constructing an agent from a config without `addons` removes them again.
- Thinking must be off on the server; with thinking on, replies are much longer and the token budget is not sized
  for it.
- `spar eval`'s suites are the four LIBERO suites and their LIBERO-PRO / LIBERO-plus variants; LIBERO-90 is not one
  of them.

## File map

| path | contents |
|---|---|
| `configs/experiments/qwen35_9b_tier0.yaml`, `..._tier1.yaml`, `..._tier2.yaml` | the 9B planner settings and `addons: {tier: N}` |
| `scripts/serve_qwen35_9b.sh` | vLLM server for the 9B |
| `src/spar/addons/__init__.py` | registry of add-ons and tiers, `configure` / `uninstall`, per-episode switches |
| `src/spar/addons/numbered_marks.py` | `numbered_selection` |
| `src/spar/addons/relative_placement.py` | `relative_placement` |
| `src/spar/addons/grasp_fallback.py` | `grasp_fallback` |
| `src/spar/addons/more_skills.py` | `container_center`, `compartments`, `elevated_object_grasp`, `relation_reference`, `drawer_place`, `close_drawer`, `look_fix`, `wrist_reject`, `descend_tolerance`, `high_place` |
| `src/spar/addons/articulated.py` | `articulated_skills`, `low_object_pick`, `handle_grasp` |
| `src/spar/planning/openai_compat.py` | the planner switches behind `json_repair` and `json_retry` (off by default) |
| `src/spar/planning/vlm.py` | the planner switch behind `compact_plan` (off by default) |
| `src/spar/agent/core.py` | applies the config's selection; the `multi_step` and `numbered_selection` hooks |
| `src/spar/config.py` | the `addons` config key (validated, left out of the hash when empty) |
| `tests/addons/` | CPU tests: JSON repair and retry, the compact plan request, installation of each tier, end-to-end runs on a synthetic scene |

Run the tests with `python -m pytest tests/addons` (no simulator, GPU or model server needed).
