# Results

Last updated 2026-10-03. Success is always LIBERO's own BDDL goal predicate.

## Summary (2026-10-04)

All SPAR numbers: fully automatic agent, zero demonstrations, success = LIBERO BDDL predicate reached within
the standard 280-step budget for LIBERO-Object. Baselines are numbers reported by their authors.

| benchmark | SPAR (0 demos) | OpenVLA | π0 | π0.5 | OpenVLA-OFT |
|---|---|---|---|---|---|
| LIBERO-Object, standard | **99/100** (CI 94.6-99.8%) | 88.4 | 98.8 | 98.2 | 98.4 |
| LIBERO-PRO, Object, position perturbation | **45/50 = 90%** (CI 78.6-95.7%) | 0 | 0 | 17 | not reported |

| LIBERO-plus, Object, robot initial states | **85/100** (CI 76.7-90.7%) | 3.5* | 6.0* | - | 31.9* |

\* LIBERO-plus leaderboard "Robot" column, which is the average over all four suites (Spatial, Object, Goal,
Long); SPAR was run on the libero_object tasks only, so these are not like-for-like. Best leaderboard entry in
that column: UniVLA 46.2.

- Baselines are trained or fine-tuned on 50 demonstrations per task and evaluated on 500 trials; SPAR is evaluated
  on subsets (100 and 50 trials). The standard-suite rows are parity within the confidence interval. The
  position-perturbation row is the large difference; the baseline numbers there come from the LIBERO-PRO paper.
- The 'OpenVLA' column in the LIBERO-PRO row is the model the LIBERO-PRO paper calls OpenVLA (0.99 on the
  unperturbed suite); check which checkpoint it is before citing.
- An earlier version of this file reported 100/100 on the held-out test without a step budget. One episode
  needed 509 steps (object dropped twice, third attempt succeeded) and counts as a failure under the budget.

Speed (episodes that succeeded within budget):

| | LIBERO-Object held-out | LIBERO-PRO position |
|---|---|---|
| model calls per episode | 1.1 | 1.0 |
| model latency | 20.4 s mean, 18.7 s median | 18.6 s mean |
| robot motion (simulated) | 9.2 s, 184 control steps | 8.7 s, 174 control steps |
| end-to-end (model + robot) | 29.6 s mean, 27.7 s median | 27.3 s mean |
| model cost, API-equivalent | $10.22 for 100 episodes | $4.84 for 50 episodes |

Robot motion breakdown (held-out, single-attempt episodes): six motion segments 5.5 s at 20-25 cm/s, three
fixed gripper waits 2.25 s, settle and wrist look about 1.2 s. No VLA was timed under the same conditions, so
there is no speed comparison yet.

## LIBERO-PRO position perturbation (2026-10-04)

Tag `liberopro-swap-v1`. Suite `libero_object_swap` from the LIBERO-PRO dataset (the target object swaps its
initial region with another object), tasks in sorted file order x initial states 0-4. No tuning on this suite.

- 9 of 10 tasks: 5/5 each, all in one attempt. Ketchup: 0/5 within budget.
- Ketchup failures are not perception. After the swap the bottle stands 0.75 m in front of the base. Three
  episodes eventually succeeded after about 950 steps (outside the budget); two ran past the simulator horizon.
  The cause first written here (the grasp itself is beyond the arm's reach) was wrong; see "Far ketchup: cause and
  fix" below. The 45/50 was not re-run after the fix.
- Verifier v2 vs evaluator on the 48 recorded episodes: 33 agree, 15 unverified, 0 false.
- The step budget was not enforced during this run (it is now, `benchmark.libero.max_steps`); the budgeted
  numbers above are computed from the recorded step counts.

## LIBERO-plus robot initial states (2026-10-04)

Tag `liberoplus-robot-v1`. Run on LIBERO-plus's own environment code (`scripts/libero_plus_env.sh`), so the
perturbation is applied exactly as in its protocol: a Panda variant with a different initial joint configuration,
1 trial per task. 100 of the 398 libero_object 'Robot Initial States' tasks, 20 per difficulty level
(`benchmarks/splits/liberoplus_object_robot_init_v1.json`). The agent receives the task instruction without the
perturbation tags LIBERO-plus appends to it. No tuning on these tasks; 280-step budget enforced.

| difficulty | 1 | 2 | 3 | 4 | 5 | all |
|---|---|---|---|---|---|---|
| success | 19/20 | 20/20 | 17/20 | 17/20 | 12/20 | **85/100** |

- All 15 failures ran out of the step budget; planning was correct in all of them. 11 stalled in the descent to
  the grasp pose (`unreachable`), 2 dropped the object in transport, 2 had one very slow segment.
- Successful episodes: 1.0 model call, 18.5 s model latency, 9.2 s robot motion (184 steps), 27.7 s end to end.
  113 model calls and $10.26 (API-equivalent) for the 100 tasks.
- Verifier vs evaluator: 71 agree, 27 unverified, 2 false positives.
- Cause of the descent stalls: under investigation on tasks outside this sample
  (`benchmarks/splits/liberoplus_object_robot_init_dev.json`).

## SPAR on LIBERO-Object: held-out test (2026-10-03)

Frozen method: git tag `heldout-object-v1` (commit `26736b0`, config hash `803961773f2eeedb`), config
`libero_object_claude_code.yaml`: Claude (Claude Code CLI, model alias `opus`) plans once from a 1024 px view;
depth-region masks from its point/box prompts; wrist look on demand; up to 3 attempts; self-check off.
Episodes: tasks 0-9 x initial states 3-12 (`benchmarks/splits/heldout_object_v1.json`). None of these 100
scenes had been run or inspected before the freeze. Zero demonstrations.

| metric | value |
|---|---|
| success (LIBERO BDDL predicate), no step budget | 100/100 |
| success within the 280-step budget | **99/100** (Wilson 95% CI 94.6%-99.8%) |
| per-task | 10/10 on each of the 10 tasks |
| planner infrastructure failures | 0 |
| model calls per episode | 1.12 (112 calls; 100 plans + 12 re-plans) |
| model latency per episode | 20.8 s |
| model cost (API-equivalent, reported by the CLI) | $10.22 total, about $0.10 per episode |
| agent-level key poses per episode | 2 |
| robot motion per episode | 9.35 s simulated |
| wrist looks per episode | 0.82 |
| attempts | 89 episodes x 1, 10 x 2, 1 x 3 |

Caveats:
- This is 100 of the 500 trials of the standard protocol (10 of 50 initial states per task), on the easiest suite.
- The planner sees a 1024 px RGB of the side camera; the published VLAs use 224-256 px inputs.
- One real recovery: 1 episode dropped the object in transport and succeeded on a later attempt.
- **Known defect in the method's own verifier**: in all 10 episodes of the chocolate-pudding task the verifier
  claimed failure after a successful placement. It re-grounds the original 2D prompt pixel; once the box is gone
  that pixel shows the bottle that stood next to it. The retry re-planned, did not find the box on the table and
  stopped without acting, so the evaluator result was unaffected, but each cost one extra model call and the
  agent's own claim was wrong (verifier vs evaluator: 10 false negatives, 0 false positives, 90 unverified).
  Not fixed in this tag.
- Some records show `git_dirty: true` because an untracked watchdog script (`scripts/slurm/watch_quota.py`) was
  added while the jobs ran; no tracked file changed.

Comparison on LIBERO-Object (baselines as reported by their authors, 500 trials, trained on 50 demos per task):
OpenVLA 88.4, π0 98.8, OpenVLA-OFT 98.4, π0.5 98.2. SPAR: 99/100 within budget on a 100-trial subset with 0
demos. The interval overlaps those numbers, so this shows parity on this suite, not superiority.

## SPAR on LIBERO-Object: development split

30 scenes (10 tasks x initial states 0-2). **These scenes were used to find and fix failures, so the numbers are
optimistic and are not held-out results.** Initial states 3-12 were later used for the held-out test above.

| configuration | target prompts from | demos | success |
|---|---|---|---|
| `libero_object_oracle` | simulator instance masks (oracle ablation) | 0 | 30/30 |
| `libero_object_annotations` | points/boxes annotated by a Claude session | 0 | 29/30 |
| `libero_object_claude_code`, before the planner upgrade | planner (fully automatic) | 0 | 28/30 |

- 29/30: the one failure is a wrong manual annotation (t08 i0, a bottle was annotated as the pudding box).
- 28/30: both failures are the planner confusing the BBQ sauce and ketchup bottles. Geometry and execution did
  not fail in any of the 30 scenes. This run predates the 3x view upscaling, the task-understanding prompt and the
  discriminative self-check; those have not been run on the 30 scenes yet.
- Fully automatic cost per episode in that run: about 2 model calls, about 20 s of model latency, about $0.09;
  robot motion about 9 s of simulated time for about 170 control steps; 2 agent-level key poses.

## Published baselines (reported by the authors, not re-run by us)

Standard LIBERO protocol: 10 tasks x 50 trials per suite. All of these policies are trained or fine-tuned on
LIBERO demonstrations (50 per task). SPAR uses none.

| method | demos | Spatial | Object | Goal | Long | avg | source |
|---|---|---|---|---|---|---|---|
| OpenVLA (fine-tuned) | 50/task | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | OpenVLA-OFT paper abstract (avg); per-suite as cited in later papers |
| π0 (fine-tuned) | 50/task | 96.8 | 98.8 | 95.8 | 85.2 | 94.1 | as cited in 2026 VLA papers |
| OpenVLA-OFT | 50/task | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 | OpenVLA-OFT paper (avg confirmed in abstract) |
| π0.5 @ 30k (fine-tuned) | 50/task | 98.8 | 98.2 | 98.0 | 92.4 | 96.85 | openpi `examples/libero/README.md` |

Per-suite numbers for OpenVLA, π0 and OpenVLA-OFT come from a search summary of papers that cite them; they
should be checked against the original tables before they go into a paper.

## Robustness: LIBERO-PRO (reported by its authors)

LIBERO-Object suite, success under each perturbation:

| model | original | object | position | semantic | task | environment |
|---|---|---|---|---|---|---|
| OpenVLA | 0.99 | 0.98 | 0.00 | 0.98 | 0.00 | 0.00 |
| π0 | 0.98 | 0.94 | 0.00 | 0.90 | 0.00 | 0.29 |
| π0.5 | 0.98 | 0.98 | 0.17 | 0.96 | 0.01 | 0.73 |

Under position perturbation the other suites show the same collapse (OpenVLA and π0: 0.00 on Spatial, Goal and
LIBERO-10; π0.5: 0.20, 0.38, 0.08). This is the comparison where a geometry-based zero-shot method should differ
most; SPAR has not been run on LIBERO-PRO yet.

## What is not covered
- LIBERO-Spatial (bowl rim grasps): strategy implemented, first probe pending.
- LIBERO-Goal and LIBERO-Long: need skills for drawers, stove knobs and pushing; not implemented.
- No baseline has been re-run under our protocol; no real-robot results.

Sources:
- OpenVLA-OFT: https://arxiv.org/abs/2502.19645
- openpi LIBERO results: https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md
- LIBERO-PRO: https://arxiv.org/html/2510.03827v1
- Per-suite numbers as cited in: https://arxiv.org/pdf/2609.10915 , https://arxiv.org/pdf/2608.09771

## Target identification (offline, 30 development scenes, 2026-10-03)

`scripts/eval_identification.py`: does the planner point at the object the instruction names?

| planner view | plan correct | self-check switches |
|---|---|---|
| 256 px geometry image upscaled 3x | 16/21 (run stopped at 21) | 3: fixed 1, broke 2 |
| 1024 px view of the same camera | 30/30 | 0 |

Decision made on this development data, before any held-out run: the planner uses the 1024 px view and the
self-check is off in the main configuration. (The self-check code was removed afterwards; it was last present
at commit `da30c97`.)

## Verifier v2 (2026-10-04)

The verifier now compares 3D evidence before and after the skill (pick site emptied; container gained points)
instead of re-grounding a stale 2D prompt. Development scenes, annotation config (no model calls), 30 episodes:
success 29/30 as before; verifier vs evaluator: 21 agree, 8 unverified (flat boxes hidden behind the basket wall),
0 false negatives (v1: 10 on the pudding task), 1 false positive. The false positive is t08 i0, where the
annotation points at the wrong object: the verifier confirms that something was placed, not which object.

## Grasp pose independent of the start pose; approach direction (2026-10-04)

Grasp frames are now built from scene geometry and the robot's nominal tool orientation only; the planner
proposes `top_down` or `angled_toward_robot`, and geometry checks reach and collisions and may override it.
Validation without model calls (oracle or annotation targets), same scenes before and after:

| check | before (main, tilt fix) | after |
|---|---|---|
| LIBERO-plus robot-init development tasks | 39/40 | 39/40 |
| gable-top cartons (milk, orange juice), 20 states each | 40/40 | 40/40 |
| LIBERO-Object development scenes (annotation targets) | 28/30 | 29/30 |
| LIBERO-PRO swap, ketchup at the far edge, non-test states 10-19 | unreachable | 0/10 |

- No regression. The extra development success is a scene where the old code relocated a blocking object and ran
  out of steps; the remaining failure is the known wrong annotation (t08 i0).
- The tilted approach alone did not fix the far ketchup (0/10); the cause was elsewhere, see the next section.
- Not validated yet: the planner's own choice of approach with Claude (these runs used the geometric default), and
  the held-out and LIBERO-plus test sets have not been re-run on this code.

## Open model pilot: Qwen3-VL-8B-Thinking (2026-10-04)

Same pipeline, planner replaced by `Qwen/Qwen3-VL-8B-Thinking` served by vLLM 0.30 on one L40S
(`configs/experiments/libero_object_qwen3vl.yaml`, prompt unchanged from the Claude runs). The development run was
stopped after 13 of 30 scenes: **7/13**. This is a pilot, not a result to quote.

- Failures: 3 with a valid plan whose skill ran to the end but LIBERO's check failed (2 tomato sauce, where a red
  bottle was taken for the can; 1 alphabet soup, not inspected), 2 `status=ambiguous` (butter), 1 reply that
  used all 8192 tokens on reasoning (butter). No grounding or execution error was reported in any episode.
- The 7 successes each took one attempt. Planner latency 38-75 s per call at about 44 tokens/s (2200-2800 tokens).
- Serving notes: the FlashInfer sampler needs `nvcc` (off); schema-constrained decoding pads the finished JSON
  with whitespace until `max_tokens` (off; the reply is parsed from free text instead).

## Far ketchup: cause and fix (2026-10-04)

`scripts/calibrate/check_reach_libero.py` sends the arm to poses around the swapped ketchup (LIBERO-PRO swap task 5,
initial state 10, not a test state) and records what stops it.

- The grasp is reachable: vertical and 10-50 deg tilted grasps at the bottle (0.75 m from the base) all converge
  in under 25 steps with joint margins above 0.6 rad. A vertical grasp still converges at 0.80 m, with the elbow
  almost straight. A horizontal side grasp does not (joint 6 limit).
- The failure came from the wrist look. The bottle is tall, so the agent first moved the wrist camera 20 cm above
  it. That pose (wrist centre 0.80 m from the shoulder) straightens the arm, and the controller could not move it
  away again: the following pre-grasp segment used its 150 steps without the tool moving.
- LIBERO-PRO swaps the ketchup with the cream cheese. In the original suite that far position holds a flat box,
  which never triggers a wrist look, so the original tasks did not show the problem.
- Fix: the wrist look is skipped when its pose is beyond the comfortable reach in the robot config; the grasp
  then uses the side-view estimate.

| check (no model calls) | before | after |
|---|---|---|
| far ketchup, non-test states 10-19 | 0/10 | 10/10 (one attempt each, look skipped in all 10) |
| LIBERO-Object development scenes (annotation targets) | 29/30 | 29/30 (look skipped in 0) |
| LIBERO-plus robot-init development tasks (10) | 10/10 | 10/10 (look skipped in 0) |

## Method freeze v2 (2026-10-04)

The method is frozen at git tag `method-v2-frozen`: perception, grasp geometry, skills, planner prompt and all
configuration values. Later test results belong to this version; problems found in testing are recorded, not fixed,
until a new version is declared and re-tested.

Numbers measured before this freeze, on older code, and not re-run: LIBERO-Object held-out 99/100 (tag
`heldout-object-v1`), LIBERO-PRO position swap 45/50, LIBERO-plus robot initial states 85/100. Checks run on the
frozen code use simulator or annotation targets and no model calls (tables above); the planner's own choice of
approach direction has not been exercised with Claude.

## Open-vocabulary agent (spar.open): first trials (2026-10-04)

No task-specific skill: Claude marks the pixels it wants measured, receives their 3D geometry, and writes the waypoint
program itself (`configs/experiments/libero_goal_open_claude_code.yaml`, `libero_10_open_claude_code.yaml`). One
episode per task, so these are feasibility checks, not success rates. Success is LIBERO's own check within the
standard step budget (300 for Goal, 520 for LIBERO-10). The prompt contains general manipulation guidance only.

| suite | version | result | notes |
|---|---|---|---|
| LIBERO-Goal, 10 tasks, initial state 1 | v1 (arrival tolerance 10 mm) | 7/10 | failed: push the plate, turn on the stove, wine bottle on the rack |
| LIBERO-Goal, the 3 failed tasks again | v2 (tolerance 4 mm) | 2/3 | push the plate and turn on the stove now succeed; wine bottle on the rack fails again |
| LIBERO-10, 10 tasks, initial state 0 | v2 | 7/10 | failed: book into the caddy, mug on plate + pudding right of the plate, mug into the microwave + close it |

- LIBERO-10: three of the seven successes (the three two-object basket tasks) come from a batch that hit the Claude
  session limit; in those episodes the program had finished and LIBERO reported success, but the agent's own
  review call failed, so they have no claimed result. That batch is kept in `open_v2_long_quota_killed`.
- The agent's own verdict disagreed with LIBERO twice, both times claiming success: wine bottle on the rack (twice,
  also over the step budget) and mug on plate + pudding right of the plate.
- Failures that were not misjudged ran out of steps after a first attempt that half worked (book dropped next to
  the caddy; microwave door pushed only part of the way).
- Cost per episode with Claude Opus through the Claude Code CLI: 3-7 model calls, 0.33-2.55 USD, 1-15 min of model
  time. v1 changes made after reading the failures, none task-specific: segments stop when the tool makes no more
  progress; arrival tolerance 10 mm -> 4 mm (grasps were systematically a few millimetres high).

### Open agent v3 (same day): one step call per round, free object table, per-waypoint precision / abort / must-hold

One episode per task again; Goal on initial state 2, LIBERO-10 on initial state 1 (both new for the agent).

| run | result | calls per episode | cost per episode |
|---|---|---|---|
| v3, 5 Goal tasks (rack, push plate, stove, middle drawer, top drawer + bowl) | 2/5 | 4.6 | 0.85 USD |
| v3, 5 LIBERO-10 tasks (book, mug + pudding, microwave, stove + moka pot, bowl in bottom drawer) | 3/5 | 3.2 | 0.54 USD |
| v3b (reach check relaxed to the measured limit; "open/close" means to the end stop), the 3 failed Goal tasks | 1/3 | 6.3 | 1.18 USD |

- New successes: mug into the microwave and close it (1 round), wine bottle on the rack (laid along the slope),
  top drawer + bowl (v3b). Episodes that go well take 3 calls and 0.4-0.5 USD.
- Still failing on this initial state: open the middle drawer (the grip on the round handle bar slipped during the
  pull in three rounds; the same task succeeded on initial states 0 and 1 with v1) and push the plate (the plate
  lies next to the cabinet here; the palm hit the drawer handles in every attempt).
- Agent verdict vs LIBERO: three false claims of success in v3. Middle drawer pulled 12 cm (LIBERO wants it
  nearly fully open; addressed by the end-stop rule in v3b). Pudding "to the right of the plate": LIBERO's goal
  region is a fixed 10 cm square on the camera side of the plate, not image-right; the agent put it 13 cm to the
  image-right. Book in the "back compartment": not diagnosed. No rule was added for the last two: that would
  put benchmark-specific answers into the prompt.
- With one episode per task and different initial states per version, these numbers do not show whether v3 is
  better than v1; they show which mechanisms work and where the remaining failures are.

### Open agent v4-v6 (2026-10-04, evening): challenges, measured verdicts, triage + knowledge library

One episode per task, Claude Opus through the Claude Code CLI. Feasibility checks, not success rates.

- v4 adds a `challenges` field and finger-gap feedback (`finger_gap_on_arrival_m`, `lost_grip` abort); v5 lets the
  review round measure before `task_done` and adds a "before you declare done" rule; v6 replaces the single long
  prompt by a core prompt plus a knowledge library (`src/spar/open/knowledge/`, one file per topic): a triage call
  rates the task (simple / moderate / hard) and picks entries, the agent can ask for more by id, and entries are also
  added from the execution log (`blocked_moves` after an aborted program or a grip that closed on nothing).
- Full LIBERO-10, initial state 1, v6: **8/10** (tasks 0 1 2 3 4 6 7 8 succeed; 5 book and 9 microwave fail, both
  claimed as success). Mean 4.4 calls (one is the triage call), 0.80 USD-equivalent, 219 s per episode. On the five
  tasks shared with v3 (2 3 5 6 9) it is 3/5, as in v3: no measured gain there; the other five tasks are new.
- LIBERO-Goal initial state 2: middle drawer fails in v3 and v4 (agent set a 12 cm threshold, 14 cm are needed, and
  ignored "never stopped by resistance") and succeeds in v5 and v6; stove knob succeeded in v3/v5 and failed in v6
  (fingers landed on the knob's wider base, then the budget ran out).
- Causes of false success found: thresholds looser than the judge's (drawer 12 cm vs 14 cm; microwave door "within 5
  degrees" vs about 0.3 degrees), verdicts from the image, ignored log evidence. Not explained: book in the caddy's
  back compartment (the compartment is the right one and the book stands in it; the judge tests the object's
  reference point against a region box).
- Triage on LIBERO-10: all ten tasks were rated hard (they are multi-step by construction) and received the same
  four entries; the prompt was therefore not shorter than v5 there. Selection was tightened afterwards (at most 3,
  each tied to a nameable difficulty); not re-run.
- Sonnet (one episode): 5 calls, 1.34 vs 0.55 USD-equivalent for Opus on LIBERO-10 task 2: not cheaper.

### Open agent v7 and the evaluation protocol (2026-10-04, night)

- **Evaluation now follows the standard LIBERO protocol**: `success` = the goal predicate held at any control step within
  the budget (what published VLA numbers use); `success_final_state` = it still holds after the agent finished and
  the arm is back at its start pose (stricter); `first_success_step` is recorded. Results above this entry have only the
  final-state reading and are not directly comparable (they are stricter).
- Full LIBERO-10, initial state 1: **10/10 standard, 9/10 final state**. Task 5 (book into the caddy's back
  compartment) held at step 112 and was disturbed afterwards. `blocked_moves` was added from the execution log in 4
  episodes, all successful. Triage rated all ten tasks hard. One initial state per task, so no success rate.
- LIBERO-Goal, initial state 2, tasks 0-6: 5/7. Task 0 (middle drawer): the palm hit the plate on the way in, the plate
  was shoved, the top drawer was opened by mistake, step budget exhausted. Task 6 (cream cheese into the bowl): the
  box rested tilted on the rim with its bottom above the bowl floor and the agent still claimed success (its own
  measurements contradicted the claim). Tasks 7-9 were cut by the session limit and rerun separately.
- Claimed vs judged: an agent's claim that disagrees with the judge is only counted as an agent fault when its own
  evidence contradicts the claim; the judge's hidden definitions (reference points, thresholds) are not visible to a
  zero-demonstration agent.
- Goal tasks 7-9 rerun: stove, bowl on plate, wine bottle all succeed (standard). The bottle held at step 120 and was
  knocked off afterwards (final state fails; the agent had judged the task not done and kept moving). LIBERO-Goal
  initial state 2 in total: **8/10 standard, 7/10 final state**.
- After v7: dropped the benchmark-derived tolerances from `articulated_parts` and added one line to
  `container_placement` (tilted, or bottom above the container floor = not inside). Not re-run.

### eval_v1 (v7 + gripper-state fix) and eval_v8: multi-suite evaluation and failure analysis (2026-10-05)

`spar eval`, all four suites, standard step budgets, 0 demonstrations, Claude Code agent (`opus`). Reports:
`outputs/report/eval_v1`, `outputs/report/eval_v8`; ground truth of every failed episode in `<report>/replay/`
(`scripts/analyze_results/replay_episode.py`: replays the recorded programs without the model, 35 of 36 replays
reproduce the recorded log step for step, and prints the numbers each BDDL goal atom uses).

| run | code | episodes | standard | final state | Spatial | Object | Goal | Long | claimed but failed | calls/episode |
|---|---|---|---|---|---|---|---|---|---|---|
| eval_v1 | 60347a7 | 74 of 200 planned (init 10-11, stopped) | 62/74 = 83.8% | 59/74 | 17/20 | 19/20 | 15/20 | 11/14 | 6 | 4.6 |
| eval_v8 | a5ef213 | 100 (init 15-16 all tasks, init 17 tasks 0-4) | 76/100 = 76.0% | 71/100 | 19/25 | 23/25 | 15/25 | 19/25 | 10 | 5.2 |

- v8 = two lines in the core prompt (open/close to the end stop: command past it, at the stop only when stopped by
  resistance short of the commanded point; place objects centred and verify on the object itself), duplicated
  guidance removed from the knowledge entries, and a "think and write briefly" line.
- **v8 is not better than v7.** The difference (83.8% vs 76.0%) is within sampling noise (Fisher exact p = 0.26) and
  the comparison is confounded: other initial states, and another account for 93 of the 100 v8 episodes (the CLI does
  not record the served model; API-equivalent cost per call rose from 0.18 to 0.30 USD with 19% more output tokens).
  The brevity line did not shorten the output. Three v8 episodes ended with the agent declaring the task impossible
  (none in eval_v1).
- **Claimed but failed, by ground truth (16 episodes in the two runs):**
  - part not at its stop (4): bottom drawer 2.5 mm and 27 mm short of closed, middle drawer 12.8 and 13.0 cm out where
    LIBERO needs 14 of 16 cm. In v8 the agent followed the new rule in words and was still wrong: a push "stopped by
    resistance" 5.6 cm before its target was read as the end stop, and a pull flagged as stopped 5 mm from its target
    likewise. A resistance flag does not tell a stop from a jam, and the side camera did not show a 27 mm gap.
  - off-centre against LIBERO's `On` (body origins within 3 cm in xy) (7): mugs on plates 3.1, 3.3 and 3.1 cm in two
    episodes while the agent measured under 1 cm each time (a systematic offset between the visible cup body and the
    model origin); cream cheese in the bowl 4.1, 5.3, 8.4 cm (the box stands tilted against the wall); bowls on the
    plate 3.3 and 4.2 cm (agent: 2.8 cm).
  - benchmark-defined regions (5): plate "in front of the stove" 11 cm beyond an 8 x 8 cm square; pudding "right of the
    plate"; wine bottle outside the 4.4 cm wide rack strip (twice, by 1 cm and more); wine bottle tipped over on
    the cabinet top, outside its region.
  The agent's own distance estimates are off by 1 to 3 cm from a single side view, which is the size of the judge's
  tolerance: this class is a measurement limit, not a prompt problem.
- **Failures the agent recognised (6 in eval_v1, 14 in eval_v8):**
  dominated by the hand landing on a neighbour during the first grasp (can, drawer wall, stove knob, cabinet handle,
  microwave door, milk carton), rim grips slipping in the carry, and the step budget running out after failed
  attempts (two eval_v1 episodes ended with the object above the target and the gripper still closed).

### Open agent v9: object table fixed at the source, until_blocked (2026-10-06)

Ground truth for the 174 recorded initial scenes (`perception_bias.py`, `object_table_accuracy.py`) showed why
placements were judged off-centre: the free object table reported the middle of the surface the camera sees, not of
the object. Bowls, cans and mugs were 2.6-3.6 cm off, which is LIBERO's 3 cm `On` tolerance, and hollow objects were
split at the rim into two entries. LIBERO's model origins equal the geometry centre except for mugs (1.5-1.9 cm
toward the handle). v9 (600fe26) fits the vertical axis of round objects and merges their regions (centre error:
bowl 3.0 -> 0.1 cm, cans 2.6 -> 0.2, ramekin 2.6 -> 0.3, wine bottle 0.7 -> 0.1, mugs 2.9-3.6 -> 1.6-1.9; entries
more than 2 cm off: 45% -> 16%; boxes and cartons unchanged at 1.1-1.4 cm), adds `until_blocked` waypoints, and
records the served model.

Paired evaluation on the 100 episodes of eval_v8 (same initial states, all calls `claude-opus-5-5` in v9; the model
behind eval_v8 was not recorded):

| run | standard | final state | Spatial | Object | Goal | Long | claimed but failed | calls/episode | USD-eq./episode |
|---|---|---|---|---|---|---|---|---|---|
| eval_v8 (a5ef213) | 76/100 | 71/100 | 19/25 | 23/25 | 15/25 | 19/25 | 10 | 5.2 | 1.51 |
| eval_v9 (600fe26) | **89/100** | 87/100 | 22/25 | 25/25 | 20/25 | 22/25 | 3 | 4.1 | 0.74 |

17 episodes failed in v8 and succeed in v9, 4 the other way, 7 fail in both (exact McNemar p = 0.007). The 11 v9
failures by ground truth (`outputs/report/eval_v9/replay`): stove knob not turned (2), mug not in the microwave (2),
bowl never out of the top drawer (Spatial task 4, 2), drawer + bowl (1), plate push (1); claimed but failed: middle
drawer 9.2 cm out of the 14 needed, bowl 3.2 cm from the plate centre, pudding outside the fixed "right of the
plate" square. A hand-volume collision check on approach moves was tried offline and not adopted: it catches about
20 of 34 blocked moves but flags 13-16% of 387 free ones.

### LIBERO-PRO, protocol of CaP-X / Guava (2026-10-06)

Six conditions as in CaP-X (arXiv 2603.22435, Table 2) and Guava (arXiv 2606.18363, Table 3): libero-object,
libero-goal, libero-spatial under initial-position perturbation (Pos = the official `*_swap` suites) and instruction
perturbation (Task = `*_task`), data from the official LIBERO-PRO release. Open agent v9 (01215c2), one agent and one
prompt for all conditions, 0 demonstrations, standard step budget of each suite, standard success reading.
**5 trials per task here (initial states 0-4, 50 episodes per condition); the cited numbers use 50 trials per task.**

| condition | SPAR open agent v9 | GPT-5.4 + Guava harness | Guava-4B | pi0.5 | CaP-Agent0 |
|---|---|---|---|---|---|
| object, Pos | **49/50 = 0.98** | 0.61 | 0.60 | 0.17 | 0.22 |
| object, Task | **50/50 = 1.00** | 0.57 | 0.60 | 0.01 | 0.18 |
| goal, Pos | **42/50 = 0.84** | 0.44 | 0.39 | 0.38 | 0.26 |
| goal, Task | **41/50 = 0.82** | 0.47 | 0.38 | 0.00 | 0.17 |
| spatial, Pos | **40/50 = 0.80** | 0.29 | 0.25 | 0.20 | 0.12 |
| spatial, Task | **46/50 = 0.92** | 0.26 | 0.26 | 0.01 | 0.14 |
| average Pos / Task | **0.87 / 0.91** | 0.45 / 0.44 | 0.41 / 0.41 | 0.25 / 0.01 | 0.20 / 0.16 |

Other columns are as reported in the Guava paper (pi0.5 and CaP-Agent0 as reported by CaP-X); none were re-run by us.
268/300 overall, 0.67 USD-equivalent and 3.5-5 calls per episode, no infrastructure failures. Final-state reading:
49, 50, 41, 34, 40, 46. Failures cluster on "turn on the stove" after the swap (1/5: the knob is not found, once a
reflection of the arm was taken for it), the plate push (2/5), placing on the cabinet top (2/5) and four spatial-swap
episodes the agent claimed (ground truth pending: `outputs/report/liberopro_v9/replay`).
