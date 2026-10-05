# Legacy (non-`tasks_agentic`, non-e2e) task inventory — notes

Repo: `/workspace/ghsun/000_benchmark/maniskill3-spatial-benchmark` (read-only audit, 2026-10-04).
Data: `legacy.json` (58 entries; generator `_build_legacy.py`, same folder).
Each entry has the requested keys (`id, group, description, instruction, success, status, overlaps_with,
eval_notes, sources`) plus `count_as_distinct_task`, `tier`, `dataset`, `reference_success` and, for the
13, `instruction_reference_eval` and `yaml_shadow`.

## Counts per group

| group | entries | count as distinct eval tasks | status |
|---|---:|---:|---|
| `hand13_v4`: the original 13 (6 Tier-1 + 7 Tier 2-4) | 13 | **13** | runnable; all ids register (verified) |
| `agentic_yaml_29`: `configs/envs/custom/agentic_*.yml` | 29 | **29** | register (verified); 3 have defective success specs |
| `asset_kit_example`: `asset_import_kit/example_configs/` | 2 | **1** (OpenDrawerFind-v1) | OpenDrawerFind runnable; OpenBoxFind stale |
| `dynamic_kit`: `envs/dynamic/*` | 6 | 0 | 5 register (verified) but they are prototypes of t9/t9b/t10a/t11a/t12a; 1 utility |
| `task_template_6`: `scripts/task_templates.py` | 6 | 0 | generator-only, no instances on disk, superseded by tasks_agentic |
| `feature_prototype`: drawer / mirror test envs | 2 | 0 | test harnesses, not tasks |
| **total** | **58** | **43** | |

"Distinct" means: an env id with its own scene and success criterion that `tasks_agentic` does not already
cover with the same physics. The 5 dynamic kits are runnable, but I set them to `false` because the
tasks_agentic packages reuse the same assets and mechanism. Flip them to `true` if the catalog wants the
fixed-scene prototypes as separate entries.

## What is definitely runnable now (verified: CPU-only import + registry/`gym.spec` check; no env was built or stepped)

- `import mani_skill.envs` gives `PickCube-v1`, `StackCube-v1` (mani_skill 3.0.1 in env `SB`).
- `import envs.custom_envs` gives `Scene2_SelectTarget-v1`, `Scene3_PickAndPlace-v1`, `Scene4_ClutterPick-v1`, `Scene5_StackCubes-v1`.
  `scripts/generate_custom.py` is a byte-identical copy that registers the same ids.
- `import envs.new_tasks` gives `StackThree-v1`, `SortTwoBins-v1`, `ClearTable-v1`, `BuildPyramid-v1`, `SortThreeBins-v1`,
  `SortAndStack-v1`, `ClearObstacleAndPick-v1`. `envs.new_tasks.SOLVERS` has a scripted solver for all 7.
- `import envs.dynamic.{belt.conveyor_pick_env, sushi.sushi_env, turntable.turntable_env, chute.chute_env, hanging.hanging_env}`
  gives `ConveyorPick-v0`, `SushiPick-v0`, `TurntablePlace-v0`, `ChutePick-v0`, `HangingPick-v0`.
- `register_all_envs("configs/envs/custom/")` registers all 29 `Agentic_*-v0` ids, and each one resolves with `gym.spec`.
  This includes the two ids that contain `:` (`Agentic_build_a_t-shape:_place_3_cubes-v0`, `Agentic_build_an_l-shape_on_the_table:-v0`).
- `OpenDrawerFind-v1` registers from its YAML. PartNet cabinet `1004` is present under `~/.maniskill/data/partnet_mobility/dataset/`.

Eval protocol for the 13 (taken from `docs/PIPELINE.md` §5 and the lab script `000_benchmark/maniskill3/data_gen/eval_maniskill.py`):
- `pd_ee_delta_pose`, `panda_wristcam`, `sensor_data`, 256×256 base and hand cameras.
- 8-D EEF state, 7-D action, no gripper flip.
- Chunk 10 / replan 5, max 300 steps, seeds 1000–1049, 50 episodes, `info["success"]`.
- `scripts/benchmark_openpi.py` is not in the repo. It exists only as a code block in PIPELINE.md, which you save yourself.
- The served checkpoint `s1ghhh/maniskill_bench_0617 → maniskill_mixall_v4_bsz16/29999`: locally, `0617eval_v1/maniskill_bench_0617/.../29999/` has only `config.json` and `assets/` (norm stats). The weights must be downloaded.

Reference success rates (mixall_v4 step 29999, 50 episodes; `0617eval_v1/EVAL_SUMMARY.md` and the per-task `eval_results.json`). Overall 52.6%; by tier T1 93.3%, T2 52.0%, T3 6.0%, T4 28.0%:

| | | | | | | | |
|---|---|---|---|---|---|---|---|
| PickCube 86 | StackCube 84 | Scene2 100 | Scene3 94 | Scene4 96 | Scene5 100 | StackThree 60 | SortTwoBins 92 |
| ClearTable 4 | BuildPyramid 10 | SortThreeBins 2 | SortAndStack 0 | ClearObstacleAndPick 56 | | | |

PIPELINE.md re-ran two of them on 2026-07-17: PickCube 18/20 and BuildPyramid 2/15. mix6_v4 numbers (Tier-1-only training) are also in the JSON.

## Overlap map (so the merged catalog does not double count)

1. **The 13 ↔ their YAML shadows `configs/envs/*.yml` (same 13 env ids).** These YAMLs are *not* extra tasks. They re-implement
   the 13 through `env_loader`, but the datasets and reference scores came from the Python classes.
   - Three are broken: `stack_three.yml` uses `order:`, while `env_loader` reads `cubes`, so `evaluate()` raises KeyError. `build_pyramid.yml` (`type: pyramid`) and `sort_and_stack.yml` (`type: sort_and_stack`) use types that are unhandled, so success is always False.
   - ManiSkill `register_env` uses `override=False`, so the **first** registration of an id wins. `register_all_envs("configs/envs/")` (which PIPELINE.md §5 suggests for Scene2-5) run before `import envs.new_tasks/custom_envs` silently installs the shadows. Always register the 13 with the Python imports.
2. **The dynamic kits ↔ tasks_agentic.** Each pair below is a separate env id over the same asset and the same `conveyor_kit`. The tasks_agentic version is config-driven, adds instructions, and fixes the prototype's known problems:
   - `ConveyorPick-v0` ↔ `t9_moving_grasp` (T9MovingGrasp-v0)
   - `SushiPick-v0` ↔ `t9b_sushi_ring` (T9bSushiRing-v0; adds pass counting and wrong_grasp)
   - `TurntablePlace-v0` ↔ `t10a_turntable_frame` (T10aTurntableFrame-v0; frame table/world/any)
   - `ChutePick-v0` ↔ `t11a_chute_intercept` (T11aChuteIntercept-v0). µ comes from the config, because the prototype's random µ is frozen by ManiSkill's fixed-seed scene build. Success adds "still moving at close"; the prototype's grasp+lift lets a collision-stopped catch pass.
   - `HangingPick-v0` ↔ `t12a_hanging_phase` (T12aHangingPhase-v0; three fixes)

   Same task family, not the same env. Count the tasks_agentic version and list the prototype as its origin.
3. **Templates ↔ tasks_agentic (superseded):**
   - `occluded_pick` → t1a
   - `perspective_size` → t2b
   - `size_order_stack` → t4
   - `reference_frame_place` → t2a (its markerless successor, which explicitly contrasts with it) and the t6 object-frame sibling
   - `counting_pack` → t3a
   - `shape_formation` → t2c

   No `datasets/<template>__<scene>/` exists. The pipeline needs an OpenAI key.
4. **Feature prototypes:**
   - The mirror prototype is the basis of `t3b_mirror_reasoning`.
   - The drawer prototype is the same feature as `OpenDrawerFind-v1`. No tasks_agentic package does an in-drawer pick: t1a's L3 level is "not implemented".
5. **`tasks/benchmark_tasks.txt` (15 prompts) = generator inputs.** They are instantiated as `agentic_01`–`agentic_15` (mapping in each entry's description), so they are not extra tasks. `tasks/codegen_tasks.txt` (5 prompts) has **no** saved instance.
6. **Semantic near-duplicates (separate envs, so count both, but expect correlated results).** Mostly agentic YAMLs against the 13:
   - agentic_15 is Scene5's instruction plus distractors.
   - agentic_11/12 ≈ SortThreeBins
   - agentic_02 ≈ BuildPyramid
   - agentic_13/14/22 ≈ StackThree
   - agentic_06/19 ≈ Scene2
   - agentic_08/17/25 ≈ Scene4
   - agentic_09 ≈ Scene3
   - agentic_26 ≈ ClearObstacleAndPick
   - agentic_04 ≈ ClearTable

   Against tasks_agentic: agentic_20 ≈ t2b (strong), agentic_07 ≈ t1a (loose), agentic_01/23/24 ≈ t2c (loose), agentic_10 ≈ t2a (loose). All of these are listed in `overlaps_with`.

## Uncertainties and gotchas for an evaluator

- **Prompt mismatch on 6 of the 7 Tier 2-4 tasks.** The training/dataset prompt (`scripts/convert_new_tasks.py`, which also matches the lab's T5-embedding list) differs from the prompt the reference 0617 eval used (`eval_maniskill.py`).
  - Example: SortTwoBins was trained on "sort 2 colored cubes into matching colored zones" but evaluated with "sort the red cube to the red zone and the blue cube to the blue zone".
  - Only StackThree matches. PIPELINE.md's BuildPyramid prompt is the eval-side one.
  - So the published Tier 2-4 numbers are under *paraphrased* prompts. Both strings are in the JSON (`instruction` = training, `instruction_reference_eval`).
- **PickCube-v1 is graded by ManiSkill's own criterion**: the cube within 2.5 cm of a hidden, random 3-D goal, and the robot static. That is not "lift". The instruction does not reveal the goal.
- Several success criteria are loose: ClearObstacleAndPick only needs the target lifted, and ClearTable only checks xy within 8 cm of the tray. SortAndStack grades specific cube identities (red1 under red2), so a correct-looking swapped stack fails.
- HF dataset repo ids come from README.md. I did not check them online. FORMAT_SPEC §3 lists only the 6 Tier-1 datasets.
- The 29 agentic YAMLs have never had demos, datasets or a policy evaluation. Their only check was the 2026-07 VLM checker pass.
  - Three success specs are defective: agentic_02 grades a vertical tower for a pyramid; agentic_24's place_multi targets itself; agentic_29 stacks a cube on a sphere.
  - Since 2026-09-29, place_multi and stack_tower also require a settled final state. `SB_LEGACY_SUCCESS=1` restores the old verdict.
  - Their configs set 128×128 cameras, so override to 256 for v4 policies.
- For the dynamic kits, envs/dynamic/README numbers are scripted-solver results, not policy results. The envs carry no instruction text, and horizons of 2000–8000 steps do not fit the 300-step protocol.
- `OpenBoxFind-v1` registers but would build a lidless primitive box: env_loader's `open_box` changed meaning, `in_box` is not read, and the asset path is gone. Treat it as stale.
- `OpenDrawerFind-v1` has no demo solver. Nobody has tried a pull-then-pick with `pd_ee_delta_pose`.
- Built-in `PushCube-v1` has a solver in `scripts/generate_builtin.py`, but it is not one of the 13, has no dataset, and is not catalogued.
- Not tasks (excluded on purpose):
  - Ad-hoc registrations in `scripts/` and `envs/`: `_LoadProbe*`, `_Calib-v0`, `_SceneGrasp_*` (`agentic_scene_grasp.py` is an LLM generator with no saved instances), `_AssetView_*`, `_TC-v0`, editor and designer temp ids, and the `test_*`/`t2d_*`/`sweep_*` scripts.
  - `configs/scenes/*.yml`, which hold 1,216 surface templates, not tasks.
  - `envs/klotski.py` and `envs/sokoban.py`, which are helpers for tasks_agentic e1b/e1c.
- No environment was instantiated or stepped, so a task "registers" but runtime build errors (assets, physics) remain possible. That is most relevant for OpenDrawerFind and the YAML-based groups.
