# Task-package catalog — notes (evidence on disk, 2026-10-04)

Repo: `/workspace/ghsun/000_benchmark/maniskill3-spatial-benchmark`, branch `e2e/local-vlm` @ `9f9e7c39`
(working tree clean except `scripts/serve.sh`). Read-only scan; nothing in the repo was modified and no simulator env was built.

Files:
- `packages.json`: 63 per-task dicts, same keys for every task (see "Schema" at the end).
- `raw_evidence.json`: every config and every trajectory file found, per task, with its parse/match result (the input to `packages.json`).
- Scripts (in the scratchpad, one level up): `build_catalog.py` (scan), `curated.py` (hand-written descriptions, notes and doc claims), `assemble.py` (verdicts and summaries).

## How the evidence was gathered

- **Tasks**: `tasks_agentic.base.registry.load_all()` returns 63 specs and 0 broken (all import in `SB`, `w3c_cable_connect`/trimesh included). The 63 registry ids are the same as the 63 package dirs.
- **Excluded** (archive/backup): any path component matching `_rework*`, `*_backup*` (`_opt_backup`, `_polish_backup`, `_review_backup`), `review_videos*`, `backup/`, plus `REWORK_*`/`OPT_*` files.
- **Configs**: every `*.yml` under a package that parses to a dict with `objects:`. Kinds: `accepted` (a pipeline `config.yml`, fixture, level or reference config), `rejected_best` (`best_config.yml` is written only when the VLM checker never passed, see `base/pipeline.py:317`), `probe` (probe/debug/failure/closeup/`_opt*` paths), `superseded` (`output_superseded/`, `_pre_rework_output_*`), `quarantined` (listed in `QUARANTINE.txt`). **Mode**: a config with a `scene:` key is house-surface (`scene`), otherwise `tabletop`. The 5 custom-env packages count as tabletop: their own scene with machinery on a plain table.
- **Demos**: every `trajectory*.json` that has an `episodes` list (`success` per episode). **Mode is taken from the paired `.h5`, not from the directory name**: `env_states/actors` contains `table-workspace` for tabletop, and `scs-*` scene-builder actors/articulations for a house scene. HSSD scenes show neither, so for them the mode of the matched config is used.
- **Demo to config matching**: (1) a `config.yml` in an ancestor dir (g1a, g2a, e1b v7, e2a); (2) `_scene_sweep` file stem; (3) otherwise the config object names must be a subset of the h5 actors, then the pairwise XY distances of the initial poses are compared (rotation/translation invariant, so it works on house surfaces too), preferring the h5's mode and the newest accepted config older than the demo (as `demo_gen._configs_for_task` would pick). 311 pose matches, 122 sibling, 25 stem, 39 names-only, 17 unmatched (mostly p1a single-seed runs). When the same layout was reused on several surfaces the match is marked `ambiguous`; the task is right but the exact surface may not be.
- **Aux evidence** (gitignored dev dirs, not archive, attributed by task id in the path): `_scene_sweep_20260820`, `_fix_demos`, `_fix_demos_reset_guard`, `_canonical_early_learning`, `_independent_validation/hanoi_transfer` (resolved to e1a by object names), `_solver_opt_20260820`, `_grip_links_20260819`. They count toward the verdict, are reported separately (`demos.aux_gitignored_dev_dirs`), and a caveat is added when a mode is verified **only** by them.
- **Verdict**: a mode is verified if at least one trajectory file of that mode has `success: true` episodes (package or aux). For the 5 custom-env tasks (t9, t9b, t10a, t11a, t12a) there are **no trajectory files at all**: their verification is `oracle_results*.json`, which is labelled `verified_tabletop` with an explicit evidence line.

**Important for reading the counts**: `demo_gen` keeps only successful episodes unless `--keep-failures` is passed. Over the package trajectory files, 3061 of 3094 saved episodes are successes. **"Successful episodes" is therefore a count of verified demos, not a success rate.** Oracle yields live in the docs and in the `oracle_results*.json` files. In addition, 50 of the 465 package trajectory files have 0 episodes (runs where nothing succeeded or that crashed).

## Totals

| verdict | tasks |
|---|---|
| verified_both | **44** |
| verified_tabletop | **14** (9 with trajectories, plus the 5 custom-env tasks with oracle json only) |
| verified_scene | **3** (t1b, t7, t8) |
| configs_only | **2** (e1c_sokoban_push, w4a_microwave_op) |
| not_runnable | 0 |

Counting **package dirs only** (dropping the aux dev dirs): 40 both, 12 tabletop only, 5 custom-oracle only, 4 scene only (t1b, t7, t8, e1a, whose only tabletop successes are in `_solver_opt`), 2 none. The tasks that are "both" only thanks to aux: w1a, w2a, w3a (scene demos only in `_scene_sweep_20260820`) and e1a (tabletop only in `_solver_opt_20260820`).

**Per mode:**
- Tasks with ≥1 accepted tabletop config: 63. Tasks with ≥1 accepted scene config: 45. The 18 with none are e1b–e1e, e2a, e12a, g2a, p1a, p2a, p2b, the 5 custom-env tasks, and w1a/w2a/w3a (whose scene configs exist only in `_scene_sweep`).
- Tasks with a successful tabletop demo: 58 (53 trajectories + 5 custom oracle). Tasks with a successful scene demo: 47.
- Accepted configs: 1211 in total (548 tabletop, 663 scene); plus 237 `rejected_best`, 65 probe, 19 superseded and 7 quarantined.

**Git tracking (what a collaborator clone has):**
- **Every one of the 1539 config yml files under the 63 packages is git-tracked** (the `/output_*/` anchoring in `.gitignore` keeps `output_fix*/`). The aux dev dirs, and the configs in them, are ignored.
- **No `.h5` is tracked** (`*.h5` and `**/trajectory.json` are ignored). Only 109 package `trajectory.json` files (episode metadata, no states/actions) are tracked, plus `oracle_results*.json` for the custom-env tasks. A clone therefore has **configs but no replayable demos**; the oracle solvers must be re-run.
- **56 tasks have at least one git-tracked, currently-accepted config with a successful oracle demo matched to it** (`demos.n_verified_accepted_tracked_configs`). The 7 without one are e1c and w4a (no demos at all) and t9/t9b/t10a/t11a/t12a (their oracle json is per scene but is not matched to a config by this scan).
- Per mode, the number of tasks with such a config is 52 tabletop and 44 scene.

**Success semantics:** 45 end-state, 15 process (hanoi ×3, klotski, sokoban, slot_plan ×2, extract_sequence (e2a v2, w4a), history_place+event (t8), joint_in_range hold (p1a), and the custom-env latches/counters of t9b, t10a, t11a and t12a), 3 end-state plus a stateful `bystanders_still` side constraint (w2a, w5a, p2b). Process predicates are stateful and advance on every `evaluate()` call. Run each episode through `env.step()` from `reset()` (step calls `evaluate()` once per step) and read `info['success']`; do not add extra `evaluate()` calls (use `get_privileged_info()` without `refresh` for diagnostics), and never score a staged final state.

### Per category

| category | n | verified_both | verified_tabletop | verified_scene | configs_only |
|---|---|---|---|---|---|
| Active Exploration | 4 | 2 | 0 | 2 | 0 |
| Algorithmic Planning | 5 | 1 | 3 | 0 | 1 |
| Arithmetic Composition | 1 | 1 | 0 | 0 | 0 |
| Careful Manipulation | 1 | 1 | 0 | 0 | 0 |
| Cross-Modal Grounding | 1 | 0 | 1 | 0 | 0 |
| Dynamic Manipulation | 4 | 0 | 4 | 0 | 0 |
| Dynamic Spatial Reasoning | 2 | 2 | 0 | 0 | 0 |
| Dynamic Tasks | 3 | 0 | 2 | 1 | 0 |
| Embodied Puzzle Reasoning | 1 | 0 | 1 | 0 | 0 |
| Feasibility & Metacognition | 1 | 1 | 0 | 0 | 0 |
| Game Reasoning | 2 | 1 | 1 | 0 | 0 |
| Geometric Reasoning | 1 | 1 | 0 | 0 | 0 |
| Induction | 1 | 1 | 0 | 0 | 0 |
| Induction & Analogy | 1 | 1 | 0 | 0 | 0 |
| Interactive Measurement | 1 | 0 | 1 | 0 | 0 |
| Language–Spatial Alignment | 2 | 1 | 1 | 0 | 0 |
| Long Horizon | 1 | 1 | 0 | 0 | 0 |
| Lookahead & Deadlock Avoidance | 1 | 1 | 0 | 0 | 0 |
| Metric Estimation | 2 | 2 | 0 | 0 | 0 |
| Minimal Transformation | 1 | 1 | 0 | 0 | 0 |
| Pairing | 2 | 2 | 0 | 0 | 0 |
| Physical Spatial Reasoning | 1 | 1 | 0 | 0 | 0 |
| Planning & Executive Function | 1 | 1 | 0 | 0 | 0 |
| Planning & Working Memory | 1 | 1 | 0 | 0 | 0 |
| Pragmatics | 2 | 2 | 0 | 0 | 0 |
| Quantity | 1 | 1 | 0 | 0 | 0 |
| Rule Switching & Inhibition | 1 | 1 | 0 | 0 | 0 |
| Search & Compare | 1 | 1 | 0 | 0 | 0 |
| Select & Fetch | 1 | 1 | 0 | 0 | 0 |
| Sequence & Procedure | 4 | 3 | 0 | 0 | 1 |
| Sort & Assign | 2 | 2 | 0 | 0 | 0 |
| Static Spatial Relations | 4 | 4 | 0 | 0 | 0 |
| Symbolic Language | 3 | 3 | 0 | 0 | 0 |
| Tool Use & Assembly | 3 | 3 | 0 | 0 | 0 |

### Per task

Successful-episode counts are saved demos (demo_gen keeps successes only); "(+n)" = in gitignored dev dirs. "verified tracked cfgs" = git-tracked accepted configs with a matched successful demo.

| task_id | category | verdict | acc cfgs tab/scene | succ eps tabletop pkg(+aux) | succ eps scene pkg(+aux) | verified tracked cfgs | success kind | flags |
|---|---|---|---|---|---|---|---|---|
| a6a_property_select | Select & Fetch | verified_both | 4/27 | 4 | 4 | 2 | end_state |  |
| a6b_one_each | Quantity | verified_both | 3/23 | 4 | 4 (+2) | 3 | end_state |  |
| a6c_bulk_collect | Sort & Assign | verified_both | 3/30 | 4 | 1 | 2 | end_state |  |
| a6d_copy_setting | Pairing | verified_both | 7/13 | 5 | 1 (+2) | 4 | end_state |  |
| a6e_size_seriation | Sequence & Procedure | verified_both | 6/19 | 3 | 1 (+2) | 3 | end_state |  |
| a6f_pattern_continue | Induction | verified_both | 8/24 | 4 | 1 (+2) | 3 | end_state |  |
| a6g_shadow_match | Pairing | verified_both | 4/20 | 4 | 1 | 2 | end_state |  |
| a9a_logic_sort | Sort & Assign | verified_both | 3/27 | 5 | 1 | 3 | end_state |  |
| e10a_metric_place | Metric Estimation | verified_both | 5/14 | 4 | 1 (+2) | 4 | end_state |  |
| e10b_distance_compare | Metric Estimation | verified_both | 4/19 | 4 | 1 (+1) | 3 | end_state |  |
| e11a_table_setting | Long Horizon | verified_both | 6/16 | 4 | 1 (+2) | 3 | end_state |  |
| e12a_blueprint_build | Cross-Modal Grounding | verified_tabletop | 4/0 | 18 | 0 | 1 | end_state |  |
| e1a_flat_hanoi | Algorithmic Planning | verified_both | 3/19 | 0 (+28) | 1 (+147) | 2 | process |  |
| e1b_klotski_slide | Algorithmic Planning | verified_tabletop | 42/0 | 93 | 0 | 15 | process | long (11340 steps) |
| e1c_sokoban_push | Algorithmic Planning | configs_only | 7/0 | 0 | 0 | 0 | process | long (8600 steps) |
| e1d_flat_hanoi_n4 | Algorithmic Planning | verified_tabletop | 1/0 | 18 (+11) | 0 | 1 | process | long (3600 steps) |
| e1e_flat_hanoi_n2 | Algorithmic Planning | verified_tabletop | 1/0 | 24 | 0 | 1 | process |  |
| e2a_burr_extract | Embodied Puzzle Reasoning | verified_tabletop | 7/0 | 142 | 0 | 6 | process |  |
| e3a_symmetry_complete | Geometric Reasoning | verified_both | 5/5 | 5 | 1 | 3 | end_state |  |
| e4a_arithmetic_quantity | Symbolic Language | verified_both | 6/13 | 4 | 2 | 3 | end_state |  |
| e4b_referring_chain | Symbolic Language | verified_both | 6/12 | 5 | 1 (+2) | 4 | end_state |  |
| e4c_conditional_branch | Symbolic Language | verified_both | 3/12 | 4 | 1 | 2 | end_state |  |
| g1a_gomoku_win | Game Reasoning | verified_both | 95/39 | 543 | 369 | 71 | end_state |  |
| g2a_chess_mate | Game Reasoning | verified_tabletop | 15/0 | 183 (+71) | 0 | 13 | end_state |  |
| m1a_checklist_pack | Sequence & Procedure | verified_both | 5/11 | 5 | 1 | 3 | end_state |  |
| m5a_find_difference | Search & Compare | verified_both | 3/7 | 4 | 1 | 2 | end_state |  |
| p0a_flat_tower_of_london | Planning & Executive Function | verified_both | 8/13 | 2 | 1 | 2 | process |  |
| p0b_embodied_dccs | Rule Switching & Inhibition | verified_both | 6/11 | 3 | 1 | 3 | end_state |  |
| p0c_cuisenaire_length | Arithmetic Composition | verified_both | 8/10 | 3 | 1 | 3 | end_state |  |
| p0d_matchstick_transform | Minimal Transformation | verified_both | 5/15 | 2 | 1 | 3 | end_state |  |
| p0e_graph_peg_choice | Lookahead & Deadlock Avoidance | verified_both | 6/10 | 2 | 1 | 3 | end_state |  |
| p0f_single_buffer_rearrange | Planning & Working Memory | verified_both | 4/15 | 1 | 1 | 2 | process |  |
| p0g_fewshot_rule_apply | Induction & Analogy | verified_both | 6/13 | 2 | 1 | 2 | end_state |  |
| p0h_missing_piece_verdict | Feasibility & Metacognition | verified_both | 7/11 | 3 | 2 | 4 | end_state |  |
| p1a_balance_scale | Interactive Measurement | verified_tabletop | 9/0 | 66 | 0 | 3 | process | articulated, long (3600 steps) |
| p2a_ramp_upright | Dynamic Tasks | verified_tabletop | 3/0 | 44 | 0 | 3 | end_state | rolling objects |
| p2b_ramp_triage | Dynamic Tasks | verified_tabletop | 4/0 | 61 | 0 | 1 | end_state_with_stateful_side_constraint | rolling objects |
| t10a_turntable_frame | Language–Spatial Alignment | verified_tabletop | 6/0 | oracle json, headline 57/60 (after.json) | 0 | 0 | process | custom env.py, real-time, long (2128 steps) |
| t11a_chute_intercept | Dynamic Manipulation | verified_tabletop | 6/0 | oracle json, headline 18/18 (scenes.json) | 0 | 0 | process | custom env.py, real-time |
| t12a_hanging_phase | Dynamic Manipulation | verified_tabletop | 6/0 | oracle json, headline 28/30 (phase.json) | 0 | 0 | process | custom env.py, real-time |
| t1a_occluded_pick | Active Exploration | verified_both | 9/7 | 24 | 12 (+64) | 4 | end_state | active exploration |
| t1b_viewpoint_occlusion | Active Exploration | verified_scene | 3/10 | 0 | 43 | 4 | end_state | active exploration |
| t1c_viewpoint_ambiguity | Active Exploration | verified_both | 8/15 | 24 | 24 | 2 | end_state | active exploration, prompt-leak configs |
| t2a_spatial_relation_place | Static Spatial Relations | verified_both | 12/17 | 24 | 12 | 3 | end_state | prompt-leak configs |
| t2b_perspective_size | Static Spatial Relations | verified_both | 9/16 | 24 | 24 | 4 | end_state |  |
| t2c_shape_formation | Static Spatial Relations | verified_both | 9/12 | 24 | 24 | 4 | end_state |  |
| t2d_shape_matching | Static Spatial Relations | verified_both | 7/18 | 24 | 24 | 4 | end_state | prompt-leak configs |
| t3a_counting_pack | Dynamic Spatial Reasoning | verified_both | 10/7 | 35 | 20 | 5 | end_state | active exploration |
| t3b_mirror_reasoning | Dynamic Spatial Reasoning | verified_both | 14/7 | 24 | 24 | 4 | end_state | ray tracing, prompt-leak configs |
| t4_size_order_stack | Physical Spatial Reasoning | verified_both | 23/27 | 22 | 24 (+4) | 4 | end_state | prompt-leak configs |
| t6_object_frame_place | Language–Spatial Alignment | verified_both | 21/28 | 24 | 24 | 2 | end_state | prompt-leak configs |
| t7_incline_stability | Dynamic Tasks | verified_scene | 6/12 | 0 | 48 | 3 | end_state |  |
| t8_false_belief | Active Exploration | verified_scene | 4/11 | 0 | 48 | 4 | process | active exploration, event |
| t9_moving_grasp | Dynamic Manipulation | verified_tabletop | 7/0 | oracle json 4/20 (only run) | 0 | 0 | end_state | custom env.py, real-time |
| t9b_sushi_ring | Dynamic Manipulation | verified_tabletop | 9/0 | oracle json, headline 35/36 (opt_after2.json) | 0 | 0 | process | custom env.py, real-time, long (6871 steps) |
| w0a_indirect_request | Pragmatics | verified_both | 2/8 | 4 | 1 | 2 | end_state |  |
| w1a_tool_inference | Pragmatics | verified_both | 2/0 | 15 (+15) | 0 (+16) | 1 | end_state |  |
| w2a_careful_extract | Careful Manipulation | verified_both | 27/0 | 435 (+88) | 0 (+12) | 11 | end_state_with_stateful_side_constraint |  |
| w3a_desk_setup | Tool Use & Assembly | verified_both | 4/0 | 56 (+20) | 0 (+12) | 2 | end_state |  |
| w3b_ram_insert | Tool Use & Assembly | verified_both | 3/3 | 48 (+4) | 12 (+12) | 4 | end_state |  |
| w3c_cable_connect | Tool Use & Assembly | verified_both | 5/3 | 54 | 10 | 5 | end_state |  |
| w4a_microwave_op | Sequence & Procedure | configs_only | 5/4 | 0 | 0 | 0 | process | articulated, long (4200 steps) |
| w5a_make_sandwich | Sequence & Procedure | verified_both | 9/10 | 48 (+4) | 93 (+10) | 4 | end_state_with_stateful_side_constraint |  |


## Route B (declarative) tasks: mapping

`scripts/check_repo.py` reports "18 declarative (Route B) tasks". These are **not separate tasks**: they are 18 of the 63 packages. `ew.DEFS` (in `tasks_agentic/base/expansion_workflows.py`) holds one `ExpansionDef` per task id. Each of those packages is a 10-line `__init__.py` doing `SPEC = build_spec("<id>")`, so generator, validator, success and selftest all come from the DEF. They were the 2026-08-04 expansion batch (PROGRESS §2.41).

| Route B task (= package) | archetype | kind | DEF success_type | verdict |
|---|---|---|---|---|
| a6a_property_select | P01 | property_select | lift | verified_both |
| a6b_one_each | P34 | one_each | composite | verified_both |
| a6c_bulk_collect | P12 | bulk | all_in_container | verified_both |
| a6d_copy_setting | P17 | copy | composite | verified_both |
| a6e_size_seriation | P43 | size_line | place_multi | verified_both |
| a6f_pattern_continue | P62 | pattern | place | verified_both |
| a6g_shadow_match | P15 | shadow | place_multi | verified_both |
| a9a_logic_sort | P07 | logic_sort | all_in_container | verified_both |
| e10a_metric_place | P19 | metric | place | verified_both |
| e10b_distance_compare | P02 | distance | lift | verified_both |
| e11a_table_setting | P22 | table | place_multi | verified_both |
| e3a_symmetry_complete | P21 | symmetry | place | verified_both |
| e4a_arithmetic_quantity | P36 | arithmetic | count_in_zone | verified_both |
| e4b_referring_chain | P03 | referring | lift | verified_both |
| e4c_conditional_branch | P69 | conditional | lift | verified_both |
| m1a_checklist_pack | P86 | checklist | all_in_container | verified_both |
| m5a_find_difference | P47 | difference | lift | verified_both |
| w0a_indirect_request | P66 | indirect | place | verified_both |

(`kind`/`success_type` are as stored in `packages.json` → `route_b`.)

Related but **not** counted as Route B:
- The 8 `p0*` packages are built the same thin-wrapper way, from a second declarative table `base/early_learning_workflows.DEFS` (8 entries).
- `w1a_tool_inference` imports helpers from `expansion_workflows` but is a full hand-written package (2085 lines).

All 18 Route B tasks come out `verified_both`. Their evidence is thin, though: one tabletop demo file with 3–5 successes, and 1–2 scene files with 1–4 successes in total, all on the single surface `auto_replicacad1_table_02` (2026-08-04). Most Route B accepted configs are the 2026-08-17 "enriched" house-scene batches, which have **no demos of their own**.

## Docs vs disk

| source | claim | disk |
|---|---|---|
| GUIDE.md §8 (Aug 2026) | lists 31 families: 13 verified end to end, t9 separate, plus "18 × a6*/a9*/e*/m*/w0*: configs + tabletop demos; scene mode not attempted" | 63 packages are registered; 32 (p0*, e1b–e1e, e2a, e12a, g1a, g2a, p1a, p2a, p2b, t9b, t10a–t12a, w1a–w5a) are not in §8 at all. The 18 Route B tasks **do** have successful scene demos (consistent with PROGRESS §2.41 "scene 18/18"); GUIDE is stale. |
| GUIDE §8 | `t7_incline_stability` "verified, tabletop"; `t8_false_belief` "verified, tabletop; demos assert the event fired" | **Every t7/t8 demo on disk is scene-mode.** `demos/cfg00-03` h5 contain ReplicaCAD `scs-[0]_*` actors and match `scene:` configs (e.g. `t7…/batch_20260804_030139/a001`, scene `auto_replicacad_staging41_table_02`). There is no tabletop demo for either, so on disk they are `verified_scene`, the opposite of the doc. |
| GUIDE §8 | `t1b_viewpoint_occlusion` "verified, tabletop + scene" | Its 4 demo files (43 eps) are all scene-mode; no tabletop demo, so `verified_scene`. |
| GUIDE §8 | `t4` "scene verified; tabletop 22/24" | Agrees: tabletop 22 saved successes, scene 24. |
| GUIDE §8 | `t9` "separate pipeline, not config-driven" | It is config-driven (`output/scene_*.yml`), but through its own `env.py` (T9 env), not `env_loader`. Oracle on disk: 4/20. Its 16 house-scene enrichment batches accepted 0/64 attempts. |
| PROGRESS §2.3 | t1a/t1b/t1c/t4 "tabletop 3/3, scene 3/3" | Those are accepted-config counts, not demos. t1b has no tabletop demo. |
| PROGRESS §2.47 / BENCHMARK_SPEC | 26 packages use the shared `SCENES` (24 entries), 24 hand-picked, 13 tabletop-only | Agrees with `default_scenes` lengths: 26×24, 22×2 + 2×6 (= 24 hand-picked), 13×1. |
| docs/VIEWERS.md | Klotski yield: push 8/8,8/8,8/8,8/8,5/8; lift 8/8,8/8,7/8,1/8,1/8 | Trajectories exist only for l1–l3 (`output/v7/*/l1-l3/demos`, 11–14 successes each). The l4/l5 evidence is mp4 only (`output/videos_final/_all`: push l4 2/2, l5 2/2; lift l4 1/8, l5 1/8). |
| BENCHMARK_SPEC | "Registered tasks 63" | Agrees: 63 load, 0 broken, in `SB`. |
| w4a RESULTS.md (superseded headlines) / REWORK_RESULT_V5B (excluded archive report) | "4/24 → 10/24", then "9/96" on the current version | **No trajectory file in the package**; the evidence sits under the excluded `_rework_*`/`_opt_backup` dirs. On disk: `configs_only`. |
| e1c DESIGN | `record_demos.py` documented | No trajectory or results file anywhere, so `configs_only`. |

## Surprises / things an evaluator must handle

1. **Generator prompts leaked into `task_description`.** In 61 accepted configs across 6 tasks (t1c 9/23, t2a 13/29, t2d 8/25, t3b 3/21, t4 14/50, t6 14/49) the "instruction" is the LLM generator prompt, e.g. `Build a MARKERLESS relative-placement scene. task_description must be exactly: "Put the red apple…"`. All 61 are in `output/enriched/` batches (2026-08-17). Feeding those to a policy leaks scene-construction hints. Filter them out, or extract the quoted sentence (flagged in `special.notes`).
2. **Several shipped packages have superseded DESIGN.md files** and co-existing old and new configs: e2a (v1 `configs/assembled_*` vs v2 `configs_v2/*` extract_sequence), p2a (`output_superseded/`), p2b (current v5 `batch_20260821_072201/a001` has **no** demo; demos match v4/v3-era configs), w3a (`_pre_rework_output_*`), w4a, w5a (08-19 demos predate the 08-20 configs; only `rework_*` demos match the current ones), e12a (demos only on the older `house_left/right` composite references, none on the `silhouette_fill` configs). Check `special.notes` before choosing configs.
3. **Verification is thin for most config-driven tasks.** Most accepted configs have no demo; only a handful per task were oracle-run (see `demos.verified_configs`). Scene-mode Route B verification is usually one episode on one surface.
4. **Layouts are reused across surfaces.** Many scene configs share the tabletop layout in surface-local coordinates. demo→config matching is exact for the task, but the surface can be ambiguous (`config_match` says `ambiguous:N`).
5. **Custom-env tasks (t9, t9b, t10a, t11a, t12a)** do not go through `envs/env_loader.py`. Each has its own `env.py` (`T9MovingGrasp-v0`, `T9bSushiRing-v0`, `T10aTurntableFrame-v0`, `T11aChuteIntercept-v0`, `T12aHangingPhase-v0`), its own `run_t*.py` harness and its own `scene_*.yml` schema (`conveyor`/`machinery`/`intercept`/`init` keys, no `robot.uid`; robot defaults to `panda_wristcam`). They need real-time reaction (moving belt, ring, turntable, accelerating chute, swinging pendulums), have no saved trajectories, and their process latches live in `get_privileged_info()`. With `obs_mode` containing "state" they put target and path coordinates into the observation; use RGB only for a fair evaluation.
6. **Very long episodes**: e1b push up to 11,340 steps, e1c up to 8,600, t9b ~3,000–6,900, w4a 4,200, p1a partition 3,600, e1d 3,600 (configs' `max_episode_steps`).
7. **Ray tracing** is needed for t3b (mirror). **Scripted event** for t8 (`events: [{step: 60, action: swap}]`). **Articulated objects**: w4a (microwave door, `joint_in_range`) and p1a (balance-scale beam). **Active exploration** (wrist camera): t1a, t1b, t1c, t3a, t8.
8. **Robot**: every config and demo uses `panda_wristcam` (`pd_joint_pos` recording; replay target `pd_ee_delta_pose`).
9. **Gitignored dev dirs hold real evidence**: `_scene_sweep_20260820` is the only scene-mode evidence for w1a/w2a/w3a, `_solver_opt_20260820` the only tabletop evidence for e1a, `_independent_validation/hanoi_transfer` 127 e1a scene successes on ReplicaCAD. A clone has none of them.
10. **QUARANTINE.txt** still lists 7 configs (t1a 1, t1b 3, t2a 2, t2d 1). They are counted as `quarantined`, not accepted.

## Schema of `packages.json` (keys identical for all 63)

`task_id, template, category, summary, solver, solver_kwargs, pipeline, route_b_declarative, route_b, default_scenes, description, example_instruction{text,config}, success{top_level_types, all_types_incl_composite_subtypes, kind (end_state|process|end_state_with_stateful_side_constraint), process_details}, configs{accepted_total, accepted_tabletop, accepted_scene, scenes_used, by_kind, accepted_git_tracked, all_config_files_git_tracked, aux_untracked_configs, representative[{path,mode,scene,tracked,oracle_verified_successes}], latest_date}, demos{package{tabletop,scene}{traj_files,h5_files,episodes,successful_episodes,files_with_success,latest_date}, aux_gitignored_dev_dirs{...}, package_traj_json_git_tracked, h5_git_tracked, verified_configs[{config,mode,scene,kind,tracked,successful_episodes,n_demo_files,example_demo}], n_verified_configs, n_verified_accepted_tracked_configs, oracle_results_json[]}, enriched_generation{n_batches,accepted,attempts,n_scenes}|null, special{custom_env_py, custom_env_id, env_ids, dynamic_objects, realtime_reaction_required, active_exploration, events, articulated_objects, ray_tracing, max_episode_steps{min,max}, robot_uids, object_types, config_custom_keys, notes[]}, status{verdict, evidence, caveats[], doc_claims{}, doc_vs_disk[]}`

Paths in `representative`/`example_instruction` are repo-relative (`tasks_agentic/...`). Those in `verified_configs` drop the leading `tasks_agentic/`.
