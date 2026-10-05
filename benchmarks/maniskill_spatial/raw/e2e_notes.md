# E2E prompt-generated task inventory

Generated 2026-10-04 by `build_e2e_catalog.py` + `write_notes.py` (this dir), read-only over `/workspace/ghsun/000_benchmark/0929_localvlm/runs/` and the repo `configs/`. Per-run records: `e2e_tasks.json` (evaluable lab runs), `e2e_test_runs.json` (evaluable scratch test runs), `_aux_all_runs.json` (every run incl. non-evaluable), `datasets_manifest.json` (output of tools/e2e/collect_datasets.py --include-joint).

**Evaluable** = result.json verdict == "ok" and config_path resolves (tools/e2e/eval_policy.py rebuilds the scene from it; it also needs demo_dir for the env kwargs -- present for all evaluable runs). Dataset status is reported separately: a task is evaluable even if its training export failed.

## Run roots found

- `0929_localvlm/runs/<round>/<id>/result.json` -- **the only real lab run root**: 691 result.json in 25 rounds (+12 dirs under runs/dev without result.json: ad-hoc debugging dirs a8builtin, bridge, bridge_noalign, c1check, export_regress, fb_test, flip, flip_pick, reg2, reg3, settled_regress, standup).
- `0929_localvlm/collection/` and the scratch `handoff/port/coll_*`, `docchk/collection_h5`, `rv2/coll` trees: symlink views into runs/ (973 symlinked result.json in scratch) -- not separate runs, ignored.
- `0929_localvlm/wt/*` (22 snapshot worktrees): no e2e_runs/ inside. The repo has no e2e_runs/ dir.
- `0929_localvlm/holdout/runs/*` (coder30b, final, qwen3_32b, vl32b, ...): codegen-only experiments on hand-written holdout.yml scenes (no prompt / no e2e verdict) -- not prompt-generated e2e tasks, excluded.
- Scratch `/tmp/claude-0/*/*/scratchpad/`: 57 real (non-symlink) e2e result.json -> listed separately under Test runs below.

## Totals (lab runs)

- runs (result.json): **691**; distinct prompts over all runs: **198**
- evaluable (verdict ok + config resolves): **317** runs; **123** distinct prompts; **166** distinct task_descriptions
- verdict ok but config_path no longer resolves: **0** (all 317 resolve; all demo_dirs, scene templates and generated predicate/solver modules exist too)
- evaluable with a usable replay-verified dataset: 271 runs (ok/ee_delta 231, ok_joint 40); 1280 episodes, 580456 frames (ee_delta 491017 frames; numbers from the export metadata via collect_datasets.py -- result.json's dataset.kept_episodes/frames read 0 for 37 of the 40 ok_joint runs). ee_delta (7-D, LIBERO/OpenPI layout) and joint_pos (8-D) datasets must not be mixed.
- dataset verdict among evaluable runs: ok 231, ok_joint 40, no export 35, replay_failed 6, partial 3, export_error 2
- non-evaluable runs by verdict: scene_failed 134, refused 117, codegen_failed 84, demos_failed 31, scene_born_solved 4, None 2, error 1, no_solver 1
  (total non-evaluable 374)
- solver_source among evaluable: generated 59, builtin 258 (18 early runs lack the key; inferred builtin from success.type)
- task_description: pipeline-rewritten (task_rewritten set) in 49 runs; config task_description differs textually from the prompt in 173 runs (Chinese prompts translated, clarifications added). eval_policy.py uses the config task_description as the policy prompt.
- started: 2026-09-29 05:12:37 .. 2026-09-30 04:24:41

## Frozen held-out sets

Prompt files are in `0929_localvlm/` and byte-identical copies in the repo `configs/e2e/prompts/` (sha256 match; each `*.frozen` records the freeze time + sha256):

| set | frozen at (UTC) | round(s) | prompts in set | runs | evaluable runs | distinct evaluable prompts |
|---|---|---|---|---|---|---|
| HELDOUT | 2026-09-29T14:29 | h1 | 28 | 28 | 13 | 13 |
| HELDOUT2 | 2026-09-29T15:08 | h2 | 28 | 28 | 18 | 18 |
| HELDOUT3 | 2026-09-29T16:43 | h3 | 60 | 60 | 41 | 41 |
| HELDOUT4 | 2026-09-29T18:02 | h4 | 32 | 32 | 18 | 18 |
| HELDOUT5 | 2026-09-30T03:13 | h5 | 36 | 13 | 7 | 7 |
| HELDOUT5F | 2026-09-30T04:01 | h5f | 12 | 4 | 1 | 1 |

Not frozen held-out (no `.frozen`): `PROMPTS.json` = 32-prompt dev suite (r0_smoke, r1..r14, r5b); `SCENES1.json` = s1 house-surface sweep (12 prompts already passing on tabletop, taken from PROMPTS/HELDOUT, x 3 surfaces); `h2rag` = re-run of the frozen HELDOUT2 prompts with the RAG skill library (same prompts, second exposure -> not a clean held-out measurement); `dev` = ad-hoc debugging runs. So the frozen held-out rounds are exactly **h1, h2, h3, h4, h5, h5f** (s1 is not one).
h5 and h5f were only partially run: h5 = 13 runs covering 12 of the 36 HELDOUT5 prompts (MC03 twice, incl. MC03_coder_down = verdict error), h5f = 4 of the 12 HELDOUT5F prompts. The other 24 + 8 frozen prompts have never been run.

### Held-out vs dev (evaluable runs)

| key | runs | distinct prompts | distinct task_descriptions | runs w/ usable dataset (ok/ok_joint) |
|---|---|---|---|---|
| dev suite (r*) | 176 | 23 | 56 | 132 |
| held-out (h1-h5, h5f) | 98 | 97 | 98 | 98 |
| scene sweep (s1) | 21 | 10 | 12 | 21 |
| held-out prompts re-run (h2rag) | 17 | 17 | 17 | 17 |
| dev ad-hoc | 5 | 5 | 5 | 3 |

Distinct evaluable prompts belonging to any frozen held-out set (any round): 98; evaluable in a frozen held-out round itself: 97; dev-only prompts (PROMPTS.json / dev): 25; overlap held-out-round vs dev-round prompts: 1. One HELDOUT5 prompt is textually identical to a HELDOUT2 prompt, hence 98 held-out-round runs -> 97 distinct prompts.

### Per success type (evaluable runs)

| key | runs | distinct prompts | distinct task_descriptions | runs w/ usable dataset (ok/ok_joint) |
|---|---|---|---|---|
| generated | 59 | 27 | 46 | 55 |
| all_in_container | 50 | 21 | 25 | 42 |
| place | 47 | 14 | 15 | 36 |
| place_relative | 39 | 20 | 22 | 35 |
| stack_tower | 23 | 8 | 11 | 19 |
| place_multi | 22 | 6 | 9 | 16 |
| lift | 19 | 6 | 8 | 16 |
| upright | 17 | 5 | 8 | 15 |
| in_drawer | 15 | 6 | 9 | 12 |
| count_in_zone | 14 | 5 | 6 | 13 |
| composite | 9 | 6 | 6 | 9 |
| open_joint | 3 | 3 | 3 | 3 |

Composite sub-types: h2rag/JC4: stack_tower+place; h3/KC13: stack_tower+place_relative; h4/LC5: place_relative+place_relative; r10/B4: place_relative+place_relative; r11/A6: count_in_zone+bystanders_still; r11/B4: place_relative+place_relative; r12/B4: place_relative+place_relative; r8/B4: place_relative+place_relative; s1/S15_A5: place_multi+bystanders_still

`generated` = model-written predicate.py + solver.py (config success.predicate_module / solver_module, all present on disk): 59 runs, 27 distinct prompts; every generated-success run has solver_source generated and vice versa. These rebuild like any other config but the grader is the model's own predicate (validated oracle >=50%, random adversary <=20%).

Built-in success types grouped by family: placement (place, place_relative, place_multi, all_in_container, count_in_zone, in_drawer), stacking (stack_tower), pose (upright, lift), articulation (open_joint), composite.

### Per setting mode (evaluable runs)

| key | runs | distinct prompts | distinct task_descriptions | runs w/ usable dataset (ok/ok_joint) |
|---|---|---|---|---|
| tabletop | 279 | 109 | 149 | 234 |
| house | 38 | 26 | 28 | 37 |

house = config has a `scene:` template (pipeline-chosen with --scene auto in 11 runs, named scene template in 27); tabletop = bare table.

### Per scene builder (evaluable runs)

| key | runs | distinct prompts | distinct task_descriptions | runs w/ usable dataset (ok/ok_joint) |
|---|---|---|---|---|
| tabletop (TableSceneBuilder) | 279 | 109 | 149 | 234 |
| ArchitecTHOR | 10 | 10 | 10 | 10 |
| ProcTHOR | 9 | 8 | 8 | 8 |
| ReplicaCAD_Staging | 7 | 7 | 7 | 7 |
| ReplicaCAD | 6 | 6 | 6 | 6 |
| iTHOR | 4 | 4 | 4 | 4 |
| RoboTHOR | 2 | 2 | 2 | 2 |

### House: room / furniture (evaluable runs)

| key | runs | distinct prompts | distinct task_descriptions | runs w/ usable dataset (ok/ok_joint) |
|---|---|---|---|---|
| dining room / dining table | 18 | 13 | 14 | 17 |
| kitchen / kitchen counter | 11 | 11 | 11 | 11 |
| study / desk | 6 | 6 | 6 | 6 |
| living room / coffee table | 3 | 3 | 3 | 3 |

(room/furniture from result.json `setting` for --scene auto runs, else inferred from the scene template via envs.scene_catalog.infer)

### House scenes (evaluable runs)

| key | runs | distinct prompts | distinct task_descriptions | runs w/ usable dataset (ok/ok_joint) |
|---|---|---|---|---|
| auto_architecthor2_Dining_Table_16_1_106 (ArchitecTHOR) | 4 | 4 | 4 | 4 |
| auto_ithor124_Desk_318_1_27 (iTHOR) | 4 | 4 | 4 | 4 |
| replicacad_apt0_table (ReplicaCAD) | 4 | 4 | 4 | 4 |
| auto_architecthor3_ArchitecTHOR (ArchitecTHOR) | 3 | 3 | 3 | 3 |
| auto_procthor1040_Dining_Table_223_1_27 (ProcTHOR) | 3 | 2 | 2 | 2 |
| auto_replicacad_staging10_kitchen_counter (ReplicaCAD_Staging) | 3 | 3 | 3 | 3 |
| auto_robothor51_Coffee_Table_202_1_29 (RoboTHOR) | 2 | 2 | 2 | 2 |
| auto_procthor11365_Countertop_C_8x8_34 (ProcTHOR) | 2 | 2 | 2 | 2 |
| auto_procthor3308_Desk_313_2_18 (ProcTHOR) | 2 | 2 | 2 | 2 |
| auto_architecthor3_Dining_Table_230_1_28 (ArchitecTHOR) | 2 | 2 | 2 | 2 |
| auto_replicacad_staging20_table_01 (ReplicaCAD_Staging) | 2 | 2 | 2 | 2 |
| auto_procthor3808_Countertop_C_10x6_30 (ProcTHOR) | 1 | 1 | 1 | 1 |
| auto_replicacad4_table_03 (ReplicaCAD) | 1 | 1 | 1 | 1 |
| auto_architecthor6_Dining_Table_203_1_48 (ArchitecTHOR) | 1 | 1 | 1 | 1 |
| auto_replicacad_staging33_table_02 (ReplicaCAD_Staging) | 1 | 1 | 1 | 1 |
| replicacad_apt2_table (ReplicaCAD) | 1 | 1 | 1 | 1 |
| auto_replicacad_staging69_kitchen_counter (ReplicaCAD_Staging) | 1 | 1 | 1 | 1 |
| auto_procthor3308_Countertop_C_8x10_27 (ProcTHOR) | 1 | 1 | 1 | 1 |

### Assets profile (evaluable runs)

| key | runs | distinct prompts | distinct task_descriptions | runs w/ usable dataset (ok/ok_joint) |
|---|---|---|---|---|
| legacy (pre --assets flag) / asset_menu=registry | 288 | 96 | 138 | 242 |
| legacy (pre --assets flag) / asset_menu=none | 18 | 18 | 18 | 18 |
| maniskill / asset_menu=none | 10 | 10 | 10 | 10 |
| full / asset_menu=none | 1 | 1 | 1 | 1 |

`legacy (pre --assets flag)` = run before scripts/e2e.py had --assets (asset catalogue = full registry menu or none); `maniskill` / `full` = h5 / h5f / --scene auto runs.

### Per round (all runs vs evaluable)

| round | kind | runs | evaluable | distinct evaluable prompts | usable datasets | non-evaluable verdicts |
|---|---|---|---|---|---|---|
| dev | dev_adhoc | 14 | 5 | 5 | 3 | scene_failed 3, codegen_failed 3, None 2, refused 1 |
| r0_smoke | dev_suite | 1 | 1 | 1 | 0 |  |
| r1 | dev_suite | 32 | 8 | 8 | 0 | scene_failed 22, no_solver 1, demos_failed 1 |
| r2 | dev_suite | 32 | 9 | 9 | 0 | scene_failed 23 |
| r3 | dev_suite | 32 | 8 | 8 | 0 | refused 10, scene_failed 7, codegen_failed 5, demos_failed 2 |
| r4 | dev_suite | 32 | 9 | 9 | 0 | scene_failed 8, refused 8, codegen_failed 7 |
| r5 | dev_suite | 32 | 9 | 9 | 5 | refused 8, scene_failed 7, codegen_failed 6, demos_failed 2 |
| r6 | dev_suite | 23 | 10 | 10 | 7 | refused 7, scene_failed 3, demos_failed 2, codegen_failed 1 |
| r7 | dev_suite | 32 | 14 | 14 | 14 | refused 8, codegen_failed 5, scene_failed 4, demos_failed 1 |
| r8 | dev_suite | 32 | 15 | 15 | 15 | refused 9, scene_failed 4, codegen_failed 3, demos_failed 1 |
| r9 | dev_suite | 32 | 12 | 12 | 12 | refused 7, scene_failed 6, codegen_failed 5, demos_failed 2 |
| r10 | dev_suite | 32 | 13 | 13 | 13 | refused 7, scene_failed 6, codegen_failed 5, demos_failed 1 |
| r11 | dev_suite | 32 | 17 | 17 | 17 | refused 7, codegen_failed 4, scene_failed 4 |
| r12 | dev_suite | 32 | 16 | 16 | 16 | refused 7, codegen_failed 4, demos_failed 3, scene_failed 1, scene_born_solved 1 |
| r13 | dev_suite | 32 | 17 | 17 | 17 | refused 7, codegen_failed 4, demos_failed 2, scene_failed 2 |
| r14 | dev_suite | 32 | 16 | 16 | 15 | refused 7, scene_failed 4, codegen_failed 3, demos_failed 2 |
| r5b | dev_suite | 8 | 2 | 2 | 1 | codegen_failed 5, scene_failed 1 |
| s1 | scene_sweep | 36 | 21 | 10 | 21 | scene_failed 9, codegen_failed 4, scene_born_solved 1, demos_failed 1 |
| h1 | frozen_heldout | 28 | 13 | 13 | 13 | scene_failed 4, demos_failed 4, refused 4, codegen_failed 3 |
| h2 | frozen_heldout | 28 | 18 | 18 | 18 | codegen_failed 4, refused 3, scene_failed 2, demos_failed 1 |
| h2rag | heldout_rerun | 28 | 17 | 17 | 17 | scene_failed 4, codegen_failed 4, refused 3 |
| h3 | frozen_heldout | 60 | 41 | 41 | 41 | refused 8, codegen_failed 5, demos_failed 3, scene_failed 3 |
| h4 | frozen_heldout | 32 | 18 | 18 | 18 | refused 5, codegen_failed 4, demos_failed 2, scene_failed 2, scene_born_solved 1 |
| h5 | frozen_heldout | 13 | 7 | 7 | 7 | scene_failed 2, demos_failed 1, scene_born_solved 1, error 1, refused 1 |
| h5f | frozen_heldout | 4 | 1 | 1 | 1 | scene_failed 3 |

## Distinct evaluable prompts (dedupe view)

One row per distinct prompt: success type(s), mode(s), number of evaluable runs and the rounds they came from. Pick one run per prompt for a deduplicated eval catalog (e.g. the latest round or the one with a usable dataset).

| # | prompt | success type(s) | mode(s) | evaluable runs | rounds | held-out set |
|---|---|---|---|---|---|---|
| 1 | Catch the ball rolling down the ramp before it reaches the far edge. | generated | tabletop | 9 | dev,r7,r8,r9,r10,r11,r12,r13,r14 | - |
| 2 | Put the banana in the bowl. | all_in_container | house,tabletop | 2 | dev,h3 | HELDOUT3 |
| 3 | Put the lemon to the left of the pear. | place_relative | house | 1 | dev | - |
| 4 | Put the red cube on the green pad. | place | house,tabletop | 19 | dev,r0_smoke,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,s1 | - |
| 5 | Stack the three wooden blocks. | stack_tower | house | 1 | dev | - |
| 6 | Arrange the three cubes in a straight line, evenly spaced. | generated | house,tabletop | 9 | r5,r7,r8,r9,r10,r11,r13,r14,s1 | - |
| 7 | Build a pyramid: three cubes side by side, with one cube resting on top of the middle one. | generated | tabletop | 4 | r9,r10,r13,r14 | - |
| 8 | Lay the long rod across the two blocks so that it bridges them and does not touch the table. | generated | tabletop | 3 | r12,r13,r14 | - |
| 9 | Leave exactly two blocks on the mat and take the others off it. | composite,count_in_zone | tabletop | 10 | r2,r5,r6,r7,r8,r9,r10,r11,r13,r14 | - |
| 10 | Of the fruit on the table, put only the citrus into the basket. | all_in_container,generated | house,tabletop | 8 | r3,r7,r8,r11,r12,r13,s1 | - |
| 11 | Open the drawer and put the small box inside it. | in_drawer | tabletop | 9 | r5,r6,r7,r8,r9,r11,r12,r13,r14 | - |
| 12 | Pick up the mug and set it down on the coaster. | place | tabletop | 13 | r1,r2,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14 | - |
| 13 | Pick up the only sphere on the table. | lift | house,tabletop | 13 | r2,r3,r4,r7,r8,r9,r10,r11,r12,r13,r14,s1 | - |
| 14 | Place the four blocks in a ring around the centre marker, roughly evenly spaced. | generated | tabletop | 5 | r4,r5,r8,r12,r14 | - |
| 15 | Push the red block to the edge of the table but do not let it fall off. | generated | tabletop | 4 | r11,r12,r13,r5b | - |
| 16 | Push the two spheres together until they touch, without putting one on top of the other. | generated | tabletop | 1 | r9 | - |
| 17 | Put all the food into the bowl and nothing else. | all_in_container | tabletop | 3 | r6,r10,r11 | - |
| 18 | Put the object in the box. | all_in_container | tabletop | 12 | r1,r2,r3,r4,r5,r6,r7,r8,r11,r12,r13,r14 | - |
| 19 | Put the screwdriver into the toolbox. | all_in_container | tabletop | 3 | r12,r13,r14 | - |
| 20 | Put the three cans into the crate. | all_in_container | tabletop | 4 | r1,r4,r7,r11 | - |
| 21 | Put the yellow cube between the two white cylinders. | place_relative | house,tabletop | 15 | r1,r2,r3,r5,r6,r7,r8,r10,r11,r12,r13,r14,s1 | - |
| 22 | Set the place: put the fork to the left of the plate and the knife to its right. | composite | tabletop | 4 | r8,r10,r11,r12 | - |
| 23 | Sort the red and the blue cube onto the mat of the matching colour. | composite,place_multi | house,tabletop | 16 | r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,s1 | - |
| 24 | Split the objects into two groups by size, one group on each mat. You decide where the cutoff is. | generated,place_multi | tabletop | 4 | r1,r2,r11,r5b | - |
| 25 | Stack the three cubes with the largest at the bottom and the smallest on top. | stack_tower | house,tabletop | 15 | r1,r2,r3,r4,r6,r7,r8,r9,r10,r11,r12,r13,r14,s1 | - |
| 26 | The bottle is lying on its side. Stand it upright. | upright | house,tabletop | 12 | r3,r4,r6,r7,r8,r9,r10,r12,r13,r14,s1 | - |
| 27 | Arrange the four cubes in a square. | generated | tabletop | 1 | h4 | HELDOUT4 |
| 28 | Arrange the four cubes in a straight line. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 29 | Arrange the three cubes in a circle around the sphere. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 30 | Catch the ball before it falls off the ramp. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 31 | Catch the ball rolling down the ramp. | generated | tabletop | 1 | h4 | HELDOUT4 |
| 32 | Catch the rolling ball. | generated | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 33 | Drop the peach into the bowl. | all_in_container | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 34 | Grab the ball as it rolls down the slope. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 35 | Group the cubes on one side of the table and the spheres on the other side. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 36 | Leave exactly one sphere on the mat. | count_in_zone | tabletop | 1 | h3 | HELDOUT3 |
| 37 | Lift the smallest of the three cubes. | lift | tabletop | 1 | h1 | HELDOUT |
| 38 | Lift the widest box. | lift | tabletop | 1 | h3 | HELDOUT3 |
| 39 | Move every sphere off the orange mat. | count_in_zone | tabletop | 1 | h4 | HELDOUT4 |
| 40 | Move the scissors onto the book. | place | tabletop | 1 | h3 | HELDOUT3 |
| 41 | Move the two red cubes onto the red pad and the blue cube onto the blue pad. | place_multi | tabletop | 1 | h1 | HELDOUT |
| 42 | Move the yellow cube in front of the green cube. | place_relative | tabletop | 1 | h3 | HELDOUT3 |
| 43 | Open the drawer and drop the red cube into it. | in_drawer | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 44 | Open the drawer halfway. | open_joint | tabletop | 1 | h3 | HELDOUT3 |
| 45 | Open the drawer. | open_joint | tabletop | 1 | h4 | HELDOUT4 |
| 46 | Pick up the cylinder that is not blue. | lift | tabletop | 1 | h3 | HELDOUT3 |
| 47 | Pick up the tallest cylinder. | lift | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 48 | Place the baseball in the bowl. | all_in_container | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 49 | Place the green sphere to the left of the red box. | place_relative | tabletop | 1 | h4 | HELDOUT4 |
| 50 | Place the lemon to the left of the mug. | place_relative | tabletop | 1 | h3 | HELDOUT3 |
| 51 | Place the marker pen on the plate. | place | tabletop | 1 | h1 | HELDOUT |
| 52 | Place the orange between the two cans. | place_relative | house | 1 | h4 | HELDOUT4 |
| 53 | Place the red cube at the centre of the triangle formed by the three blue cubes. | generated | tabletop | 1 | h2 | HELDOUT2 |
| 54 | Place the small sphere to the right of the large cube. | place_relative | tabletop | 1 | h3 | HELDOUT3 |
| 55 | Place the two cubes 5 cm apart. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 56 | Place the white block in front of the black block. | place_relative | house,tabletop | 4 | s1,h2,h2rag | HELDOUT2 |
| 57 | Pull out the drawer and put the lemon in it. | in_drawer | tabletop | 1 | h3 | HELDOUT3 |
| 58 | Pull the drawer open. | open_joint | tabletop | 1 | h1 | HELDOUT |
| 59 | Put each cube on the pad of its own colour. | place_multi | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 60 | Put the apple and the lemon into the box, and keep the orange out. | all_in_container | tabletop | 1 | h2 | HELDOUT2 |
| 61 | Put the apple in the bowl. | all_in_container | house | 1 | h5 | HELDOUT5 |
| 62 | Put the apple on the plate. | place | tabletop | 1 | h4 | HELDOUT4 |
| 63 | Put the apple on the red pad and the lemon on the yellow pad. | place_multi | house | 1 | h5 | HELDOUT5 |
| 64 | Put the apple to the right of the mug. | place_relative | tabletop | 1 | h1 | HELDOUT |
| 65 | Put the blue block behind the yellow cylinder. | place_relative | tabletop | 1 | h3 | HELDOUT3 |
| 66 | Put the blue cube between the red block and the green block. | place_relative | house | 1 | h4 | HELDOUT4 |
| 67 | Put the cube between the two spheres. | place_relative | tabletop | 1 | h3 | HELDOUT3 |
| 68 | Put the golf ball between the two cans. | place_relative | tabletop | 1 | h3 | HELDOUT3 |
| 69 | Put the green block behind the red block. | place_relative | tabletop | 1 | h1 | HELDOUT |
| 70 | Put the green cube as far from the robot as possible. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 71 | Put the green cube closer to the robot than the red cube, and the red cube closer to the robot than the blue c | generated | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 72 | Put the green cube in the drawer. | in_drawer | tabletop | 1 | h4 | HELDOUT4 |
| 73 | Put the green cube on top of the yellow cube. | stack_tower | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 74 | Put the lemon in the bowl. | all_in_container | house,tabletop | 3 | s1,h1 | HELDOUT |
| 75 | Put the marker to the left of the roll of tape. | place_relative | house | 1 | h5f | HELDOUT5F |
| 76 | Put the mug to the right of the bowl. | place_relative | tabletop | 1 | h4 | HELDOUT4 |
| 77 | Put the orange cylinder on the purple pad. | place | tabletop | 1 | h3 | HELDOUT3 |
| 78 | Put the peach on the coaster. | place | tabletop | 1 | h3 | HELDOUT3 |
| 79 | Put the pear and the plum in the basket. | all_in_container | tabletop | 1 | h3 | HELDOUT3 |
| 80 | Put the pear to the left of the bowl. | place_relative | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 81 | Put the pink cube on the white pad. | place | tabletop | 1 | h4 | HELDOUT4 |
| 82 | Put the plum between the apple and the pear. | place_relative | house | 1 | h5 | HELDOUT5 |
| 83 | Put the plum into the bowl. | all_in_container | house | 1 | h4 | HELDOUT4 |
| 84 | Put the purple cube onto the orange pad. | place | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 85 | Put the red cube in the drawer. | in_drawer | tabletop | 1 | h3 | HELDOUT3 |
| 86 | Put the red cube so that it touches the green cube. | generated | tabletop | 1 | h4 | HELDOUT4 |
| 87 | Put the small cube into the drawer. | in_drawer | tabletop | 1 | h1 | HELDOUT |
| 88 | Put the small cube on top of the large cube and put a sphere to the left of the stack. | composite | tabletop | 1 | h3 | HELDOUT3 |
| 89 | Put the sponge to the right of the bowl. | place_relative | house | 1 | h5 | HELDOUT5 |
| 90 | Put the strawberry and the lemon into the bowl but not the apple. | all_in_container | tabletop | 1 | h3 | HELDOUT3 |
| 91 | Put the strawberry and the lemon into the bowl. | all_in_container | house | 1 | h5 | HELDOUT5 |
| 92 | Put the strawberry in the mug. | all_in_container | tabletop | 1 | h4 | HELDOUT4 |
| 93 | Put the strawberry into the bowl. | all_in_container | tabletop | 1 | h3 | HELDOUT3 |
| 94 | Put the tennis ball in the box. | all_in_container | tabletop | 1 | h1 | HELDOUT |
| 95 | Put the tennis ball into the mug. | all_in_container | tabletop | 1 | h3 | HELDOUT3 |
| 96 | Put the three cubes in a row with the red one in the middle. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 97 | Put the three spheres in a triangle with sides of about 10 cm. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 98 | Put the toy airplane on the plate. | place | tabletop | 1 | h3 | HELDOUT3 |
| 99 | Put the two blue cubes on either side of the red cube, all in a row. | composite | tabletop | 1 | h4 | HELDOUT4 |
| 100 | Put the two green cubes on the green pad and the red cube on the red pad. | place_multi | tabletop | 1 | h3 | HELDOUT3 |
| 101 | Remove both spheres from the blue mat. | count_in_zone | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 102 | Set the mug on the plate. | place | house,tabletop | 3 | h2,h2rag,h5 | HELDOUT2,HELDOUT5 |
| 103 | Sort the cubes by size from left to right. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 104 | Stack the green block on top of the orange block. | stack_tower | house | 1 | h5 | HELDOUT5 |
| 105 | Stack the red cube on the blue cube. | stack_tower | tabletop | 1 | h1 | HELDOUT |
| 106 | Stack the red, green and blue cubes with red at the bottom and blue on top. | stack_tower | tabletop | 1 | h3 | HELDOUT3 |
| 107 | Stack the yellow cube on top of the purple cube. | stack_tower | house | 1 | h4 | HELDOUT4 |
| 108 | Stand the tipped-over soup can upright. | upright | tabletop | 1 | h3 | HELDOUT3 |
| 109 | Take all the cubes off the grey mat. | count_in_zone | tabletop | 1 | h3 | HELDOUT3 |
| 110 | The can is lying down; stand it up. | upright | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 111 | The soup can has fallen over. Set it upright. | upright | tabletop | 1 | h1 | HELDOUT |
| 112 | The soup can is on its side. Make it stand up. | upright | tabletop | 1 | h4 | HELDOUT4 |
| 113 | Turn the lying soup can upside down. | generated | tabletop | 1 | h3 | HELDOUT3 |
| 114 | 把三个方块叠成一座塔，最大的在最下面。 | stack_tower | tabletop | 1 | h1 | HELDOUT |
| 115 | 把三个方块排成一条直线。 | generated | tabletop | 1 | h3 | HELDOUT3 |
| 116 | 把最小的方块拿起来。 | lift | tabletop | 1 | h3 | HELDOUT3 |
| 117 | 把红色方块放到绿色垫子上。 | place | tabletop | 1 | h1 | HELDOUT |
| 118 | 把绿色方块放到红色垫子上。 | place | house | 1 | h4 | HELDOUT4 |
| 119 | 把绿色方块放在红色方块的左边。 | place_relative | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 120 | 把苹果放进碗里，把香蕉留在外面。 | all_in_container | tabletop | 1 | h3 | HELDOUT3 |
| 121 | 把蓝色的球放进碗里。 | all_in_container | tabletop | 2 | h2,h2rag | HELDOUT2 |
| 122 | 把黄色的圆柱放到蓝色垫子上。 | place | tabletop | 1 | h3 | HELDOUT3 |
| 123 | Stack two of the cubes and put the third cube right next to the stack. | composite | tabletop | 1 | h2rag | HELDOUT2 |

## Test runs (scratch, listed separately -- NOT in e2e_tasks.json)

57 real (non-symlink) e2e result.json under /tmp/claude-0/*/*/scratchpad/ (all in session c860ad8c):

| kind | runs | verdict ok + config resolves |
|---|---|---|
| copy of a lab run (config points into lab runs/) | 29 | 14 |
| genuine new e2e run | 14 | 10 |
| stub (harness test, no real scene) | 7 | 0 |
| more_demos.py part (extra demos of a lab task) | 5 | 5 |
| moved/relocation test (config does not resolve) | 2 | 0 |

Genuine new evaluable test runs (also in `e2e_test_runs.json`, together with the copies / more_demos parts):

- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/handoff/clone/e2e_runs/example/EX01` -- Put the lemon in the bowl. -- all_in_container, house auto_procthor11365_Countertop_C_8x8_34 (ProcTHOR), dataset ok, started 2026-10-01 02:31:31
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/handoff/clone/e2e_runs/example/EX02` -- Put the peach on the plate. -- place, house auto_procthor3308_Countertop_C_8x10_27 (ProcTHOR), dataset ok, started 2026-10-01 02:31:31
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/handoff/clone/e2e_runs/example/EX03` -- Put the plum to the left of the bowl. -- place_relative, house auto_architecthor3_ArchitecTHOR (ArchitecTHOR), dataset ok, started 2026-10-01 02:31:31
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/handoff/clone/e2e_runs/example/EX04` -- Stack the red block on top of the blue block. -- stack_tower, house auto_ithor124_Desk_318_1_27 (iTHOR), dataset ok_joint, started 2026-10-01 02:31:31
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/handoff/clone/e2e_runs/example/EX06` -- 把苹果放到杯子的右边。 -- place_relative, house auto_replicacad_staging13_kitchen_counter (ReplicaCAD_Staging), dataset ok_joint, started 2026-10-01 02:31:31
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/fixcheck/runs/fx1/FX01` -- Put the plum next to the bowl. -- place_relative, house auto_architecthor3_ArchitecTHOR (ArchitecTHOR), dataset ok, started 2026-10-03 21:41:47
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/fixcheck/runs/fx1/FX03` -- Put the strawberry to the right of the plate. -- place_relative, house auto_procthor3308_Countertop_C_8x10_27 (ProcTHOR), dataset ok, started 2026-10-03 21:41:47
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/fixcheck/runs/fx1/FX04` -- Put the lemon in the bowl. -- all_in_container, house auto_procthor11365_Countertop_C_8x8_34 (ProcTHOR), dataset ok, started 2026-10-03 21:41:47
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/fixcheck/runs/fx1/FX05` -- Move the cup so that it is farther from the robot than the bowl. -- generated, house auto_procthor8222_Countertop_L_10x4_14 (ProcTHOR), dataset export_error, started 2026-10-03 21:41:47
- `/tmp/claude-0/-workspace/c860ad8c-d80e-4faf-8bb7-e6d55a5494fb/scratchpad/fixcheck/runs/fx1/FX06` -- Put the peach to the left of the mug. -- place_relative, house auto_procthor11365_Countertop_C_8x8_34 (ProcTHOR), dataset ok, started 2026-10-03 21:41:47

Other genuine scratch runs not evaluable: handoff/clone/e2e_runs/dev/single1 (scene_failed), handoff/clone/e2e_runs/example/EX05 (refused), wiring/run (scene_born_solved), fixcheck/runs/fx1/FX02 (scene_failed)

Copies: `docchk/e2e_runs/h5`, `handoff/port/rg/h5` are copies of lab h5 (configs point into lab runs/); `handoff/port/moved*/oldbox`, `nested/batchA` are relocation tests whose config_path (/data/otherbox/...) does not resolve; `md_test/*` are more_demos.py parts of lab tasks JC3 / MA01 (2 of them, `_hidden` and `moved/p1`, point at a config that no longer exists); `handoff/port/stubruns` are harness stubs (prompts like 'SLEEP forever').
