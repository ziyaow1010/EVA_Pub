# ManiSkill spatial benchmark: task catalog for evaluation

Every task that exists in `/workspace/ghsun/000_benchmark/maniskill3-spatial-benchmark` (branch `e2e/local-vlm`) and in the lab's e2e runs, counted from what is on disk on 2026-10-04, so that an agent such as SPAR can be evaluated on them. Machine-readable: `tasks.json` (one entry per task, same keys across groups). The prompt-generated tasks are listed in `e2e_tasks.md`. The full per-source inventories, with every config and demo file found, are under `raw/`.

**Verified** means an oracle (scripted motion-planning solver) has completed the task on that scene and the grader accepted it. Saved demonstrations exist, so the scene builds, the task is solvable with a Panda gripper, and the success check works. **Unverified** means the env or configs exist but no successful demo does. A verified task is not a measured policy success rate. The demo generator keeps successful episodes only.

## How many tasks

| group | what it is | verified | unverified | grader broken |
|---|---|---:|---:|---:|
| task packages (`tasks_agentic/<id>`) | hand-designed task families, 34 capability categories; an episode = a stored scene config + a seed | 61 | 2 | 0 |
| original 13 (`maniskill_mixall_v4`) | the first benchmark set: pick, place, stack, sort; released datasets and a reference π0.5 policy | 13 | 0 | 0 |
| LLM-generated YAML envs (`configs/envs/custom/agentic_*.yml`) | 29 early generated tabletop tasks; never demonstrated | 0 | 26 | 3 |
| asset-kit example (`OpenDrawerFind-v1`) | open a drawer, pick the cube inside | 0 | 1 | 0 |
| e2e prompt-generated (`scripts/e2e.py`) | one prompt → scene + solver + demos; one row per distinct prompt (317 runs) | 123 | 0 | 0 |
| **total** | | **197** | **29** | **3** |

Task packages by verified mode:
- both the bare tabletop and a house surface: 44;
- tabletop only: 14;
- house surface only: 3;
- configs only: 2 (`e1c_sokoban_push`, `w4a_microwave_op`).

Two of the tabletop-only packages are weak oracles: `t9_moving_grasp` succeeded 4/20, and `t9b_sushi_ring` has only a 2/2 smoke run.

Of the 123 e2e prompts, 98 come from the frozen held-out prompt sets (h1–h5, h5f); 97 of them have an evaluable run inside the held-out round itself. 22 were run on a house surface, the rest on the bare tabletop.

Not counted, to avoid double counting:
- the YAML re-implementations of the original 13 (`configs/envs/*.yml`; three of them are broken);
- the five dynamic prototypes `ConveyorPick`, `SushiPick`, `TurntablePlace`, `ChutePick` and `HangingPick`. They are superseded by the packages `t9`, `t9b`, `t10a`, `t11a` and `t12a`;
- the six old prompt templates in `scripts/task_templates.py`, superseded by `t1a`, `t2a`, `t2b`, `t2c`, `t3a` and `t4`;
- the drawer and mirror prototypes;
- the 15 prompts in `tasks/benchmark_tasks.txt` that produced agentic_01–15;
- the 18 "declarative (Route B)" tasks, which are 18 of the 63 packages.

Similar tasks are listed separately but correlate: several agentic YAMLs resemble the original 13 (`overlaps_with` in `tasks.json`), and e2e prompts resemble packages.

## Skills the verified tasks need

A tag is derived from the success types and the scene features. A task can carry several tags. These are coarse tags, not a skill library.

| tag | meaning | packages | original 13 | e2e | total |
|---|---|---:|---:|---:|---:|
| `pick_place` | pick and place (on, in, relative to, into zones) | 42 | 7 | 65 | 114 |
| `varies` | model-written success condition (e2e) | 0 | 0 | 26 | 26 |
| `pick` | pick up / lift a target | 16 | 3 | 6 | 25 |
| `stack` | stack objects | 3 | 5 | 8 | 16 |
| `articulated` | articulated object (drawer, door, balance beam) | 1 | 0 | 9 | 10 |
| `dynamic_realtime` | moving targets, real-time reaction | 7 | 0 | 0 | 7 |
| `active_perception` | look around occluders / change viewpoint | 5 | 0 | 0 | 5 |
| `reorient` | stand an object upright | 0 | 0 | 5 | 5 |
| `avoid_disturbing` | leave the other objects undisturbed | 4 | 0 | 0 | 4 |
| `composite` | several conditions combined (sub-types not recorded in the run summary) | 0 | 0 | 4 | 4 |
| `push_or_lift` | slide or lift pieces (Klotski) | 1 | 0 | 0 | 1 |
| `extract` | ordered extraction (burr puzzle, microwave) | 1 | 0 | 0 | 1 |

## Building an episode

All code paths are in `/workspace/ghsun/000_benchmark/maniskill3-spatial-benchmark`. Run them with the conda env `SB` (`/opt/conda/envs/SB/bin/python`). The robot is always `panda_wristcam`: a Franka Panda with a parallel gripper and a wrist camera.

| group | how |
|---|---|
| task package, config-driven (58) | `cfg = yaml.safe_load(open(config_path))`; `env_id = tasks_agentic.base.export_dataset.register_from_config(cfg)`; `gym.make(env_id, robot_uids=cfg['robot']['uid'], obs_mode=..., control_mode=..., max_episode_steps=cfg['max_episode_steps'])`. `env.reset(seed=s)` draws a new layout. `build.configs` in `tasks.json` lists configs with successful demos. |
| task package with its own env class (`t9`, `t9b`, `t10a`, `t11a`, `t12a`) | `import tasks_agentic.<id>.env`, then `gym.make(<env id>)` (ids in `tasks.json`); see each package's `run_*.py` |
| original 13 | `import mani_skill.envs, envs.custom_envs, envs.new_tasks`, then `gym.make(env_id)`. Never call `register_all_envs('configs/envs/')` first: its YAML copies take over these ids. Reference protocol: 300 steps, seeds 1000–1049 (`docs/PIPELINE.md` §5). |
| agentic YAML | `envs.env_loader.register_all_envs('configs/envs/custom/')`, then `gym.make(env_id)` |
| e2e run | `tools/e2e/e2e_run.Run(run_dir).config` → `register_from_config`, exactly as `tools/e2e/eval_policy.py` does (it rebuilds the scene with the run's env kwargs and evaluates on seeds 100000+) |

Facts a method-side backend (e.g. a SPAR `RobotBackend`) needs:
- **Cameras**: `base_camera` (third-person) and `hand_camera` (wrist). `obs_mode='rgbd'` adds depth; camera intrinsics and extrinsics are in `obs['sensor_param']`. Resolution is set with `sensor_configs=dict(width=..., height=...)`; demos were recorded at 128 px.
- **Frames**: on house surfaces the robot sits metres from the world origin and may be turned. Read the base pose from `env.unwrapped.agent.robot.pose`, never assume `x = -0.615`.
- **Control**: `pd_joint_pos` (demos), `pd_ee_delta_pose` (training data / VLA), `pd_ee_pose` (absolute TCP targets).
- **Isolation**: `step()` info carries only `success` / `fail` (plus `elapsed_steps`). Grader internals (target poses, counters) are only in `env.unwrapped.get_privileged_info()`, which is evaluator-side.
- **State observations leak answers in the dynamic packages** (target coordinates): evaluate with RGB(-D) only.

## Running with SPAR (`examples/maniskill/`)

`examples/maniskill/run_episode.py` and `docs/eval_on_maniskill.md` in this repo take either `--task <SB YAML>` or `--env-id <id> --instruction <text>`. Checked on 2026-10-04 with `sb_tasks.load_task` (registration only, no env built):

| tasks | how | status |
|---|---|---|
| 58 config-driven packages, 123 e2e prompts, 29 agentic YAMLs, OpenDrawerFind | `--task <yaml>`: path in `tasks.json` → `spar.run.path` (for e2e: `config_path` in the run's `result.json`) | all 300 referenced configs parse with `load_env_config`; one of each kind registered |
| `PickCube-v1`, `StackCube-v1` | `--env-id ... --instruction ...` (training instruction in `tasks.json`) | works as is (ManiSkill built-ins) |
| the other 11 of the original 13 | `--env-id`, but they register only after `import envs.custom_envs, envs.new_tasks` | **not registered** by `load_task`'s `--env-id` branch, which imports only `mani_skill.envs`; needs that import added |
| `t9`, `t9b`, `t10a`, `t11a`, `t12a` | `--env-id` after `import tasks_agentic.<id>.env`; no `task_description` in the env, so pass the instruction from the package | **not registered** as is; dynamic targets need real-time reaction, which a sparse plan does not provide |

`spar.agent` in `tasks.json` suggests `SparAgent` when the success condition is a single place / place-relative / container placement with no process, dynamic, articulated or active-perception flag (77 verified tasks), otherwise `OpenAgent` (120). This is a heuristic: `all_in_container` can mean several objects, so read the instruction.

Camera notes from `docs/eval_on_maniskill.md` apply to every task here: give the planner at least 256 px (`--camera-px 256`). On house surfaces, re-run `check_backend.py`: table height and `view_dir_xy` differ from the bare tabletop.

## Gotchas

- **Leaked generator prompts**: 61 configs under `output/enriched/` (in `t1c`, `t2a`, `t2d`, `t3b`, `t4` and `t6`) have the generator's prompt as `task_description`. Use the configs in `build.configs` or filter `output/enriched/`.
- **Process conditions**: 15 packages grade how the task was done, not just the end state. Examples: Hanoi or Sokoban move legality, catch-before-fall latches, and the false-belief event in `t8`. They need the full episode, not a final-state check.
- **Long horizons**: up to 11,340 steps (`e1b` push mode), 8,600 (`e1c`) and 4,200 (`w4a`). Use each config's `max_episode_steps`.
- **Rendering**: `t3b` needs ray tracing (mirrors). Never set `SAPIEN_DISABLE_RAY_TRACING`.
- **Clones lack demos**: package configs are git-tracked but the `.h5` demos are not. On another machine, re-run the oracle (`tasks_agentic.base.demo_gen`) if demos are needed.
- **Original 13**: `PickCube-v1` is graded by ManiSkill's hidden goal point (within 2.5 cm, robot static), not by lifting. For 6 of the 7 Tier 2–4 tasks, the training prompt differs from the reference-eval prompt (both are in `tasks.json`).
- **Broken graders**: `agentic_02` (pyramid graded as a tower), `agentic_24` (targets compared with themselves) and `agentic_29` (cube stacked on a sphere). Exclude them.
- **State in house-scene datasets is in the world frame**: this matters only for a policy that uses state.

## Task packages (63)

Modes: T = verified on the bare tabletop, S = verified on a house surface. Episodes = successful oracle episodes on disk (tabletop / scene).

| task | category | what the robot must do (example instruction) | success | modes | episodes T/S | skills | notes |
|---|---|---|---|---|---|---|---|
| `t1a_occluded_pick` | Active Exploration | pick up the yellow cube | lift | TS | 24/76 | pick, active_perception | active exploration (wrist camera / viewpoint) |
| `t1b_viewpoint_occlusion` | Active Exploration | pick up the yellow cube | lift | S | 0/43 | pick, active_perception | active exploration (wrist camera / viewpoint) |
| `t1c_viewpoint_ambiguity` | Active Exploration | pick up the taller block | lift | TS | 24/24 | pick, active_perception | active exploration (wrist camera / viewpoint); configs under output/enriched/ have a scene-construction prompt as task_description: do not use them |
| `t8_false_belief` | Active Exploration | Pick up the cube that was on the orange mat at the start and put it on the red tray. | history_place | S | 0/48 | pick_place, active_perception | active exploration (wrist camera / viewpoint); scripted mid-episode event; process condition (how, not only the end state, is graded) |
| `e1a_flat_hanoi` | Algorithmic Planning | Move the three-disk tower from the blue source pad to the green destination pad, using the gray pad as auxiliary. Move one disk at a time, never place a larger disk on a smaller disk, and finish in the minimum seven moves. | hanoi | TS | 28/148 | pick_place | process condition (how, not only the end state, is graded) |
| `e1b_klotski_slide` | Algorithmic Planning | slide the red block to the marked exit; pieces may only slide through empty cells | klotski | T | 93/0 | push_or_lift | process condition (how, not only the end state, is graded) |
| `e1c_sokoban_push` | Algorithmic Planning | Push every crate onto a green target pad. Drive the red handled block into a crate to move it one square; a crate only moves away from the block, and never into a wall or another crate. | sokoban | – | 0/0 | push | **unverified**: 7 accepted configs (7 tabletop / 0 scene), no successful trajectory on disk; process condition (how, not only the end state, is graded) |
| `e1d_flat_hanoi_n4` | Algorithmic Planning | Move the four-disk tower from the blue source pad to the green destination pad, using the gray pad as auxiliary. Move one disk at a time, never place a larger disk on a smaller disk, and finish in the minimum fifteen moves. | hanoi | T | 29/0 | pick_place | process condition (how, not only the end state, is graded) |
| `e1e_flat_hanoi_n2` | Algorithmic Planning | Move the two-disk tower from the blue source pad to the green destination pad, using the gray pad as auxiliary. Move one disk at a time, never place a larger disk on a smaller disk, and finish in the minimum three moves. | hanoi | T | 24/0 | pick_place | process condition (how, not only the end state, is graded) |
| `p0c_cuisenaire_length` | Arithmetic Composition | Choose exactly two loose rods whose combined length equals the fixed gray reference rod, and put only those two in the tray. | all_in_container | TS | 3/1 | pick_place |  |
| `w2a_careful_extract` | Careful Manipulation | Move the purple bottle onto the marked tray. If anything else shifts or falls over, the attempt has failed. | place+bystanders_still | TS | 523/12 | pick_place, avoid_disturbing |  |
| `e12a_blueprint_build` | Cross-Modal Grounding | The board behind the blocks shows the structure to build. Build exactly that structure on the table in front of the board, using only the blocks it shows and leaving the others where they are. | place_multi+stack_tower+silhouette_fill | T | 18/0 | pick_place, stack |  |
| `t11a_chute_intercept` | Dynamic Manipulation | Catch the cream parcel on its way down the chute and lift it clear, on the move. | lift | T | 0/0 (oracle 2/2) | pick, dynamic_realtime | dynamic: gravity chute; own env class T11aChuteIntercept-v0 (not config-driven); process condition (how, not only the end state, is graded) |
| `t12a_hanging_phase` | Dynamic Manipulation | Take the blue puck out of its cradle as it comes round, it is still swinging. | lift | T | 0/0 (oracle 8/30) | pick, dynamic_realtime | dynamic: swinging pendulum cradles on a turning hub; own env class T12aHangingPhase-v0 (not config-driven); process condition (how, not only the end state, is graded) |
| `t9_moving_grasp` | Dynamic Manipulation | Grab the blue cube while it rides the conveyor. | lift | T | 0/0 (oracle 4/20) | pick, dynamic_realtime | dynamic: conveyor (belt/ring); own env class T9MovingGrasp-v0 (not config-driven) |
| `t9b_sushi_ring` | Dynamic Manipulation | Lift the green dish off the conveyor. | lift | T | 0/0 (oracle 0/1) | pick, dynamic_realtime | dynamic: conveyor (belt/ring); own env class T9bSushiRing-v0 (not config-driven); process condition (how, not only the end state, is graded) |
| `t3a_counting_pack` | Dynamic Spatial Reasoning | Put two apples into the drop-off zone. | count_in_zone | TS | 35/20 | pick_place, active_perception | active exploration (wrist camera / viewpoint) |
| `t3b_mirror_reasoning` | Dynamic Spatial Reasoning | pick up the fruit that appears on the right in the mirror | lift | TS | 24/24 | pick | needs ray-traced rendering (mirrors); configs under output/enriched/ have a scene-construction prompt as task_description: do not use them |
| `p2a_ramp_upright` | Dynamic Tasks | Put the item that will stand on the marked zone on the ramp there, so it does not roll off. | place | T | 44/0 | pick_place, dynamic_realtime | dynamic: ramp: objects roll/slide (passive physics, no moving machinery) |
| `p2b_ramp_triage` | Dynamic Tasks | Put the items that are already sitting the way a marked spot on the ramp shows onto those spots. Anything that would have to be turned over first goes on the two marked spots in the set-aside area, and anything that would just roll off goes in the bin. | all_in_container+place_multi+place+bystanders_still | T | 61/0 | pick_place, avoid_disturbing, dynamic_realtime | dynamic: ramp: objects roll/slide (passive physics, no moving machinery) |
| `t7_incline_stability` | Dynamic Tasks | Pick up the block that would slide down the ramp. | lift | S | 0/48 | pick |  |
| `e2a_burr_extract` | Embodied Puzzle Reasoning | Exactly one stick of this wooden puzzle lock will come straight up and out without moving the others. Work out which one it is, lift it clear, and set it down on the grey tray. | place+bystanders_still+extract_sequence | T | 142/0 | pick_place, avoid_disturbing, extract | process condition (how, not only the end state, is graded) |
| `p0h_missing_piece_verdict` | Feasibility & Metacognition | The fixed row should continue red-blue-red-blue, so its missing fourth piece must be blue. Check the two available candidates. Lift the green verdict token if completion is possible; lift the red verdict token if it is impossible. | lift | TS | 3/2 | pick |  |
| `g1a_gomoku_win` | Game Reasoning | Pick up the spare black stone from the small stand beside the board and place it on the empty board point where black completes five in a row. | place | TS | 543/369 | pick_place |  |
| `g2a_chess_mate` | Game Reasoning | White is to move and can checkmate black in one move. Pick up the white piece that delivers the mate and set it down on the square where it gives checkmate. | place | T | 254/0 | pick_place |  |
| `e3a_symmetry_complete` | Geometric Reasoning | Complete the mirror symmetry across the gray center line with the loose blue cube. | place | TS | 5/1 | pick_place |  |
| `a6f_pattern_continue` | Induction | Continue the red-blue-red-blue pattern in the empty end position. | place | TS | 4/3 | pick_place |  |
| `p0g_fewshot_rule_apply` | Induction & Analogy | The two fixed pairs demonstrate one three-color cycle: red becomes blue and blue becomes green. Apply the same cycle to each loose query token by placing it on the pad colored as its output. | place_multi | TS | 2/1 | pick_place |  |
| `p1a_balance_scale` | Interactive Measurement | One of those two blocks is heavier than the other. Put the heavier one in the red zone. They look identical, so weigh them on the scale first. | place+joint_in_range+history_place+count_in_zone | T | 66/0 | pick_place, articulated | articulated: balance_scale; process condition (how, not only the end state, is graded) |
| `t10a_turntable_frame` | Language–Spatial Alignment | Rearrange the dishes so the blue dish sits to the left of the red dish. "left" is measured on the rotating platter, which carries the arrangement round with it. | place_relative | T | 0/0 (oracle 25/30) | pick_place, dynamic_realtime | dynamic: turntable; own env class T10aTurntableFrame-v0 (not config-driven); process condition (how, not only the end state, is graded) |
| `t6_object_frame_place` | Language–Spatial Alignment | Put the purple cube behind the lion figure, on the side away from the face of the lion figure, from the lion figure's own point of view. | place_relative | TS | 24/24 | pick_place | configs under output/enriched/ have a scene-construction prompt as task_description: do not use them |
| `e11a_table_setting` | Long Horizon | Set two places: put a plate at each seat and a spoon to the right of each plate. | place_multi | TS | 4/3 | pick_place |  |
| `p0e_graph_peg_choice` | Lookahead & Deadlock Avoidance | This five-hole line starts occupied-empty-occupied-occupied-empty. Make the only legal first jump that does not lead to a dead end: move the jumping peg into the empty hole and place the jumped peg on the dark recycle pad. | place_multi | TS | 2/1 | pick_place |  |
| `e10a_metric_place` | Metric Estimation | Put the red ball 12 cm in front of the gray post. | place | TS | 4/3 | pick_place |  |
| `e10b_distance_compare` | Metric Estimation | Pick up the block closest to the yellow post. | lift | TS | 4/2 | pick |  |
| `p0d_matchstick_transform` | Minimal Transformation | Move the one loose orange matchstick to the only missing edge so that the figure becomes two complete adjacent squares. Move no fixed stick. | place | TS | 2/1 | pick_place |  |
| `a6d_copy_setting` | Pairing | Copy the sample: place the loose cup behind the target anchor and its spoon to the cup's left. | place_relative | TS | 5/3 | pick_place |  |
| `a6g_shadow_match` | Pairing | Match the small and large blocks to their same-sized shadow pads. | place_multi | TS | 4/1 | pick_place |  |
| `t4_size_order_stack` | Physical Spatial Reasoning | Stack all the cylinders into one stable tower with the widest at the bottom and the narrowest on top. | stack_tower | TS | 22/28 | stack | configs under output/enriched/ have a scene-construction prompt as task_description: do not use them |
| `p0a_flat_tower_of_london` | Planning & Executive Function | Solve the flat Tower of London in the minimum number of moves. The left, center, and right tracks have 3, 2, and 1 slots; only move the highest occupied token of a track. Finish with red on the center track's first slot, and green then blue on the left track's first two slots. | slot_plan | TS | 2/1 | pick_place | process condition (how, not only the end state, is graded) |
| `p0f_single_buffer_rearrange` | Planning & Working Memory | Rearrange the row from red-green-blue-yellow-empty to yellow-red-green-blue-empty. You may move only one token at a time into the single empty gray slot, and must use the minimum number of moves. | slot_plan | TS | 1/1 | pick_place | process condition (how, not only the end state, is graded) |
| `w0a_indirect_request` | Pragmatics | This screw is loose. Could you help? | place | TS | 4/1 | pick_place |  |
| `w1a_tool_inference` | Pragmatics | The screws on this cabinet hinge keep backing out and the door sags. Put the tool I need for that on the marked area. | place_multi | TS | 30/16 | pick_place |  |
| `a6b_one_each` | Quantity | Place one cookie on each of the two animal mats; leave the spare cookie. | count_in_zone | TS | 4/6 | pick_place |  |
| `p0b_embodied_dccs` | Rule Switching & Inhibition | The old game sorted red to the left and blue to the right. The rule has changed: cubes go left and cylinders go right. Apply only the new rule to the red cylinder; leave the other three pieces where they are. | all_in_container | TS | 3/1 | pick_place |  |
| `m5a_find_difference` | Search & Compare | Compare the two rows and pick up the one object in the lower row that does not match its partner. | lift | TS | 4/1 | pick |  |
| `a6a_property_select` | Select & Fetch | Pick up the only small green object; ignore the larger green objects. | lift | TS | 4/4 | pick |  |
| `a6e_size_seriation` | Sequence & Procedure | Place the blocks from smallest to largest on the three spots, starting near the yellow flag. | place_multi | TS | 3/3 | pick_place |  |
| `m1a_checklist_pack` | Sequence & Procedure | Pack the red cube, the blue ball, and the yellow cylinder in the box. | all_in_container | TS | 5/1 | pick_place |  |
| `w4a_microwave_op` | Sequence & Procedure | Put the plate of food in the microwave, ready to heat. | place+joint_in_range+extract_sequence | – | 0/0 | pick_place, articulated, extract | **unverified**: 9 accepted configs (5 tabletop / 4 scene), no successful trajectory on disk; articulated: microwave; process condition (how, not only the end state, is graded) |
| `w5a_make_sandwich` | Sequence & Procedure | Make me a ham and cheese sandwich with what's on the table. | stack_tower+bystanders_still | TS | 52/103 | stack, avoid_disturbing |  |
| `a6c_bulk_collect` | Sort & Assign | Move every blue block into the box; leave the metal can outside. | all_in_container | TS | 4/1 | pick_place |  |
| `a9a_logic_sort` | Sort & Assign | Put all blue spheres in the box, but leave blue cubes and red spheres outside. | all_in_container | TS | 5/1 | pick_place |  |
| `t2a_spatial_relation_place` | Static Spatial Relations | Put the yellow cube between the white can and the black cylinder, from the robot's perspective. | place_relative | TS | 24/12 | pick_place | configs under output/enriched/ have a scene-construction prompt as task_description: do not use them |
| `t2b_perspective_size` | Static Spatial Relations | Pick up whichever of the two brick red blocks is farther from the camera. | lift | TS | 24/24 | pick |  |
| `t2c_shape_formation` | Static Spatial Relations | Arrange the orange, green and purple cubes into a triangle with three equal sides: the orange and green cubes form the base and the purple cube sits at the apex, on the far side of the base away from the robot. Leave the blue cube where it is. | place_relative+place_multi | TS | 24/24 | pick_place |  |
| `t2d_shape_matching` | Static Spatial Relations | Put the ball into the container whose opening matches its shape. | all_in_container | TS | 24/24 | pick_place | configs under output/enriched/ have a scene-construction prompt as task_description: do not use them |
| `e4a_arithmetic_quantity` | Symbolic Language | Put 2 + 2 blocks in the box. | count_in_zone | TS | 4/2 | pick_place |  |
| `e4b_referring_chain` | Symbolic Language | Lift the block in front of the sphere that is right of the green post. | lift | TS | 5/3 | pick |  |
| `e4c_conditional_branch` | Symbolic Language | If exactly two yellow tokens are present, lift the green cube; otherwise lift the red cube. | lift | TS | 4/1 | pick |  |
| `w3a_desk_setup` | Tool Use & Assembly | Set this desk up so someone can sit down and work at it. | place | TS | 76/12 | pick_place |  |
| `w3b_ram_insert` | Tool Use & Assembly | Install the RAM stick into the motherboard's memory slot. | place | TS | 52/24 | pick_place |  |
| `w3c_cable_connect` | Tool Use & Assembly | Connect both cables to the back of the display: the HDMI cable and the power cable, each into the socket it fits. | place | TS | 54/10 | pick_place |  |

## Original 13 (13)

Reference: π0.5 `maniskill_mixall_v4`, step 29999, 50 episodes, seeds 1000–1049, 300 steps.

| env id | tier | instruction (training) | success | reference success | dataset |
|---|---|---|---|---|---|
| `PickCube-v1` | 1 | pick up the red cube | ManiSkill built-in: \|\|cube - goal_site\|\| <= 0.025 AND robot static (agent.is_static(0.2)). goal_site is a randomly sampled 3-D point and is HIDDEN from the  | 86% | s1ghhh/maniskill3-pickcube-v4 |
| `StackCube-v1` | 1 | stack the red cube on top of the green cube | ManiSkill built-in: cubeA xy within \|half_size_xy\|+5mm of cubeB, z offset = 2*half_size +/-5mm, cubeA static, not grasped. | 84% | s1ghhh/maniskill3-stackcube-v4 |
| `Scene2_SelectTarget-v1` | 1 | pick up the red cube | red cube z > 0.08 m. | 100% | s1ghhh/maniskill3-scene2-selecttarget-v4 |
| `Scene3_PickAndPlace-v1` | 1 | pick and place the red cube on the green target | 3-D distance(cube, goal_marker) < 0.04 AND cube z < 0.06 (resting on table). | 94% | s1ghhh/maniskill3-scene3-pickandplace-v4 |
| `Scene4_ClutterPick-v1` | 1 | pick up the red cube from the cluttered table | target_red z > 0.08 m. | 96% | s1ghhh/maniskill3-scene4-clutterpick-v4 |
| `Scene5_StackCubes-v1` | 1 | stack the blue cube on top of the red cube | xy(blue, red) < 0.03 AND 0.03 < z_blue - z_red < 0.08. | 100% | s1ghhh/maniskill3-scene5-stackcubes-v4 |
| `StackThree-v1` | 2 | stack all three cubes into a tower: place green on red, then blue on green | green on red AND blue on green, each: xy < 0.03, 0.03 < dz < 0.08. | 60% | s1ghhh/maniskill3-stackthree-v4 |
| `SortTwoBins-v1` | 2 | sort 2 colored cubes into matching colored zones | each cube xy-dist to its zone < 0.04 AND z < 0.06. | 92% | s1ghhh/maniskill3-sorttwobins-v4 |
| `ClearTable-v1` | 2 | pick up 3 objects and place them all into the tray | all three cubes xy-dist to tray centre < 0.08 (no height check). | 4% | s1ghhh/maniskill3-cleartable-v4 |
| `BuildPyramid-v1` | 3 | build a pyramid: 2 cubes on bottom, 1 on top | red within 0.03 of goal_left (-0.025,0), green within 0.03 of goal_right (0.025,0), blue xy within 0.03 of their midpoint, 0.03 < z_blue - z_red < 0.08. | 10% | s1ghhh/maniskill3-buildpyramid-v4 |
| `SortThreeBins-v1` | 3 | sort 3 colored cubes into 3 matching colored zones | each cube xy-dist to its zone < 0.04 AND z < 0.06. | 2% | s1ghhh/maniskill3-sortthreebins-v4 |
| `SortAndStack-v1` | 4 | sort 4 cubes by color into 2 groups and stack each | red1 xy<0.04 of red zone AND red2 on red1 (xy<0.03, 0.03<dz<0.08); same for blue1/blue2. NOTE: specific cube identities (red1 vs red2, slightly different shades | 0% | s1ghhh/maniskill3-sortandstack-v4 |
| `ClearObstacleAndPick-v1` | 4 | move 2 obstacles aside then pick the hidden target | target z > 0.08 m (obstacle displacement is NOT graded). | 56% | s1ghhh/maniskill3-clearobstacleandpick-v4 |

## LLM-generated YAML envs (29) and asset-kit example (1)

None of these has demos. They register and build from YAML. Treat them as unverified.

| env id | instruction | success | status |
|---|---|---|---|
| `Agentic_arrange_3_cubes_red_blue_green-v0` | Arrange 3 cubes (red, blue, green) in a horizontal line from left to right in that exact color order. | place_multi: red_cube->red_goal, blue_cube->blue_goal, green_cube->green_goal (each < 0.04). Since 2026-09-29 place_multi/stack_tower also r | unverified |
| `Agentic_build_a_pyramid_with_2_cubes_o-v0` | Build a pyramid with 2 cubes on the bottom row and 1 cube on top. Each position is marked with a translucent goal marker. Add a distractor s | stack_tower bottom->top: bottom_left_cube > bottom_right_cube > top_cube (xy<0.025, z_gap [0.03, 0.08]). Since 2026-09-29 place_multi/stack_ | broken_grader |
| `Agentic_pick_the_smallest_cube_from_a-v0` | pick the smallest cube from a table with 5 cubes of different sizes, all in shades of green | lift: smallest_green_cube z > 0.08 | unverified |
| `Agentic_pick_up_2_red_cubes_and_place-v0` | pick up the two red cubes and place them both into the green container zone, with three nearby blue cube distractors | place_multi: red_cube_1->green_container_zone, red_cube_2->green_container_zone (each < 0.04). Since 2026-09-29 place_multi/stack_tower also | unverified |
| `Agentic_pick_up_the_only_sphere_from_a-v0` | Pick up the only sphere from a table with 4 cubes of various colors. | lift: target_sphere z > 0.08 | unverified |
| `Agentic_pick_up_the_red_cube_from_a_ta-v0` | Pick up the red cube from a table with 3 blue cubes of similar size. | lift: red_cube z > 0.08 | unverified |
| `Agentic_pick_up_the_small_green_sphere-v0` | Pick up the small green sphere that is partially hidden behind the large white obstacle cube. | lift: green_sphere z > 0.08 | unverified |
| `Agentic_pick_up_the_small_orange_spher-v0` | Pick up the small orange sphere from a very cluttered table with 6 other objects including an orange cube, a red sphere, and a yellow cylind | lift: orange_sphere z > 0.08 | unverified |
| `Agentic_pick_up_the_yellow_cube_and_pl-v0` | Pick up the yellow cube and place it on the blue target zone on the other side of the table. | place: yellow_cube within 0.04 of blue_target_zone, resting (z < 0.05) | unverified |
| `Agentic_place_the_red_cube_exactly_bet-v0` | Place the red cube exactly between the blue cube and the green cube. | place: red_cube within 0.04 of midpoint_goal, resting (z < 0.05) | unverified |
| `Agentic_sort_3_colored_cubes_red_blue-v0` | Sort 3 colored cubes (red, blue, yellow) into their matching colored goal zones arranged in a row. | place_multi: red_cube->red_zone, blue_cube->blue_zone, yellow_cube->yellow_zone (each < 0.04). Since 2026-09-29 place_multi/stack_tower also | unverified |
| `Agentic_sort_4_colored_cubes_red_green-v0` | Sort 4 colored cubes (red, green, blue, yellow) into 4 matching colored goal zones. | place_multi: red_cube->red_zone, green_cube->green_zone, blue_cube->blue_zone, yellow_cube->yellow_zone (each < 0.04). Since 2026-09-29 plac | unverified |
| `Agentic_stack_3_cubes_in_order_red_bot-v0` | Stack 3 cubes in order (red bottom, blue middle, green top). Scatter 3 distractor spheres of similar colors nearby. | stack_tower bottom->top: red_cube_bottom > blue_cube_middle > green_cube_top (xy<0.025, z_gap [0.03, 0.08]). Since 2026-09-29 place_multi/st | unverified |
| `Agentic_stack_4_cubes_in_a_tower_red_g-v0` | Stack 4 cubes in a tower (red, green, blue, yellow from bottom to top). Place 2 obstacle cylinders near the stacking area. | stack_tower bottom->top: red_cube > green_cube > blue_cube > yellow_cube (xy<0.025, z_gap [0.03, 0.08]). Since 2026-09-29 place_multi/stack_ | unverified |
| `Agentic_stack_the_blue_cube_on_top_of-v0` | Stack the blue cube on top of the red cube. Add 2 distractor spheres nearby. | stack: blue_cube on red_cube (xy<0.025, dz [0.03, 0.08]) | unverified |
| `Agentic_pick_and_place_the_target_obje-v0` | pick and place the target objects by distinguishing their shapes while ignoring distractors | place_multi: red_cube_target->cube_goal, blue_sphere_target->sphere_goal (each < 0.04). Since 2026-09-29 place_multi/stack_tower also requir | unverified |
| `Agentic_pick_the_red_sphere_from_a_tab-v0` | pick the red sphere from a table packed with 7 other objects: 2 cubes, 2 cylinders, 2 spheres, and 1 box, all in different colors | lift: red_sphere z > 0.08 | unverified |
| `Agentic_pick_up_the_cube_that_is_close-v0` | Pick up the cube that is closest to the robot gripper. There are 4 cubes on the table. | lift: cube_front_right z > 0.08 | unverified |
| `Agentic_pick_up_the_cube_that_is_not_b-v0` | pick up the cube that is not blue; there are 3 blue cubes and 1 red cube on the table | lift: red_cube z > 0.08 | unverified |
| `Agentic_pick_up_the_larger_of_the_two_-v0` | Pick up the larger of the two red cubes. One cube is close and small, the other is far away but actually bigger. Add distractors. | lift: large_red_cube z > 0.08 | unverified |
| `Agentic_sort_all_spheres_to_the_left_z-v0` | sort all spheres to the left zone and all cubes to the right zone | place_multi: sphere_1->left_zone, sphere_2->left_zone, cube_1->right_zone, cube_2->right_zone (each < 0.04). Since 2026-09-29 place_multi/st | unverified |
| `Agentic_stack_4_cubes_in_the_specific_-v0` | stack 4 cubes in the specific order yellow on bottom, red next, blue next, green on top, with obstacles between them | stack_tower bottom->top: yellow_cube > red_cube > blue_cube > green_cube (xy<0.025, z_gap [0.03, 0.08]). Since 2026-09-29 place_multi/stack_ | unverified |
| `Agentic_build_a_t-shape:_place_3_cubes-v0` | Build a T-shape: place 3 cubes in a horizontal row, then stack 1 cube on top of the center cube. Each bottom position has a goal marker. | composite AND[place_multi: left_bottom_cube->left_goal_marker, center_bottom_cube->center_goal_marker, right_bottom_cube->right_goal_marker  | unverified |
| `Agentic_build_an_l-shape_on_the_table:-v0` | Build an L-shape on the table: place 2 cubes side by side in a horizontal row, then stack 1 cube on top of the rightmost cube. | composite AND[place_multi: left_base_cube->left_base_cube, right_base_cube->right_base_cube (each < 0.04); stack: top_cube on right_base_cub | broken_grader |
| `Agentic_pick_the_only_green_sphere_fro-v0` | pick the only green sphere from a densely packed cluster of 8 small mixed objects on the table | lift: green_sphere_target z > 0.08 | unverified |
| `Agentic_pick_the_red_cube_from_behind_-v0` | Pick the red cube from behind 2 obstacle cylinders and place it on a goal zone on the other side of the table. | place: red_cube within 0.04 of goal_zone, resting (z < 0.05) | unverified |
| `Agentic_place_2_cubes_red_and_blue_o-v0` | Place 2 cubes (red and blue) onto a green platform, then stack a yellow cube on top of the red cube. | composite AND[place_multi: red_cube->green_platform, blue_cube->green_platform (each < 0.04); stack: yellow_cube on red_cube (xy<0.025, dz [ | unverified |
| `Agentic_place_the_red_cube_on_the_left-v0` | Place the red cube on the left goal zone and the blue cube on the right goal zone. Then stack the green cube on top of the red cube. | composite AND[place_multi: red_cube->left_goal_zone, blue_cube->right_goal_zone (each < 0.04); stack: green_cube on red_cube (xy<0.025, dz [ | unverified |
| `Agentic_sort_2_spheres_into_goal_zones-v0` | Sort 2 spheres into goal zones, then stack a cube on top of one of the placed spheres. Add distractor objects. | composite AND[place_multi: red_sphere->red_zone, blue_sphere->blue_zone (each < 0.04); stack: green_cube on red_sphere (xy<0.025, dz [0.03,  | broken_grader |
| `OpenDrawerFind-v1` | open the drawer and pick up the red cube | lift: red_cube z > 0.08 (drawer opening itself not graded) | unverified |

## e2e prompt-generated tasks (123 prompts)

By success type:

| success type | prompts |
|---|---:|
| `generated` | 26 |
| `all_in_container` | 21 |
| `place_relative` | 20 |
| `place` | 14 |
| `stack_tower` | 8 |
| `lift` | 6 |
| `in_drawer` | 6 |
| `upright` | 5 |
| `place_multi` | 5 |
| `count_in_zone` | 5 |
| `composite` | 4 |
| `open_joint` | 3 |

The full list, with a representative run per prompt, is in `e2e_tasks.md`. The run directories are only on the lab machine (`/workspace/ghsun/000_benchmark/0929_localvlm/runs`); each needs `result.json`, its config and, for model-written tasks, `predicate.py`.

## Files

| file | content |
|---|---|
| `tasks.json` | `meta` (counts) + `tasks`: one entry per task. Keys: `id`, `group`, `category`, `instruction_example`, `success_types`, `condition`, `status`, `verified_modes`, `skills`, `flags`, `build` (how to construct it), plus group-specific evidence |
| `e2e_tasks.md` | the 123 e2e prompts, one row each |
| `raw/packages.json`, `raw/packages_notes.md` | the full package inventory (every config and demo file, doc-vs-disk discrepancies) |
| `raw/legacy.json`, `raw/legacy_notes.md` | the original 13, YAML envs, prototypes, templates, with overlaps and why each is or is not counted |
| `raw/e2e_runs.json`, `raw/e2e_notes.md` | all 317 evaluable e2e runs and the per-round / held-out breakdown |
