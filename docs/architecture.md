# Architecture

## Control flow (`spar.agent.SparAgent.run`)
1. **Observe** the scene (side RGB-D, wrist RGB-D, robot state) and remember the start pose as home.
2. **Plan** — one planner call returns a `SemanticPlan`: every object it sees (id, description, role, point,
   box) and typed skill calls. Plans containing metric fields are rejected. The planner gets a 1024 px render
   of the side view and its image coordinates are mapped back to camera pixels.
3. **Locate** — `PromptLocator` turns a point into the above-support depth region containing it, and a box into
   the union of depth regions mostly inside it (a basket's walls and liner are separate regions).
4. **Attempt loop**5. **Attempt loop** (`agent.closed_loop.max_attempts`):
   - **Ground** both targets from the side view (`GeometricGrounder`): grasp pose with collision-checked and
     clearance-checked yaw candidates; container centre and rim height.
   - **Look** (`agent.active_perception`) when the object is tall, occluded, or ungraspable from the side view:
     the `look` skill puts the wrist camera above the target and the grasp is re-estimated from that view.
   - **Relocate** (`agent.recovery`) when every grasp candidate is blocked: the blocking depth region is grasped and
     moved to a free table spot, then both targets are re-grounded.
   - **Compile and execute** the `pick_place` contract.
   - **Verify** from sensors. Outcomes: success claimed (or unverified when the object is hidden in the container),
     retry (empty grasp, dropped object, unreachable, or object seen outside the container), or final failure.
   - **Retry**: go home, re-observe, re-seed the target (model planners re-plan on the new image; otherwise the
     last 3D estimate or the drop location is projected into the new image and checked by height).

## Module boundaries
- `spar` is the method. It sees RGB-D, calibration, robot state and the instruction.
- `spar_bench` is the benchmark harness. It builds LIBERO, holds the evaluator (LIBERO's BDDL predicate) and the
  oracle segmenter, and records `success`. The agent returns only its own claim (`claimed_success`).
- A different target source is injected through the `TargetLocator` protocol (`SparAgent(locator=...)`).

## Planners
All planners implement `plan(task_id, instruction, observation) -> SemanticPlan`. Model planners share the prompt,
the output schema and its validation (`spar.planning.vlm.VLMPlanner`) and differ only in how they reach the model:
`ClaudeAPIPlanner` uses the Anthropic SDK; `ClaudeCodePlanner` calls the Claude Code CLI in headless mode with
`--json-schema`, passing images as files (it must run with a local-disk working directory); `OpenAICompatPlanner`
posts to any OpenAI-compatible endpoint, e.g. an open VLM served by vLLM (`scripts/slurm/job_vlm.sbatch`).

## Cost accounting
`trace["usage"]` accumulates every model call (count, latency, tokens, cost) and the number of wrist looks.
Each attempt records its skill segments, control steps and timing. `spar report` aggregates them per method.

## Calibration facts measured on LIBERO
- robosuite intrinsics need a principal-point offset of (-0.5, -1.0) px for row-flipped integer-indexed images
  (`scripts/calibrate/check_camera_chain_libero.py`: side camera 3.9 mm → 0.56 mm; wrist camera 0.06 mm).
- Side-view grasp centres are biased about 1 cm along the viewing direction for tall objects; the wrist look
  removes it.
- Gripper occupancy comes from the PandaGripper collision meshes (`configs/robot/libero_panda.yaml`).
