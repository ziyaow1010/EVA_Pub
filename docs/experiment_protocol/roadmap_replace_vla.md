# Roadmap: can sparse-contract agents replace VLA/WAM?

Status as of 2026-10-03: LIBERO-Object, oracle segmentation, rule agent, 1 skill (pick_place).
Dev v3: 17/20 done episodes succeeded (2 correct refusals, 1 collision). Parameters were tuned on this split.
This is a pipeline check, not a result.

## What "replace" has to mean (falsifiable)
1. **OOD generalisation**: under object, layout, language and camera perturbations, success clearly above
   fine-tuned VLAs (π0.5, OpenVLA-OFT) and a WAM (DreamZero), with zero task demos.
2. **No loss in-distribution**: on standard LIBERO (all four suites), within a pre-registered non-inferiority margin
   of the VLAs trained on 50 demos/task.
3. **Coverage**: the share of LIBERO-Goal / LIBERO-10 tasks a frozen skill library can express, and the cost
   (engineer-hours) of each added skill, compared with the demo-collection and fine-tuning cost of a VLA.
4. **Efficiency**: big-model calls and GPU-seconds per episode, as a function of horizon (calls ∝ stages, not steps).
5. **Real robot**: the same claims on hardware with novel objects. Simulation alone does not support "replace".

If (1) holds but (2) or (3) does not, the honest claim is "complementary". That is still publishable, but it is not "replace".

## Where VLAs are strong (we must answer each one)
| VLA strength | Our answer | Skill / mechanism |
|---|---|---|
| articulated objects (drawers, cabinets, stove knobs) | ground handle + axis from depth; constrained motion | S5 pull_handle, S6 rotate (axis grounding G1) |
| contact (push, press, wipe) | contact point + normal + force/stop criterion | S3 push, S4 press, S7 wipe |
| non-top-down / cluttered grasps | 6-DoF grasp candidates + collision filter (started: yaw candidates) | grounding G1 |
| closed-loop correction | local feedback in skills + event-triggered replanning | C (hierarchical events) |
| fine precision (insertion) | wrist-camera re-grounding just before contact | G2 |
| deformables / dynamics | out of scope for the frozen library; report as a boundary (E7) | — |

## LIBERO coverage plan (suite → skills needed)
- libero_object: pick_place ✔
- libero_spatial: pick_place + relational grounding ("the bowl next to the plate"): VLM pointing + relation check
- libero_goal: open/close drawer (S5), turn on stove (S6 / press), put on plate / on top of cabinet (pick_place with
  support region), push plate (S3), put wine bottle on rack (pick_place with oriented place)
- libero_10: compositions of the above, plus event-triggered replanning

## Order of work (each step gated by evidence)
1. Replace the oracle: Claude VLM pointing + open-vocabulary segmentation (needs API key + GPU). Re-run dev.
2. Run the π0.5 LIBERO checkpoint (openpi) on the same episodes: protocol sanity check and a speed/compute baseline.
3. LIBERO-PRO perturbation splits: our method vs π0.5, frozen code, held-out init states.
4. Skills S5/S6/S3 → libero_goal; measure coverage and per-skill engineering hours.
5. libero_10 long-horizon: agent calls vs horizon curve; event feedback ablation.
6. Real robot (hardware still unknown, see docs/setup/hardware_unknowns.md).

## Resources needed tomorrow
- VLM API key (Claude; plus one other provider for the A11 ablation later)
- GPU via srun (1× L40S is enough for segmentation and π0.5 inference)
- Network access to clone LIBERO-PRO and openpi, and to download the π0.5 LIBERO checkpoint

## Thesis upgrade (2026-10-03): skill flywheel vs data flywheel
The VLA scaling argument is "more demos → more coverage". Our counterpart is a **self-evolving agent**: it grows the
skill/grounding library from structured failures, using no demos.
- The manual loop on 2026-10-03 is the template to automate: P0 bias → diagnostic → principal-point calibration;
  hand collision (contact dump) → collision filter; finger clearance < error → uncertainty-aware candidate check.
- Loop: run on the evolve split → structured failures (sim-privileged diagnostics allowed offline only, and reported)
  → evolver agent proposes code/param changes inside the skill-contract framework → regression on the evolve split
  plus unit tests → accept only if it improves with no regression → freeze → evaluate on held-out task families,
  LIBERO-PRO, and the real robot.
- Headline figure: success/coverage on held-out task families vs cost (VLA: #demos + GPU-h; ours: evolution rounds,
  tokens, sim-h, 0 demos).
- Must-haves: evolve/val/test split at the task-family level and frozen before any evolution; evolved skills
  sim-verified before hardware; contact and articulated families covered, not just pick-place;
  related-work delta vs Voyager / Eureka / RoboGen / GenSim stated explicitly.
