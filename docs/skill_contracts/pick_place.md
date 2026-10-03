# pick_place contract (also `pick` and `place`)
- Key poses from the agent/grounding layer: `pick`, `place`. `pose_count = 2`.
- Internal segments, all logged as events and counted as cost: open, pre_grasp (+approach_clearance), descend, close,
  grasp_check (finger gap > empty_grasp_width), lift (transport height), transport, lower, release, retreat.
- Preconditions: gripper empty, both groundings `ok`, observation fresh (`max_observation_age_s`), poses inside the workspace.
- Postconditions checked by the method's verifier: the re-grounded object centre lies inside the container footprint.
- Failure codes: `empty_grasp`, `object_dropped`, `unreachable`, `out_of_workspace`, `stale_observation`, `invalid_command`.
  A grounding failure (ambiguous / insufficient_depth / stale / unsupported) is never executed.
- Local retry budget: 1 (re-open, re-approach, re-grasp). Further recovery needs the agent.
- Parameters are in `configs/skills/pick_place.yaml`. They are development placeholders for LIBERO and are not validated for hardware.

`pick` uses the segments up to lift and leaves the object in the gripper. `place` needs the held object's
`object_bottom_below_tcp_m` and orientation from the pick and runs transport, lower, release, retreat.
Print all contracts with `spar skills`.
