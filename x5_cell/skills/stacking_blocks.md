---
title: Stacking blocks into a tower
use_when: toy blocks, bricks or other small solid pieces are put on top of each other (a tower, "stack them", "build something with the blocks", one block on another)
---
- What worked on 2026-12-05 (X5, wooden blocks about 3 cm high): a red block at the bottom, then three wooden cubes on it. The tower stood, the cubes slightly staggered. Three placements took 201 s.
- What failed before, on the same day:
  - Big interlocking bricks (studs on top) were placed 3 cm off the brick under them, and fell over beside it, twice.
  - Blocks let go at heights planned "3 cm a block" were dropped from up to 10 cm, and fell off the tower.
- Precision matters more than speed here. Look again and lower slowly. Other tasks stay fast.
- Plan:
  - Pick the biggest, flattest block as the base, and leave it where it is.
  - Use only blocks the gripper reaches pointing down. On the X5 that means at least 30 cm from the base: a block 24-28 cm away had no inverse-kinematics solution.
  - Grip each block from straight above, across its narrow side. Put a hover point directly above every grasp and every place.
  - Name the exact piece when several look alike (colour, shape, studs). The planner once took a sloped red piece for "the red brick with two studs".
- The executor then does this (`spar_real.open_real`, with `look_before_grasp` on):
  - Before each pick, the empty hand goes above the place and the wrist camera looks down. Nothing held hides the target there. The place moves over the middle of the top under it. It looks again from 10 cm above until the middle moves less than 3 mm.
  - At the hover above a block, the wrist camera finds the middle of the block's top. The grasp moves there and the camera looks again, the same way. A block held off-centre lands off-centre.
  - It lets go only once the block rests on the tower. It comes down quickly to 1.5 cm above where the block should meet the top. Then it lowers at 2 mm/s until the joint torques feel the block land, and opens there.
  - On 2026-12-05 the felt landing was 7-9 mm below the height estimated from the camera. That is why letting go "6 mm above the seen top" still dropped blocks.
- The fixed side camera's middles of blocks were up to 3 cm off, more when another piece hid part of a block. Never place a block on another from the side camera's position alone.
