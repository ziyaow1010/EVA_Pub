# X5 cell: site log

One row per calibration at a site (runbook step 7). Compare a new site with the earlier rows: the board against
its reference, the table height and the fingertip check should repeat, and only the fixed camera's pose should
change.

| Date | Site | Calibration | Board vs reference | Table z, fixed / wrist (mm) | Fingertips (mm, base) | Fixed camera at (m) | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-05 | lab | cal_20261205_160355 (side-only 153700 + step 4b: fixed camera moved [-26.2, -1.2, 0] mm) | the reference | -244.8 / -243.4 | before 4b: 34 [+29.6, +11.2, +11.6] (open, HOME); after: across the view +1.8, +1.5, -3.8, +1.1 | [0.305, 0.641, 0.129] | wrist D435 215222078407 with the 12-03 pose; the full board calibration failed (runbook section 6) |
| 2026-12-09 | Atlanta booth | cal_20261209_095214 (side-only 094342 + step 4b at 3 points: fixed camera moved [+2.3, +15.0, 0] mm across its view + hover check: 25 mm along its view, [-24.8, +3.2, 0] mm) | board laid elsewhere (186 mm away, turned -44 deg): not compared | -184.1 / -183.3 (table tilted 2.4 deg against the base) | before 4b: 37 [+30.7, -15.5, +12.5]; 4b at HOME, P1, P2: [+28..31, -17..-20, +1..4], spread 1.5 mm | [0.806, -0.209, 0.270] | base plate turned 45 deg to the table: HOME J1 -45; 4b points turned by -45 and raised for the table (P3 at x 0.106 outside the workspace, P4-P5 skipped); the X5's +25 mm TCP offset along base +x lies along this camera's view, so 4b could not take it: hover 3 cm over a block, operator's eye 1-2 cm then 1 cm outward, camera moved 25 mm along its view, then on the block; workspace floor raised to z -0.179 |
