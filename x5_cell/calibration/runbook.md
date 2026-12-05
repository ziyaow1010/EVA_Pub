# X5 cell: calibrating at a new site (runbook)

For the operator and for Claude at the cell. When every check passes it takes about 15 minutes: 10 to set up the
camera and the sheet, 1 for the calibration (nothing moves), a few to read the checks and log the site. Each check
below gives the value that passes and the value measured in the lab on 2026-12-05. When a check fails, the table
says what to do, so no diagnosis has to start from scratch.

Everything that stays with the arm (models, TCP, wrist camera pose, HOME) is in `x5_cell/cell_record.md`. The
only thing that belongs to the room is the fixed (side) camera's pose. Paths below are from the repository root.

Commands assume `cd SPAR_voice` with the venv and `PYTHONPATH=src`, and
`CFG=configs/experiments/tm004_x5_open_onepass_claude_code.yaml`.

## 0. Bring from the lab

- The arm, the controller cabinet, and **the robot's metal base plate**. The board reference depends on the plate.
- **The printed board sheet used for the reference.** Its markers are 72.4 mm. Keep it flat (in a folder, or glued
  to card); a reprint scales differently. Spare: `x5_cell/calibration/board_Letter_75mm.pdf`.
- The D555 fixed camera (409122301666) with its clamp or tripod, and its USB-C cable. The D435 wrist camera stays
  on the gripper: do not take the gripper or the camera bracket apart. If they were taken apart, step 5 sends you to
  the full board calibration.
- The Jetson Thor and the single Ethernet cable: X5 controller 192.168.1.6, Thor 192.168.1.231.
- A ruler.

## 1. Connect and check (nothing moves)

```bash
spar-real cameras                 # 215222078407 (wrist D435) and 409122301666 (fixed D555)
spar-real status --config $CFG    # the controller answers, no alarm, joints at HOME
```

If the arm is not at HOME, bring it there (`home:` joints in `configs/real/tm004_x5_lab.yaml`).

## 2. Set up the fixed camera

It must see three things:

- the table in front of the robot;
- the board's place by the plate (step 3);
- the gripper at HOME. Better still if it also sees the flange: in the lab view only the fingers were in the image,
  and the flange was cut off at the top.

Distance: 0.6-0.9 m from the board, 30-50 cm above the table, looking down 30-40 deg. The lab pose on 2026-12-05
was [0.331, 0.642, 0.129] m in the base frame (in front of the robot to its left), looking along
[0.07, -0.82, -0.57]. A different view is fine: its pose is measured in step 4.

## 3. Lay the sheet at its place (arm at HOME)

These are the `placement:` words of `x5_cell/calibration/board_reference.yaml`:

- landscape across the robot, flat on the table;
- the long edge with the printed ruler line pushed against the front edge of the base plate;
- markers 0-1-2 in the row farther from the robot, marker 0 on the robot's left (+y);
- the sheet's centre about 13 mm right of the robot's axis.

## 4. Calibrate the fixed camera (nothing moves, about a minute)

```bash
spar-real calibrate --config $CFG --side-only --force
```

The command does the following:

- keeps the wrist camera's pose;
- finds the board through the wrist camera;
- places the fixed camera from its own view of the same board;
- takes both cameras' board tilt from their depth;
- measures the fixed camera's depth bias;
- writes `calibration/tm004_x5_lab.yaml`, keeping the previous file next to it.

Read its lines against this table:

| Line in the output | Passes | Lab, 2026-12-05 |
|---|---|---|
| `printed size ... markers` | 72.4 mm with the reference sheet | 72.4 mm |
| `tilt from the wrist / fixed camera's depth: corrected by` | below 1.5 deg each | 1.06 / 0.09 deg |
| `table: z ... by the fixed camera, ... by the wrist camera` | the two within 5 mm | -244.8 / -243.4 mm |
| `board against its reference` | within 5 mm across, 5 mm in height, 1 deg | (recorded here) |
| `check against the robot: ... fingertips N mm` | below 15 mm | 34 mm, known: section 6 |

## 5. When a check fails

| Failed check | Cause and what to do |
|---|---|
| fewer than 2 markers in a camera | Check that the sheet is where step 3 says and the arm is at HOME. Re-aim the fixed camera. |
| printed size not 72.4 mm | Another print. It still works: the wrist camera measures it, or pass `--board-width-mm` measured with the ruler. The reference comparison then carries a few mm of error. |
| tilt correction above 3 deg (`image only`) | The sheet is not flat (curled, on a cable). Flatten it and repeat. |
| the two table heights differ by more than 5 mm | The sheet is not flat, or the fixed camera is too far or too oblique. Move the camera nearer and repeat. |
| board against its reference above 5 mm / 1 deg | First check the sheet against step 3's words and repeat. Still off: the wrist camera moved on the gripper, or the arm's HOME differs. Run the full board calibration: `spar-real calibrate --config $CFG` (moves; plan, then the operator's yes). Then record a new reference (step 7). |
| fingertips above 15 mm | Look at `spar-real snapshot` first. With the lab's offset, about [+25, -7, 0] mm, see section 6. Anything else: the fixed camera or the arm changed, so investigate before running tasks. |

## 6. Known: the arm's offset against the cameras (2026-12-05)

The fixed camera sees the fingertips about 25 mm further along base +x than the arm reports its TCP. Grasps planned
from the cameras would land about 2.5 cm off along x.

| Measurement | Result |
|---|---|
| J7 turned 90 deg at HOME | the offset stayed in the base frame: not the gripper's mounting |
| closed fingertips at HOME and at four points above the table (x 0.30, y -0.15..0.15, z -0.15/-0.20) | x offset +23..+28 mm everywhere |
| y offset | about -7 mm after removing the near-face bias: the camera sees only the fingers' near face |
| z offset | the closed fingertips within ±8 mm of the 185 mm TCP |
| the robot's pedestal (Link1 cylinder sections) in the fixed camera's depth | centre within 4 mm of the base origin |

So the cameras agree with the robot's base, and the arm's reported TCP is off by about 2.5 cm. The arm-side cause
(joint offsets or link lengths in the controller's model) is not identified.

- **Fix (pending the operator's yes):** run the full board calibration. It solves the wrist camera and the board in
  the arm's own reported frame, which is the frame grasps are commanded in.
- **Then:** repeat the five-point check and record a new board reference. The check moves the arm and asks first:
  `python -m spar_real.fingertips --config $CFG`.
- **Until then:** step 4's fingertip check reads about 30 mm in this cell.

Gripper measured on the same day: the closed fingertips reach 13 mm further from the flange than the open ones (a
linkage gripper). The TCP of 185 mm is the closed fingertips, and the open ones end at about 172 mm.

## 7. Record the site

1. Add a row to `x5_cell/calibration/site_log.md`: date, site, calibration id, the step-4 values, the fixed
   camera's position.
2. Only after a full board calibration, or a change of plate or sheet, record a new board reference. This keeps the
   `placement:` words:
   `spar-real calibrate --config $CFG --side-only --force --record-board-reference`
3. Redo everything marked SCENE-SPECIFIC in `configs/real/tm004_x5_lab.yaml` (drop points, table bounds). The table
   height is the step-4 value.
4. The voice demo: `CAL=` in `Voice_CC/demo_x5/run_task.sh`. It refuses a calibration older than `VOICE_CAL_DAYS`
   days.
5. Commit the log row (and the reference, if new) to the branch.

## Why the board reference works

The plate travels with the arm, and the sheet is always laid at the same place against it. So the sheet's pose in
the robot's base frame belongs to the cell, not to the room. If the board lands where it did in the lab, then the
plate, HOME and the wrist camera on the gripper are unchanged, and everything measured through them carries over;
only the fixed camera is new.

It does not check the gripper's geometry or the arm against the cameras: that is the fingertip check.

The board's tilt comes from the depth, not from the marker corners. From one view the corners gave it 1.06 deg
wrong (wrist camera, 36 cm), and that put the fixed camera 1-2 cm off at the gripper.

The markerless calibration (`--markerless`, no board) needs three separate objects that the wrist camera sees whole
at HOME. In the room of 2026-12-03 it found too few or matched the wrong ones (1-8 cm and one 144 deg error over
ten captures), so use the board.
