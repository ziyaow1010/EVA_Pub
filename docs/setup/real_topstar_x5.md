# Real cell on a Topstar (拓斯达) TM004-850-X5

The same real-robot stack as the UFACTORY 850 cell (`docs/setup/real_robot.md`): agents, skills, one-pass,
open agent, parcels, RSI. Only the arm's driver and the cell's parameters differ; no agent or skill code changed.

## How

`spar.backends.x5_xarm.X5XArmAPI` presents the X5 controller (Topstar's `xapi` SDK) as the subset of UFACTORY's
`XArmAPI` the stack uses: `set_position`, `set_servo_angle`, `get_position`, `get_servo_angle`,
`get_inverse_kinematics`, gripper calls, enable / error handling. `XArmBackend` runs on it unchanged.
`spar_real.cell.connect_arm` picks it when the cell config has a `real.x5:` section.

| xArm | X5 mapping |
|---|---|
| pose mm / rad, roll-pitch-yaw about fixed axes | X5 pose mm / deg, same convention (converted) |
| `tcp_offset` | zero: commanded in the flange frame; SPAR's TCP (`real.arm.tcp_in_flange_m`) is applied in software |
| 6 joints | 7 joints (J7 = `e1`); a Cartesian move keeps the arm angle (the redundancy); a 6-joint `set_servo_angle` keeps the J7 that was read with those six |
| speed mm/s, rad/s | vel % from `x5.full_linear_speed_mm_s` / `full_joint_speed_rad_s` at the global `x5.speed_percent`, capped at 100 % |
| blended moves (`radius`, `wait=False`) | stopping moves that wait for arrival |
| error 22 (pose unreachable, cleared) | no IK solution, outside `x5.joint_limits_deg` (minus a margin), or a joint jump > `x5.max_joint_change_deg`: refused before moving |
| other errors (fault latched) | a controller alarm or a dropped servo enable during a move (the arm is stopped); an e-stop alarm is never reset here |
| xArm Gripper pulses 0..850 | DH-Robotics gripper on RS-485 (Modbus RTU, send-only Lua `ComSend`) 0..1000; no feedback: a closed gripper reports `x5.gripper_held_pulse` |

## Files

- `configs/real/tm004_x5_lab.yaml`: the cell (IP, TCP 0.17 m, camera serial, scene bounds, `x5:` settings, home).
- `configs/robot/tm004_850_x5_dh_gripper.yaml`: workspace, gripper occupancy, reach.
- `configs/skills/pick_place_tm004_x5.yaml`: as the UF850's with a 30 s segment budget (the X5 is slower).
- `configs/experiments/tm004_x5_*.yaml`, `configs/rsi/tm004_x5_*.yaml`: copies of the `uf850_*` ones with only
  those three references changed.

## Use

```bash
# the Topstar SDK wheel (Python 3.10, aarch64): topstar-x5/sdk/python-aarch64/xapi-3.3.8-cp310-cp310-linux_aarch64.whl
spar-real status --config configs/experiments/tm004_x5_open_onepass_claude_code.yaml     # nothing moves
spar-real run    --config configs/experiments/tm004_x5_open_onepass_claude_code.yaml "put the tape on the other tape"
```

The camera calibration (`calibration/tm004_x5_lab.yaml`, not in git) must exist; `spar-real calibrate` measures it.

## Cell facts (2026-11-25)

- Controller 192.168.1.6, xmotion v5.6.17, xapi 3.3.8; system mode 3 (MANUAL) moves under API control.
- J4 is refused at 135.3 deg by the controller (URDF: 140): `x5.joint_limits_deg` has 137.5.
- 20 % x 20 % is about 4 mm/s: `full_linear_speed_mm_s` 100 is rough; measure before relying on mm/s.
- The gripper opens along the flange's y axis; the open fingers end 18.5 cm from the flange (was 17 cm until
  2026-12-04: every grasp went 1.5 cm lower than planned). See the cell record below.
- A `ComRecv` (gripper read) raises controller alarm 301 "队列插入指令失败": the driver never reads the gripper.

## Cell record (what moves with the cell to a new site)

Checked 2026-12-04. Everything here belongs to the arm and the gripper, not to the room, and stays valid after a
move as long as nothing is taken apart.

| Part | Record |
|---|---|
| Arm | Topstar (拓斯达) TM004-850-X5, seven joints; X5 controller in a TRI100 cabinet, 192.168.1.6 (the Jetson Thor is 192.168.1.231, one cable); xapipy 3.3.8 (x5.6), API 5.4.10, T 3.3.19.0, M 2.3.5.0, P 4.0.7.0, E 3.217.0.4, K xos_mc36_l_v1.4.1, PLC 5.0.6.0, xmotion v5.6.17, Config 2.1.0 |
| Arm geometry | origin on the J2 (shoulder) axis; shoulder-elbow 385 mm, elbow-J6 375 mm, J6-flange 90 mm (controller FK, 2026-10-08) |
| HOME | joints (deg) [-2.158, -23.384, 2.867, 133.694, 0.195, 75.001, 0.0], gripper open (`home:` in `configs/real/tm004_x5_lab.yaml`) |
| Gripper | DH-Robotics AG-160-95-W-S, S/N 36403869: linkage-type adaptive, stroke 95 mm, 45-160 N per jaw, listed size 184.6 x 162.3 x 67 mm. RS-485 Modbus RTU to the controller's BUS 485 A/B, slave 1, 115200 8N1, send-only (registers: `docs/07-gripper-io` in topstar-x5); position 0 (closed) .. 1000 (open) |
| TCP | the open fingers' ends, 185 mm from the flange on the tool axis, fingers closing along flange y (side camera 2026-12-04, 18.2-18.5 cm; agrees with the listed 184.6 mm). While closing, the fingertips move further from the flange (linkage): not measured yet |
| Wrist camera | RealSense D435 on the gripper: 215222078407 since 2026-12-05 (215222079781 before, same bracket and pose: the table checked through it); pose on the flange xyz [-0.08143, 0.03542, 0.00805] m, rpy (xyz) [0.05834, -0.01404, -1.55524] rad (cal_20261204_133255: rims of two bowls seen by both cameras in 10 poses, and the table), kept in `real.cameras.wrist.prior_xyz_m / prior_rpy_rad` |
| Fixed camera | RealSense D555 409122301666 (`rectify: true`: its colour stream is distorted; depth 896x504, fps 15). Its pose belongs to the room: measured again at every site |

Known uncertainty: through the wrist camera's pose above, the table reads 2.5-5 mm higher than the -0.245 m the
fixed camera's calibration of 2026-12-03 used (fixed from fingertips picked by hand in its image). Grasp depths
near the table are good to about 5 mm.

## Moving the cell to a new site

1. Mount the arm, connect the controller (192.168.1.6) and the Thor, and check: `spar-real status --config ...`
   (alarms, joints, both cameras). If the gripper or its camera bracket was taken apart, the wrist camera's pose
   is gone: run the full board calibration (`spar-real calibrate`, moves) instead of step 3.
2. Put the arm at HOME and set up the fixed camera so that it sees the table in front of the robot and the gripper
   at HOME.
3. Fixed camera only, nothing moves (about a minute):
   print `docs/setup/calibration_board/board_Letter_75mm.pdf` (US Letter; `board_A4_80mm.pdf` for A4), at actual
   size if the printer allows. A printer that scales the page is fine: the wrist camera measures the printed size
   (it keeps the nominal size when it measures within 1.5 %, a 100 % print); a ruler is more accurate: measure the
   left edge of the left marker to the right edge of the right one and add `--board-width-mm <mm>`. Glue the sheet
   flat on stiff card or foam board (no curl, no gloss), and lay it flat on the
   table under the wrist camera (at HOME it sees about x 0.13-0.39 m, y -0.20..0.29 m in front of the base) where
   the fixed camera sees it too, then
   `spar-real calibrate --config configs/experiments/tm004_x5_open_onepass_claude_code.yaml --side-only --force`.
   It keeps the wrist camera's pose (from the calibration file, else the config), locates the board through it,
   places the fixed camera from its view of the same board, measures the fixed camera's depth bias, and writes
   the calibration file (the old one is kept next to it as `tm004_x5_lab_<id>.yaml`). It reports the table
   height from both cameras (they should agree within ~5 mm) and where the fixed camera sees the fingertips
   against where the arm puts them (should be within ~15 mm).
4. Measure the new table height into `real.arm.scene_bounds_m` and the robot config's comments if it changed
   (both cameras report it in step 3), and redo everything marked SCENE-SPECIFIC in `configs/real/tm004_x5_lab.yaml`
   (parcel drop point, ...).
5. The voice demo reads `CAL=` in `Voice_CC/demo_x5/run_task.sh` and refuses a calibration older than
   `VOICE_CAL_DAYS` days.

The markerless calibration (`--markerless`, no board) needs three separate objects that the wrist camera sees
whole at HOME; in this cell's room of 2026-12-03 it either found too few or matched the wrong ones (1-8 cm and one
144 deg error over ten captures), so use the board.

