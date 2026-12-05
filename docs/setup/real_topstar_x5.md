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
- The gripper opens along the flange's y axis; the TCP is 18.5 cm from the flange, where the closed fingertips
  are (was 17 cm until 2026-12-04, about where the open ones end: the grasps closed 1.5 cm lower than planned).
  See `x5_cell/cell_record.md`.
- A `ComRecv` (gripper read) raises controller alarm 301 "队列插入指令失败": the driver never reads the gripper.

## Cell record and calibration

The X5 cell's reference material is in `x5_cell/` (start with `x5_cell/README.md`): the hardware record (arm,
gripper, TCP, cameras and their poses), the calibration runbook for a new site, the board reference at the base
plate, the printable boards and the site log.
