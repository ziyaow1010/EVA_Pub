# X5 cell record (what moves with the cell to a new site)

Checked 2026-12-04, updated 2026-12-05. Everything here belongs to the arm and the gripper, not to the room, and stays valid after a
move as long as nothing is taken apart.

| Part | Record |
|---|---|
| Arm | Topstar (拓斯达) TM004-850-X5, seven joints; X5 controller in a TRI100 cabinet, 192.168.1.6 (the Jetson Thor is 192.168.1.231, one cable); xapipy 3.3.8 (x5.6), API 5.4.10, T 3.3.19.0, M 2.3.5.0, P 4.0.7.0, E 3.217.0.4, K xos_mc36_l_v1.4.1, PLC 5.0.6.0, xmotion v5.6.17, Config 2.1.0 |
| Arm geometry | origin on the J2 (shoulder) axis; shoulder-elbow 385 mm, elbow-J6 375 mm, J6-flange 90 mm (controller FK, 2026-10-08) |
| HOME | joints (deg) [-2.158, -23.384, 2.867, 133.694, 0.195, 75.001, 0.0], gripper open (`home:` in `configs/real/tm004_x5_lab.yaml`) |
| Gripper | DH-Robotics AG-160-95-W-S, S/N 36403869: linkage-type adaptive, stroke 95 mm, 45-160 N per jaw, listed size 184.6 x 162.3 x 67 mm. RS-485 Modbus RTU to the controller's BUS 485 A/B, slave 1, 115200 8N1, send-only (registers: `docs/07-gripper-io` in topstar-x5); position 0 (closed) .. 1000 (open) |
| TCP | 185 mm from the flange on the tool axis, fingers closing along flange y: the closed fingertips (fixed camera at six poses, 2026-12-05: within ±8 mm). A linkage gripper: the open fingertips end 13 mm nearer the flange, at about 172 mm (2026-12-05, at J7 0 and 90 deg) |
| Wrist camera | RealSense D435 on the gripper: 215222078407 since 2026-12-05 (215222079781 before, same bracket and pose: the table checked through it); pose on the flange xyz [-0.08143, 0.03542, 0.00805] m, rpy (xyz) [0.05834, -0.01404, -1.55524] rad (cal_20261204_133255: rims of two bowls seen by both cameras in 10 poses, and the table), kept in `real.cameras.wrist.prior_xyz_m / prior_rpy_rad` |
| Fixed camera | RealSense D555 409122301666 (`rectify: true`: its colour stream is distorted; depth 896x504, fps 15). Its pose belongs to the room: measured again at every site |
| Base plate | the metal plate under the robot's base; travels with the arm. The printed board is laid against its front edge to compare sites (`calibration/board_reference.yaml`) |
| Table height | -244.8 mm by the fixed camera, -243.4 mm through the wrist camera (base frame, 2026-12-05, lab table). Measured again at every site (runbook step 4) |

Known: in the tool-down poses of grasping, the arm's reported TCP is about 25 mm short along base x of where both
cameras see the fingertips; across tilted poses its reported pose is not even consistent (a full board calibration
does not fit: 16.5 px rms). The fixed camera is therefore registered to the arm's TCP with the robot as the target
(`calibration/runbook.md`, step 4b and section 6). Through the wrist camera, heights are right and positions across
the table are about 2.5 cm off against the arm.
