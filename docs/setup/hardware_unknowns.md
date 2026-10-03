# Unknown hardware parameters (block real execution until filled)
See `configs/robot/real_robot_TEMPLATE.yaml`. Every `UNKNOWN` field must be filled from measurements or the vendor docs:
arm model and control API/rate, TCP definition (T_flange_tcp), gripper model/width/width-feedback, F/T sensor,
speed/acceleration/joint limits, workspace bounds, side RGB-D model/resolutions/depth units/registration/sync,
camera extrinsics (hand-eye calibration), wrist camera, and GPU. A real backend must implement `RobotBackend`
(`src/robot_agent/backends/base.py`) and go through the same contract validation.
