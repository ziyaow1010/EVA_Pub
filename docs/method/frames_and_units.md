# Frames, units, conventions
- Units: m, s, rad. Quaternions: **xyzw**. Transforms: `T_target_source` maps source coordinates into target.
- `base` = the robot base frame. In LIBERO this is the `robot0_base` body, and `T_base_world` is read from the robot model.
- Camera optical frame: x right, y down, z forward. LIBERO/MuJoCo images are flipped vertically
  (`[::-1]`) into the standard top-left layout before intrinsics are applied. Depth is converted to metres with
  `robosuite.utils.camera_utils.get_real_depth_map`, and its z-depth is registered to the RGB optical frame.
- Masks live in RGB pixels. They are resampled to the depth grid through intrinsics, never by naive pixel scaling.
- TCP: robosuite `grip_site`, the point between the fingertip pads. The finger closing axis is measured from finger body positions.
- `pick` pose: the TCP at grasp. Its height is top − grasp_depth, kept above the support surface plus a clearance.
  Its yaw is the smallest rotation that puts the closing axis across the object's visible minor axis.
- `place` pose: the TCP at release. Height = container rim + (held object bottom below TCP) + release clearance.
  The TCP is never sent to the container floor.
