"""Method-facing LIBERO robot backend (robosuite 1.4 / MuJoCo).

Exposes only what a real robot driver would: calibrated RGB-D from the side ("agentview") and wrist cameras,
robot self-state, and closed-loop TCP servoing through LIBERO's default OSC_POSE controller. Environment
construction, success predicates and oracle segmentation belong to the benchmark harness and are never reachable
from here.
"""
from __future__ import annotations

from typing import Any, Dict, Protocol, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.backends.base import RobotBackend
from spar.geometry import T_to_pose, invert_T, make_T, quat_xyzw_to_R
from spar.types import CameraFrame, CameraIntrinsics, CameraStatus, Observation, RobotState

# OSC_POSE default limits in robosuite 1.4 (controllers/config/osc_pose.json): input [-1,1] -> output
OSC_POS_SCALE_M = 0.05
OSC_ROT_SCALE_RAD = 0.5
LIBERO_DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]  # standard LIBERO eval: wait steps with gripper open
PP_OFFSET_PX = (-0.5, -1.0)  # principal-point calibration, see _camera_frame




class LiberoSimHandle(Protocol):
    """What the backend needs from the simulator wrapper (implemented by the benchmark harness)."""
    raw_obs: Dict[str, Any]
    steps: int
    spec: Any  # has .camera and .image_size

    @property
    def sim(self) -> Any: ...

    @property
    def control_period_s(self) -> float: ...

    def step(self, action) -> None: ...


class LiberoBackend(RobotBackend):
    backend_id = "libero"

    def __init__(self, shared: "LiberoSimHandle"):
        self._s = shared
        self._obs_counter = 0

    # -- clocks / calibration -------------------------------------------------------------
    def now(self) -> float:
        return self._s.steps * self._s.control_period_s

    @property
    def control_period_s(self) -> float:
        return self._s.control_period_s

    def T_base_world(self) -> np.ndarray:
        sim = self._s.sim
        bid = sim.model.body_name2id("robot0_base")
        T_world_base = make_T(sim.data.body_xmat[bid].reshape(3, 3), sim.data.body_xpos[bid])
        return invert_T(T_world_base)

    # -- robot self state ------------------------------------------------------------------
    def tcp_T_base(self) -> np.ndarray:
        o = self._s.raw_obs
        T_world_tcp = make_T(quat_xyzw_to_R(o["robot0_eef_quat"]), o["robot0_eef_pos"])  # robosuite quat: xyzw
        return self.T_base_world() @ T_world_tcp

    def gripper_width_m(self) -> float:
        q = self._s.raw_obs["robot0_gripper_qpos"]
        return float(q[0] - q[1])

    def gripper_closing_axis_base(self) -> np.ndarray:
        sim = self._s.sim
        names = [sim.model.body_id2name(i) for i in range(sim.model.nbody)]
        left = [n for n in names if n and n.endswith("leftfinger")]
        right = [n for n in names if n and n.endswith("rightfinger")]
        pl = sim.data.body_xpos[sim.model.body_name2id(left[0])]
        pr = sim.data.body_xpos[sim.model.body_name2id(right[0])]
        v = self.T_base_world()[:3, :3] @ (pl - pr)
        return v / np.linalg.norm(v)

    # -- sensing ---------------------------------------------------------------------------
    def _camera_frame(self, cam: str) -> CameraFrame:
        from robosuite.utils.camera_utils import (get_camera_extrinsic_matrix, get_camera_intrinsic_matrix,
                                                  get_real_depth_map)
        o, sim, n = self._s.raw_obs, self._s.sim, self._s.spec.image_size
        # MuJoCo offscreen images have their origin at the bottom-left: flip rows to standard image layout.
        rgb = np.ascontiguousarray(o[f"{cam}_image"][::-1])
        depth = get_real_depth_map(sim, o[f"{cam}_depth"])[::-1, :, 0].astype(np.float32)
        Kmat = get_camera_intrinsic_matrix(sim, cam, n, n)
        # robosuite returns cx = cy = n/2 (continuous-coordinate convention). For integer pixel indices of the
        # row-flipped image, ray casting against the renderer (scripts/calibrate/check_camera_chain_libero.py,
        # tasks 0 and 5) gives the best fit at cx - 0.5, cy - 1.0: median |depth - raycast| 3.9 mm -> 0.56 mm.
        K = CameraIntrinsics(fx=Kmat[0, 0], fy=Kmat[1, 1], cx=Kmat[0, 2] + PP_OFFSET_PX[0],
                             cy=Kmat[1, 2] + PP_OFFSET_PX[1], width=n, height=n)
        T_world_cam = get_camera_extrinsic_matrix(sim, cam)  # optical frame: x right, y down, z forward
        valid = np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
        return CameraFrame(camera_id=cam, status=CameraStatus.AVAILABLE, timestamp=self.now(), rgb=rgb,
                           rgb_intrinsics=K, depth_m=depth, depth_intrinsics=K, validity_mask=valid,
                           T_base_camera=self.T_base_world() @ T_world_cam,
                           calibration_id=f"libero_model_{cam}")

    def capture_highres(self, camera: str = "side", size_px: int = 1024):
        cam = self._s.spec.camera if camera == "side" else "robot0_eye_in_hand"
        img = self._s.sim.render(camera_name=cam, width=size_px, height=size_px, depth=False)
        return np.ascontiguousarray(img[::-1])  # same row flip as observe()

    def observe(self) -> Observation:
        self._obs_counter += 1
        cams = {"side": self._camera_frame(self._s.spec.camera)}
        try:
            cams["wrist"] = self._camera_frame("robot0_eye_in_hand")
        except Exception:  # wrist is optional; report unavailable instead of fabricating
            cams["wrist"] = CameraFrame(camera_id="robot0_eye_in_hand", status=CameraStatus.UNAVAILABLE,
                                        timestamp=self.now())
        T = self.tcp_T_base()
        robot = RobotState(timestamp=self.now(), q=list(map(float, self._s.raw_obs["robot0_joint_pos"])),
                           tcp_pose=T_to_pose(T), gripper_width_m=self.gripper_width_m(),
                           gripper_closed=self.gripper_width_m() < 0.07)
        return Observation(observation_id=f"obs{self._obs_counter:04d}", timestamp=self.now(),
                           cameras=cams, robot=robot)

    # -- actuation -------------------------------------------------------------------------
    def _osc_action(self, T_target: np.ndarray, gripper_closed: bool, gain: float = 1.0) -> np.ndarray:
        T_world_base = invert_T(self.T_base_world())
        Tt = T_world_base @ T_target
        o = self._s.raw_obs
        dp = Tt[:3, 3] - o["robot0_eef_pos"]
        R_cur = quat_xyzw_to_R(o["robot0_eef_quat"])
        drot = Rotation.from_matrix(Tt[:3, :3] @ R_cur.T).as_rotvec()  # world-frame delta, as OSC expects
        a = np.zeros(7)
        a[:3] = np.clip(gain * dp / OSC_POS_SCALE_M, -1, 1)
        a[3:6] = np.clip(gain * drot / OSC_ROT_SCALE_RAD, -1, 1)
        a[6] = 1.0 if gripper_closed else -1.0
        return a

    def budget_exhausted(self) -> bool:
        b = getattr(self._s, "max_steps", None)
        return b is not None and self._s.steps >= b

    def servo_to(self, T_base_tcp_target, pos_tol_m, rot_tol_rad, max_steps, gripper_closed) -> Tuple[bool, int]:
        for k in range(max_steps):
            if self.budget_exhausted():
                return False, k
            T = self.tcp_T_base()
            pe = np.linalg.norm(T_base_tcp_target[:3, 3] - T[:3, 3])
            re = Rotation.from_matrix(T_base_tcp_target[:3, :3] @ T[:3, :3].T).magnitude()
            if pe < pos_tol_m and re < rot_tol_rad:
                return True, k
            self._s.step(self._osc_action(T_base_tcp_target, gripper_closed))
        return False, max_steps

    def actuate_gripper(self, close: bool, steps: int) -> int:
        T_hold = self.tcp_T_base()
        for k in range(steps):
            if self.budget_exhausted():
                return k
            self._s.step(self._osc_action(T_hold, close))
        return steps
