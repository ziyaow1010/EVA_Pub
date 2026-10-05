"""SPAR on ManiSkill3: simulator handle (harness side) and method-facing robot backend.

Same split as spar_bench/libero/env.py:
- ManiSkillSim     : holds the gym env, the last raw observation and the last `info` (harness only; `info` carries
                     the evaluator's `success`, so it must never reach the agent)
- ManiSkillBackend : implements spar.backends.RobotBackend from sensor data, camera calibration and robot self-state
                     only, and drives the arm with ManiSkill's `pd_ee_delta_pose` controller

Conventions measured on ManiSkill 3.0.1 / Panda (see docs/eval_on_maniskill.md):
- depth is int16 in millimetres; images are already in top-left layout (no row flip as in robosuite)
- sensor_param: intrinsic_cv (3x3), extrinsic_cv (3x4, world -> OpenCV camera)
- poses are wxyz; the TCP link `panda_hand_tcp` has z = approach, y = finger closing axis (SPAR's tool convention)
- gripper action +1 = open, -1 = closed (the opposite of robosuite); width = sum of the two finger joints
- pd_ee_delta_pose rotation: an action v rotates the TCP by -v (base-aligned axes), so the backend sends -delta
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from spar.backends.base import RobotBackend
from spar.geometry import T_to_pose, invert_T
from spar.types import CameraFrame, CameraIntrinsics, CameraStatus, Observation, RobotState

GRIPPER_OPEN, GRIPPER_CLOSED = 1.0, -1.0


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def _pose_T(pose) -> np.ndarray:
    """ManiSkill Pose (batched, wxyz) -> 4x4 of env 0."""
    return _np(pose.to_transformation_matrix())[0].astype(float)


class ManiSkillSim:
    """Harness-side wrapper: steps the env, counts control steps, keeps the last info. Never give it to the agent."""

    def __init__(self, env, side_camera: str = "base_camera", wrist_camera: Optional[str] = "hand_camera",
                 max_steps: Optional[int] = None, settle_steps: int = 10):
        self.env = env
        self.side_camera, self.wrist_camera = side_camera, wrist_camera
        self.budget = max_steps
        self.settle_steps = settle_steps
        self.raw_obs: Dict[str, Any] = {}
        self.last_info: Dict[str, Any] = {}
        self.success_once = False
        self.steps = 0
        self.max_steps: Optional[int] = None
        self.start_step = 0
        self.video = None  # optional examples/maniskill/video.EpisodeVideo, set by the harness after reset

    @property
    def unwrapped(self):
        return self.env.unwrapped

    @property
    def control_period_s(self) -> float:
        return 1.0 / float(self.unwrapped.control_freq)

    def reset(self, seed: int):
        self.raw_obs, self.last_info = self.env.reset(seed=seed)
        self.steps, self.max_steps, self.success_once, self.video = 0, None, False, None
        hold = np.zeros(self.env.action_space.shape[-1], dtype=np.float32)
        hold[-1] = GRIPPER_OPEN
        for _ in range(self.settle_steps):
            self.step(hold)
        self.success_once = False  # a scene that starts solved is the harness's problem, not a success
        self.start_step = self.steps
        self.max_steps = None if self.budget is None else self.steps + self.budget

    def step(self, action):
        self.raw_obs, _, _, _, self.last_info = self.env.step(np.asarray(action, dtype=np.float32))
        self.steps += 1
        self.success_once |= bool(_np(self.last_info.get("success", False)).any())
        if self.video is not None:
            self.video.frame(self.raw_obs, self.side_camera, self.wrist_camera, self.steps - self.start_step,
                             self.budget)


class ManiSkillEvaluatorPort:
    """Evaluator-only access to the task's own success flag."""

    def __init__(self, sim: ManiSkillSim):
        self._s = sim

    def success(self) -> bool:
        """Success at the end of the episode (the state the agent left the scene in)."""
        return bool(_np(self._s.last_info.get("success", False)).any())

    def success_once(self) -> bool:
        """Success reached at any control step (ManiSkill's `success_once` convention)."""
        return self._s.success_once

    def details(self) -> Dict[str, Any]:
        """The grader's own diagnostics for the last step (e.g. move / violation counters of process-graded tasks),
        for the episode record only. maniskill3-spatial-benchmark keeps them off `info` (PrivilegedInfoMixin)."""
        get = getattr(self._s.unwrapped, "get_privileged_info", None)
        if get is None:
            return {}
        out = {}
        for k, v in (get() or {}).items():
            v = _np(v)
            out[k] = v.reshape(-1)[0].item() if v.size == 1 else v.tolist()
        return out


class ManiSkillBackend(RobotBackend):
    """Method-facing robot. Reads only sensor_data / sensor_param and the robot's own state."""

    backend_id = "maniskill"

    def __init__(self, sim: ManiSkillSim, max_step_m: float = 0.02, max_step_rad: float = 0.1,
                 hires_camera: Optional[str] = None):
        self._s = sim
        self.max_step_m, self.max_step_rad = max_step_m, max_step_rad
        self.hires_camera = hires_camera  # optional extra RGB sensor at the side camera's pose, for the planner
        arm = sim.unwrapped.agent.controller.configs["arm"]
        if not str(sim.unwrapped.control_mode).startswith("pd_ee_delta_pose"):
            raise ValueError("ManiSkillBackend drives the arm with control_mode='pd_ee_delta_pose'")
        self._pos_lim, self._rot_lim = float(arm.pos_upper), float(arm.rot_upper)
        self._obs_counter = 0

    # -- clocks / calibration ---------------------------------------------------------------
    def now(self) -> float:
        return self._s.steps * self._s.control_period_s

    @property
    def control_period_s(self) -> float:
        return self._s.control_period_s

    def T_base_world(self) -> np.ndarray:
        return invert_T(_pose_T(self._s.unwrapped.agent.robot.pose))

    # -- robot self state -------------------------------------------------------------------
    def tcp_T_base(self) -> np.ndarray:
        return self.T_base_world() @ _pose_T(self._s.unwrapped.agent.tcp.pose)

    def _qpos(self) -> np.ndarray:
        return _np(self._s.unwrapped.agent.robot.get_qpos())[0]

    def gripper_width_m(self) -> float:
        q = self._qpos()
        return float(q[-2] + q[-1])

    # -- sensing ----------------------------------------------------------------------------
    def _camera_frame(self, cam: str) -> CameraFrame:
        o = self._s.raw_obs
        rgb = np.ascontiguousarray(_np(o["sensor_data"][cam]["rgb"])[0][..., :3]).astype(np.uint8)
        depth = _np(o["sensor_data"][cam]["depth"])[0, ..., 0].astype(np.float32) / 1000.0  # mm -> m
        Km = _np(o["sensor_param"][cam]["intrinsic_cv"])[0]
        h, w = depth.shape
        K = CameraIntrinsics(fx=float(Km[0, 0]), fy=float(Km[1, 1]), cx=float(Km[0, 2]), cy=float(Km[1, 2]),
                             width=w, height=h)
        E = np.eye(4)
        E[:3, :] = _np(o["sensor_param"][cam]["extrinsic_cv"])[0]  # world -> camera (OpenCV optical frame)
        valid = np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
        return CameraFrame(camera_id=cam, status=CameraStatus.AVAILABLE, timestamp=self.now(), rgb=rgb,
                           rgb_intrinsics=K, depth_m=depth, depth_intrinsics=K, validity_mask=valid,
                           T_base_camera=self.T_base_world() @ invert_T(E), calibration_id=f"maniskill_{cam}")

    def capture_highres(self, camera: str = "side", size_px: int = 1024):
        if camera != "side" or not self.hires_camera:
            return None  # the planner then sees the geometry image upscaled
        return np.ascontiguousarray(_np(self._s.raw_obs["sensor_data"][self.hires_camera]["rgb"])[0][..., :3])

    def observe(self) -> Observation:
        self._obs_counter += 1
        cams = {"side": self._camera_frame(self._s.side_camera)}
        if self._s.wrist_camera and self._s.wrist_camera in self._s.raw_obs["sensor_data"]:
            cams["wrist"] = self._camera_frame(self._s.wrist_camera)
        else:
            cams["wrist"] = CameraFrame(camera_id="wrist", status=CameraStatus.UNAVAILABLE, timestamp=self.now())
        T = self.tcp_T_base()
        w = self.gripper_width_m()
        robot = RobotState(timestamp=self.now(), q=self._qpos().tolist(), tcp_pose=T_to_pose(T),
                           gripper_width_m=w, gripper_closed=w < 0.07)
        return Observation(observation_id=f"obs{self._obs_counter:04d}", timestamp=self.now(), cameras=cams,
                           robot=robot)

    # -- actuation ----------------------------------------------------------------------------
    def _delta_action(self, T_target: np.ndarray, gripper_closed: bool) -> np.ndarray:
        """pd_ee_delta_pose action (normalized to [-1, 1]): translation and rotation deltas in the base-aligned
        frame at the TCP, each clipped to one control step's worth of motion."""
        cur = self.tcp_T_base()
        dp = T_target[:3, 3] - cur[:3, 3]
        n = np.linalg.norm(dp)
        if n > self.max_step_m:
            dp *= self.max_step_m / n
        dr = Rotation.from_matrix(T_target[:3, :3] @ cur[:3, :3].T).as_rotvec()
        r = np.linalg.norm(dr)
        if r > self.max_step_rad:
            dr *= self.max_step_rad / r
        a = np.zeros(7, dtype=np.float32)
        a[:3] = np.clip(dp / self._pos_lim, -1, 1)
        # measured on ManiSkill 3.0.1: a rotation action v turns the TCP by -v in the base frame
        a[3:6] = np.clip(-dr / self._rot_lim, -1, 1)
        a[6] = GRIPPER_CLOSED if gripper_closed else GRIPPER_OPEN
        return a

    def budget_exhausted(self) -> bool:
        return self._s.max_steps is not None and self._s.steps >= self._s.max_steps

    def steps_left(self):
        return None if self._s.max_steps is None else max(int(self._s.max_steps - self._s.steps), 0)

    def servo_to(self, T_base_tcp_target, pos_tol_m, rot_tol_rad, max_steps, gripper_closed) -> Tuple[bool, int]:
        for k in range(max_steps):
            if self.budget_exhausted():
                return False, k
            T = self.tcp_T_base()
            pe = np.linalg.norm(T_base_tcp_target[:3, 3] - T[:3, 3])
            re = Rotation.from_matrix(T_base_tcp_target[:3, :3] @ T[:3, :3].T).magnitude()
            if pe < pos_tol_m and re < rot_tol_rad:
                return True, k
            self._s.step(self._delta_action(T_base_tcp_target, gripper_closed))
        return False, max_steps

    def actuate_gripper(self, close: bool, steps: int) -> int:
        T_hold = self.tcp_T_base()
        for k in range(steps):
            if self.budget_exhausted():
                return k
            self._s.step(self._delta_action(T_hold, close))
        return steps


def make_maniskill_environment(env_id: str, max_steps: Optional[int] = None, side_camera: str = "base_camera",
                               wrist_camera: Optional[str] = "hand_camera", camera_px: Optional[int] = None,
                               render_backend: str = "cuda:0", settle_steps: int = 10, **env_kwargs):
    """Build the env in the observation / control modes SPAR needs and return (sim, robot, evaluator).
    `camera_px` overrides the side and wrist camera resolution (SPAR's geometry works at any size)."""
    import gymnasium as gym
    import mani_skill.envs  # noqa: F401  registers the built-in tasks
    kw = dict(obs_mode="rgb+depth", control_mode="pd_ee_delta_pose", sim_backend="physx_cpu",
              render_backend=render_backend, num_envs=1)
    if camera_px:
        kw["sensor_configs"] = {c: dict(width=camera_px, height=camera_px) for c in (side_camera, wrist_camera) if c}
    kw.update(env_kwargs)
    # the step budget is enforced by the harness; keep gym's TimeLimit out of the way
    env = gym.make(env_id, max_episode_steps=10 ** 7, **kw)
    sim = ManiSkillSim(env, side_camera, wrist_camera, max_steps=max_steps, settle_steps=settle_steps)
    return sim, ManiSkillBackend(sim), ManiSkillEvaluatorPort(sim)
