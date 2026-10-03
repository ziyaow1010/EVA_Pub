"""LIBERO (robosuite 1.4 / MuJoCo) backend built on the official LIBERO env wrappers.

Split of responsibilities (benchmark isolation):
- `LiberoBackend`      : method-facing; RGB-D + camera calibration + robot self-state only.
- `LiberoEvaluatorPort`: harness/evaluator-only; LIBERO's own BDDL success predicate.
- `LiberoOracleSegmenter`: ORACLE ablation only (simulator instance segmentation, object names).
All three are created by `make_libero_environment` and handed out separately by the harness.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from robot_agent.backends.base import RobotBackend
from robot_agent.geometry import invert_T, make_T, quat_xyzw_to_R
from robot_agent.schemas import (CameraFrame, CameraIntrinsics, CameraStatus, Observation, RobotState)
from robot_agent.geometry import T_to_pose

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(REPO_ROOT, ".libero"))  # avoids LIBERO's input() prompt

# OSC_POSE default limits in robosuite 1.4 (controllers/config/osc_pose.json): input [-1,1] -> output
OSC_POS_SCALE_M = 0.05
OSC_ROT_SCALE_RAD = 0.5
LIBERO_DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]  # standard LIBERO eval: wait steps with gripper open
PP_OFFSET_PX = (-0.5, -1.0)  # principal-point calibration, see _camera_frame


@dataclass
class LiberoTaskSpec:
    suite: str  # e.g. "libero_object"
    task_id: int
    init_state_id: int
    camera: str = "agentview"
    image_size: int = 256
    settle_steps: int = 10  # standard LIBERO eval waits ~10 steps for objects to settle


class _LiberoShared:
    """Holds the env and the last raw observation; not exposed to the method."""

    def __init__(self, spec: LiberoTaskSpec, with_segmentation: bool):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv, SegmentationRenderEnv

        self.spec = spec
        suite = benchmark.get_benchmark_dict()[spec.suite]()
        task = suite.get_task(spec.task_id)
        self.task_name = task.name
        self.instruction = task.language
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        kwargs = dict(bddl_file_name=bddl, camera_heights=spec.image_size, camera_widths=spec.image_size,
                      camera_names=[spec.camera, "robot0_eye_in_hand"], camera_depths=True)
        if with_segmentation:
            self.env = SegmentationRenderEnv(camera_segmentations="instance", **kwargs)
        else:
            self.env = OffScreenRenderEnv(**kwargs)
        self.init_states = suite.get_task_init_states(spec.task_id)
        self.raw_obs: Dict[str, np.ndarray] = {}
        self.steps = 0

    def reset(self, seed: int):
        self.env.seed(seed)
        self.env.reset()
        self.raw_obs = self.env.set_init_state(self.init_states[self.spec.init_state_id])
        self.steps = 0
        for _ in range(self.spec.settle_steps):
            self.step(LIBERO_DUMMY_ACTION)

    def step(self, action):
        self.raw_obs, _, _, _ = self.env.step(np.asarray(action, dtype=float))
        self.steps += 1

    @property
    def sim(self):
        return self.env.sim

    @property
    def control_period_s(self) -> float:
        return 1.0 / self.env.env.control_freq


class LiberoBackend(RobotBackend):
    backend_id = "libero"

    def __init__(self, shared: _LiberoShared):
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

    def servo_to(self, T_base_tcp_target, pos_tol_m, rot_tol_rad, max_steps, gripper_closed) -> Tuple[bool, int]:
        for k in range(max_steps):
            T = self.tcp_T_base()
            pe = np.linalg.norm(T_base_tcp_target[:3, 3] - T[:3, 3])
            re = Rotation.from_matrix(T_base_tcp_target[:3, :3] @ T[:3, :3].T).magnitude()
            if pe < pos_tol_m and re < rot_tol_rad:
                return True, k
            self._s.step(self._osc_action(T_base_tcp_target, gripper_closed))
        return False, max_steps

    def actuate_gripper(self, close: bool, steps: int) -> int:
        T_hold = self.tcp_T_base()
        for _ in range(steps):
            self._s.step(self._osc_action(T_hold, close))
        return steps


class LiberoEvaluatorPort:
    """Evaluator-only access: LIBERO's own BDDL goal predicate. Never pass to the method."""

    def __init__(self, shared: _LiberoShared):
        self._s = shared

    def success(self) -> bool:
        return bool(self._s.env.check_success())

    def task_info(self) -> Dict[str, str]:
        return {"suite": self._s.spec.suite, "task_id": str(self._s.spec.task_id),
                "task_name": self._s.task_name, "init_state_id": str(self._s.spec.init_state_id)}


class LiberoOracleSegmenter:
    """ORACLE ablation: simulator instance masks matched to the query by object name.

    Uses privileged simulator object identities. Results produced with it must be labelled
    `grounding_source=oracle_sim_segmentation` and never reported as the main method.
    """

    source = "oracle_sim_segmentation"

    def __init__(self, shared: _LiberoShared):
        self._s = shared

    def instance_names(self) -> List[str]:
        return list(self._s.env.env.model.instances_to_ids.keys())

    def segment(self, query: str, camera: str = "side") -> Tuple[Optional[np.ndarray], Dict[str, object]]:
        cam = self._s.spec.camera if camera == "side" else "robot0_eye_in_hand"
        seg = self._s.raw_obs.get(f"{cam}_segmentation_instance")
        if seg is None:
            return None, {"error": "segmentation not rendered"}
        seg = seg[::-1, :, 0]
        names = self.instance_names()
        q = [w for w in query.lower().replace("-", " ").split() if w not in {"the", "a", "an"}]
        scored = []
        for i, name in enumerate(names):
            toks = name.lower().replace("_", " ").split()
            score = sum(1 for w in q if w in toks)
            if score:
                scored.append((score, i, name))
        if not scored:
            return None, {"error": f"no instance matches '{query}'", "instances": names}
        best = max(s[0] for s in scored)
        hits = [s for s in scored if s[0] == best]
        mask = np.zeros(seg.shape, dtype=bool)
        for _, i, _ in hits:
            mask |= seg == i + 1  # robosuite instance ids are offset by 1 (0 = background)
        return mask, {"matched_instances": [h[2] for h in hits], "ambiguous": len(hits) > 1}


def make_libero_environment(spec: LiberoTaskSpec, with_oracle_segmentation: bool = True):
    shared = _LiberoShared(spec, with_segmentation=with_oracle_segmentation)
    oracle = LiberoOracleSegmenter(shared) if with_oracle_segmentation else None
    return shared, LiberoBackend(shared), LiberoEvaluatorPort(shared), oracle
