"""Typed interfaces shared by agent, grounding, skills, execution and logging.

Conventions (see docs/method/frames.md):
- units: metres, seconds, radians
- robot base frame id: "base"
- quaternions: xyzw
- transforms: T_target_source maps source coordinates into target
"""
from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


class CameraStatus(str, enum.Enum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    STALE = "stale"


class GroundingStatus(str, enum.Enum):
    OK = "ok"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"
    INSUFFICIENT_DEPTH = "insufficient_depth"
    OCCLUDED = "occluded"
    STALE = "stale"
    UNSUPPORTED = "unsupported"


class GeometryType(str, enum.Enum):
    GRASP_POSE = "grasp_pose"
    SUPPORT_REGION = "support_region"
    CONTACT_POINT = "contact_point"
    AXIS = "axis"
    SURFACE_NORMAL = "surface_normal"


class ExecutionStatus(str, enum.Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"  # command validation refused to execute
    TIMEOUT = "timeout"


class ErrorCode(str, enum.Enum):
    NONE = "none"
    EMPTY_GRASP = "empty_grasp"
    OBJECT_DROPPED = "object_dropped"
    COLLISION = "collision"
    UNREACHABLE = "unreachable"
    OUT_OF_WORKSPACE = "out_of_workspace"
    STALE_OBSERVATION = "stale_observation"
    INVALID_COMMAND = "invalid_command"
    TIMEOUT = "timeout"
    BACKEND_ERROR = "backend_error"


@dataclass
class Pose:
    """A pose of `child` expressed in `frame` (i.e. T_frame_child)."""
    position_m: List[float]
    quaternion_xyzw: List[float]
    frame: str = "base"

    def to_dict(self) -> Dict[str, Any]:
        return {"frame": self.frame, "position_m": list(map(float, self.position_m)),
                "quaternion_xyzw": list(map(float, self.quaternion_xyzw))}


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    distortion_model: str = "none"  # "none" means images are already rectified
    distortion_coeffs: List[float] = field(default_factory=list)

    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])


@dataclass
class CameraFrame:
    camera_id: str
    status: CameraStatus
    timestamp: float  # sensor clock, seconds, exposure time
    rgb: Optional[np.ndarray] = None  # HxWx3 uint8, rectified
    rgb_hires: Optional[np.ndarray] = None  # same view at higher resolution, for the planner only (no depth)
    rgb_intrinsics: Optional[CameraIntrinsics] = None
    depth_m: Optional[np.ndarray] = None  # hxw float32 metres, registered to the RGB optical frame
    depth_intrinsics: Optional[CameraIntrinsics] = None
    validity_mask: Optional[np.ndarray] = None  # hxw bool, depth valid
    T_base_camera: Optional[np.ndarray] = None  # 4x4, camera optical frame (x right, y down, z fwd)
    calibration_id: str = "uncalibrated"


@dataclass
class RobotState:
    timestamp: float
    q: Optional[List[float]]  # joint positions; None for backends without joint state
    tcp_pose: Pose
    gripper_width_m: float
    gripper_closed: bool


@dataclass
class Observation:
    observation_id: str
    timestamp: float  # time the observation bundle was assembled (sensor clock)
    cameras: Dict[str, CameraFrame]
    robot: RobotState

    def primary(self, camera_id: str = "side") -> CameraFrame:
        return self.cameras[camera_id]


@dataclass
class ObjectQuery:
    object_id: str  # agent-local handle, e.g. "obj1" (NOT a simulator id)
    description: str  # natural-language description used for grounding
    role: str  # "pick_target" | "place_target" | "distractor" | "reference"
    point_hint_px: Optional[List[float]] = None  # [u, v] in RGB pixels from the VLM, if any
    bbox_hint_px: Optional[List[float]] = None  # [u0, v0, u1, v1]; used for containers / support regions


@dataclass
class SkillCall:
    skill_name: str
    semantic_targets: Dict[str, str]  # slot -> object_id, e.g. {"pick": "obj1", "place": "obj2"}
    relation_constraints: List[str] = field(default_factory=list)
    termination: str = ""
    grasp_strategy: str = "top_down_center"  # chosen by the planner; see spar.planning.claude.GRASP_STRATEGIES
    grasp_point_px: Optional[List[float]] = None  # where to take hold, in side-camera pixels
    grasp_reason: str = ""
    placement: str = "inside"  # "inside" a container | "on_top" of a support
    approach: str = "top_down"  # "top_down" | "angled_toward_robot"; geometry checks reach and may override
    approach_reason: str = ""


@dataclass
class SemanticPlan:
    task_id: str
    instruction: str
    object_queries: List[ObjectQuery]
    ordered_skill_calls: List[SkillCall]
    status: str = "ok"  # "ok" | "ambiguous" | "unsupported" | "error"
    rationale: str = ""
    agent_id: str = ""
    model_version: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)  # tokens, latency, calls
    task_understanding: Dict[str, Any] = field(default_factory=dict)  # goal state, constraints, object analysis


@dataclass
class SkillRequirements:
    gripper_max_width_m: float
    object_size_m: Optional[List[float]] = None
    position_tolerance_m: Optional[float] = None
    angle_tolerance_rad: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GroundingRequest:
    target_query: str
    geometry_type: GeometryType
    skill_requirements: SkillRequirements
    object_id: str = ""
    point_hint_px: Optional[List[float]] = None
    view_preference: List[str] = field(default_factory=lambda: ["side"])
    max_observation_age_s: float = 2.0


@dataclass
class GroundingResult:
    status: GroundingStatus
    request: GroundingRequest
    frame_id: str = "base"
    timestamp: Optional[float] = None
    calibration_id: str = ""
    observation_id: str = ""
    camera_id: str = ""
    pose: Optional[Pose] = None
    region: Optional[Dict[str, Any]] = None  # support_region: polygon / plane parameters in base frame
    object_mask_ref: Optional[str] = None
    quality_features: Dict[str, float] = field(default_factory=dict)
    # Uncalibrated quality score in [0,1]; NOT a probability (no calibration data yet).
    quality_score_uncalibrated: Optional[float] = None
    uncertainty: Dict[str, Any] = field(default_factory=lambda: {"calibrated": False})
    evidence_refs: Dict[str, str] = field(default_factory=dict)
    message: str = ""


@dataclass
class SparseSkillCommand:
    skill_name: str
    key_poses: Dict[str, Pose]
    parameters: Dict[str, Any]
    preconditions: List[str]
    postconditions: List[str]
    observation_ids: List[str]
    observation_timestamp: float
    timeout_s: float
    local_retry_budget: int

    @property
    def pose_count(self) -> int:
        """Number of poses provided by the agent/grounding layer (skill-internal segments excluded)."""
        return len(self.key_poses)


@dataclass
class ExecutionEvent:
    t_monotonic: float
    sim_time: Optional[float]
    phase: str
    kind: str  # "phase_start" | "phase_end" | "gripper" | "check" | "error" | "retry"
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    status: ExecutionStatus
    terminal_error_code: ErrorCode
    achieved_tcp_pose: Optional[Pose]
    events: List[ExecutionEvent]
    measured_duration_s: float  # wall clock, monotonic
    backend_motion_time_s: float  # time reported by the backend clock (simulated or real)
    local_retry_count: int
    trajectory_ref: Optional[str]
    skill_segment_count: int  # all segments the skill generated internally
    reason_to_replan: Optional[str] = None
    needs_agent: bool = False


@dataclass
class VerificationResult:
    success_claimed: Optional[bool]  # None = could not verify from sensors
    checks: Dict[str, Any]
    message: str = ""


def to_jsonable(obj: Any) -> Any:
    """Convert dataclasses / enums / numpy to JSON-serialisable structures (arrays are dropped to shapes)."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, np.ndarray):
        if obj.size <= 16:
            return obj.tolist()
        return {"ndarray_shape": list(obj.shape), "dtype": str(obj.dtype)}
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj
