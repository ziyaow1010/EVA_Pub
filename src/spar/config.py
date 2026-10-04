"""Typed, validated SPAR configuration.

An experiment YAML has the sections `agent`, `perception`, `skills`, `robot` and an opaque `benchmark` section
(read only by the benchmark harness). `robot` and `skills` may be given inline or as file references (`robot_config:`,
`skills_config:`). Unknown keys are errors, so a misplaced setting cannot be silently ignored.

Hardware values that are not yet known are written literally as "UNKNOWN"; `unknown_fields()` lists them and a
real-robot backend must refuse to move while any safety-relevant field is UNKNOWN.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

UNKNOWN = "UNKNOWN"
REPO_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(ValueError):
    pass


def _build(cls, data: Optional[Dict[str, Any]], where: str):
    """Construct dataclass `cls` from a dict, recursing into nested dataclasses; reject unknown keys."""
    data = dict(data or {})
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown keys {unknown}; allowed: {sorted(fields)}")
    kwargs = {}
    for name, f in fields.items():
        if name not in data:
            continue
        v = data[name]
        ftype = f.type if not isinstance(f.type, str) else _TYPES.get(f.type)
        if ftype is not None and dataclasses.is_dataclass(ftype) and isinstance(v, dict):
            v = _build(ftype, v, f"{where}.{name}")
        kwargs[name] = v
    return cls(**kwargs)


@dataclass
class PlannerConfig:
    kind: str = "rule"  # rule | claude_api | claude_code | openai_compat
    model: str = "claude-opus-5"  # exact model id (API) or CLI model alias
    effort: str = "medium"
    cli_path: Optional[str] = None  # claude_code: path to the Claude Code CLI binary
    local_work_dir: str = "/tmp/spar_agent_io"  # claude_code: must be local disk (the CLI hangs on NFS cwd)
    timeout_s: float = 600.0
    view_px: int = 1024  # resolution of the RGB view given to the planner (0 = use the geometry image upscaled)
    # openai_compat: any OpenAI-compatible endpoint (e.g. vLLM). ${VARS} in base_url are expanded at run time.
    base_url: Optional[str] = None
    coord_space: str = "pixel"  # pixel | norm1000 (Qwen-VL family answers on a 0-1000 grid)
    max_tokens: int = 8192
    temperature: float = 0.0
    api_key_env: Optional[str] = None
    structured_output: bool = True

    def validate(self):
        if self.kind not in ("rule", "claude_api", "claude_code", "openai_compat"):
            raise ConfigError(f"agent.planner.kind must be rule|claude_api|claude_code|openai_compat, got {self.kind!r}")
        if self.kind == "openai_compat" and not self.base_url:
            raise ConfigError("agent.planner.base_url is required for kind=openai_compat")
        if self.coord_space not in ("pixel", "norm1000"):
            raise ConfigError(f"agent.planner.coord_space must be pixel|norm1000, got {self.coord_space!r}")
        if self.kind == "claude_code" and not self.cli_path:
            raise ConfigError("agent.planner.cli_path is required for kind=claude_code")


@dataclass
class TargetingConfig:
    """Where the 2D target prompts (points / boxes) come from."""
    source: str = "planner"  # planner | annotations | oracle (oracle is a benchmark-only ablation)
    annotations_file: Optional[str] = None  # source=annotations: JSON {"<suite>:<task>:<init>": {...}}
    note: str = ""

    def validate(self):
        if self.source not in ("planner", "annotations", "oracle"):
            raise ConfigError(f"agent.targeting.source must be planner|annotations|oracle, got {self.source!r}")
        if self.source == "annotations" and not self.annotations_file:
            raise ConfigError("agent.targeting.annotations_file is required for source=annotations")


@dataclass
class ActivePerceptionConfig:
    mode: str = "on_demand"  # on_demand | always | off
    tall_object_m: float = 0.08
    occluded_boundary_frac: float = 0.15
    height_above_top_m: float = 0.20
    center_sigma_m: float = 0.004

    def validate(self):
        if self.mode not in ("on_demand", "always", "off"):
            raise ConfigError(f"agent.active_perception.mode must be on_demand|always|off, got {self.mode!r}")


@dataclass
class RecoveryConfig:
    relocate_obstacle: bool = True


@dataclass
class ClosedLoopConfig:
    max_attempts: int = 3


@dataclass
class AgentConfig:
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    targeting: TargetingConfig = field(default_factory=TargetingConfig)
    self_check: bool = False
    closed_loop: ClosedLoopConfig = field(default_factory=ClosedLoopConfig)
    active_perception: ActivePerceptionConfig = field(default_factory=ActivePerceptionConfig)
    recovery: RecoveryConfig = field(default_factory=RecoveryConfig)


@dataclass
class PerceptionConfig:
    view_preference: List[str] = field(default_factory=lambda: ["side"])
    max_observation_age_s: float = 2.0
    mask_erosion_px: int = 1
    ring_px: int = 6
    min_points: int = 20
    grasp_depth_m: float = 0.03
    grasp_band_below_tcp_m: float = 0.01
    finger_table_clearance_m: float = 0.01
    width_margin_m: float = 0.005
    top_band_min_m: float = 0.008
    top_band_frac: float = 0.25
    obstacle_exclusion_px: int = 3
    view_dir_xy: List[float] = field(default_factory=lambda: [-1.0, 0.0])  # side camera's horizontal view dir
    center_sigma_view_m: float = 0.010  # side-view centre error along the view direction (P0 measurement)
    center_sigma_lateral_m: float = 0.003
    min_finger_clearance_m: float = 0.003
    taper_preference_m: float = 0.008  # close along the axis whose width tapers less over the finger band


@dataclass
class GripperOccupancy:
    """Gripper volume around the TCP (tool z = approach), measured from the gripper's collision geometry."""
    hand_half_length_along_closing_m: float = 0.104
    hand_half_width_m: float = 0.032
    hand_bottom_above_tcp_m: float = 0.031
    hand_top_above_tcp_m: float = 0.123
    hand_top_clearance_margin_m: float = 0.008
    finger_half_width_m: float = 0.011
    finger_thickness_m: float = 0.025
    finger_bottom_below_tcp_m: float = 0.009
    occlusion_margin_m: float = 0.01
    collision_point_threshold: int = 3


@dataclass
class RobotConfig:
    name: str = "robot"
    backend: str = "libero"
    base_frame: str = "base"
    tcp_definition: str = ""
    gripper_max_width_m: float = 0.08
    workspace_bounds_m: Dict[str, List[float]] = field(
        default_factory=lambda: {"x": [0.2, 1.0], "y": [-0.6, 0.6], "z": [-0.1, 0.8]})
    gripper_occupancy: GripperOccupancy = field(default_factory=GripperOccupancy)
    # Tool orientation of the robot's standard downward pose (tool z = approach, tool y = finger closing axis).
    # Grasp frames are built from scene geometry; this only picks between the two wrist-flipped solutions.
    nominal_tool_quat_xyzw: List[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    # Reach model: the wrist centre (TCP moved back along the tool axis by tool_length_m) must stay within
    # max_wrist_distance_m of the shoulder. Empty dict = no reach check.
    reach: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""


DEFAULT_PICK_PLACE = {"approach_clearance_m": 0.10, "transport_clearance_m": 0.12, "release_clearance_m": 0.03,
                      "empty_grasp_width_m": 0.004, "pos_tol_m": 0.008, "rot_tol_rad": 0.08,
                      "max_steps_per_segment": 150, "gripper_steps": 15, "timeout_s": 60, "local_retry_budget": 1}


@dataclass
class SparConfig:
    method_id: str = "spar"
    agent: AgentConfig = field(default_factory=AgentConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    skills: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {"pick_place": dict(DEFAULT_PICK_PLACE)})
    robot: RobotConfig = field(default_factory=RobotConfig)
    benchmark: Dict[str, Any] = field(default_factory=dict)  # opaque, read by the benchmark harness only
    source_path: Optional[str] = None

    # -- construction -----------------------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: Dict[str, Any], where: str = "config") -> "SparConfig":
        cfg = _build(cls, d, where)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path) -> "SparConfig":
        p = _resolve(path)
        d = yaml.safe_load(p.read_text()) or {}
        if "robot_config" in d:
            if "robot" in d:
                raise ConfigError(f"{p}: give either robot or robot_config, not both")
            d["robot"] = yaml.safe_load(_resolve(d.pop("robot_config")).read_text())
        if "skills_config" in d:
            if "skills" in d:
                raise ConfigError(f"{p}: give either skills or skills_config, not both")
            d["skills"] = yaml.safe_load(_resolve(d.pop("skills_config")).read_text())
        d["source_path"] = str(p)
        return cls.from_dict(d, where=str(p))

    def validate(self) -> None:
        self.agent.planner.validate()
        self.agent.targeting.validate()
        self.agent.active_perception.validate()
        if self.agent.closed_loop.max_attempts < 1:
            raise ConfigError("agent.closed_loop.max_attempts must be >= 1")
        if "pick_place" not in self.skills:
            raise ConfigError("skills.pick_place parameters are required")
        missing = sorted(set(DEFAULT_PICK_PLACE) - set(self.skills["pick_place"]))
        if missing:
            raise ConfigError(f"skills.pick_place missing {missing}")
        for ax in "xyz":
            b = self.robot.workspace_bounds_m.get(ax)
            if not (isinstance(b, list) and len(b) == 2 and b[0] < b[1]):
                raise ConfigError(f"robot.workspace_bounds_m.{ax} must be [lo, hi]")

    # -- views --------------------------------------------------------------------------------------------
    def as_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def hash(self) -> str:
        d = self.as_dict()
        d.pop("source_path", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def grounding_params(self) -> Dict[str, Any]:
        """Flat parameter dict consumed by the geometric grounder."""
        d = dataclasses.asdict(self.perception)
        d["gripper_occupancy"] = dataclasses.asdict(self.robot.gripper_occupancy)
        d["nominal_tool_quat_xyzw"] = list(self.robot.nominal_tool_quat_xyzw)
        d["reach"] = dict(self.robot.reach) or None
        d["approach_clearance_m"] = self.skills["pick_place"]["approach_clearance_m"]
        return d


_TYPES = {"PlannerConfig": PlannerConfig, "TargetingConfig": TargetingConfig,
          "ActivePerceptionConfig": ActivePerceptionConfig, "RecoveryConfig": RecoveryConfig,
          "ClosedLoopConfig": ClosedLoopConfig, "AgentConfig": AgentConfig, "PerceptionConfig": PerceptionConfig,
          "GripperOccupancy": GripperOccupancy, "RobotConfig": RobotConfig}


def _resolve(path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_yaml(path) -> Dict[str, Any]:
    return yaml.safe_load(_resolve(path).read_text())


def unknown_fields(cfg: Any, prefix: str = "") -> List[str]:
    out: List[str] = []
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            out += unknown_fields(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(cfg, list):
        for i, v in enumerate(cfg):
            out += unknown_fields(v, f"{prefix}[{i}]")
    elif cfg == UNKNOWN:
        out.append(prefix)
    return out
