"""Config loading and hardware-config validation.

Hardware parameters that are not yet known are written literally as "UNKNOWN" in YAML.
`unknown_fields()` lists them; any backend that moves real hardware must refuse to run while
any safety-relevant field is UNKNOWN.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

UNKNOWN = "UNKNOWN"

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path) -> Dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with open(p) as f:
        return yaml.safe_load(f)


def config_hash(cfg: Any) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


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


def load_experiment(path) -> Dict[str, Any]:
    """Load an experiment config and resolve its referenced robot / camera / skill / model files."""
    exp = load_yaml(path)
    resolved = dict(exp)
    for key in ("robot", "cameras", "skills", "models"):
        ref = exp.get(f"{key}_config")
        if ref:
            resolved[key] = load_yaml(ref)
    resolved["_hash"] = config_hash(resolved)
    return resolved


def T_from_cfg(d: Dict[str, Any]) -> np.ndarray:
    """4x4 transform from {position_m: [...], quaternion_xyzw: [...]}."""
    from robot_agent.geometry import make_T, quat_xyzw_to_R
    return make_T(quat_xyzw_to_R(d["quaternion_xyzw"]), d["position_m"])
