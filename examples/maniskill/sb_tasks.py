"""Task sources for the ManiSkill harness: a maniskill3-spatial-benchmark YAML, or any registered ManiSkill env id."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

DEFAULT_SB_ROOT = "/workspace/ghsun/000_benchmark/maniskill3-spatial-benchmark"


@dataclass
class TaskSource:
    env_id: str
    instruction: str
    max_episode_steps: Optional[int]
    label: str  # used in episode ids


def load_task(task_yaml: Optional[str], env_id: Optional[str], instruction: Optional[str],
              sb_root: str = DEFAULT_SB_ROOT) -> TaskSource:
    """Register the task and return what the harness needs. For a YAML task the instruction is its
    `task_description`; a built-in env id has no language, so `instruction` is required.
    Changes the working directory to the benchmark repo (its loaders use repo-relative asset paths)."""
    if task_yaml:
        task_yaml = str(Path(task_yaml).resolve())
        sb_root = str(Path(sb_root).resolve())
        sys.path.insert(0, sb_root)
        os.chdir(sb_root)
        import mani_skill.envs  # noqa: F401
        from envs.env_loader import load_env_config, register_env_from_config
        cfg = load_env_config(task_yaml)
        if cfg.is_custom:
            register_env_from_config(cfg)
        return TaskSource(cfg.env_id, instruction or cfg.task_description,
                          getattr(cfg, "max_episode_steps", None), cfg.env_id)
    if not (env_id and instruction):
        raise SystemExit("give --task <yaml>, or --env-id together with --instruction")
    import mani_skill.envs  # noqa: F401
    return TaskSource(env_id, instruction, None, env_id)
