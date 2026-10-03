"""SPAR skill library.

Validated skills (LIBERO-Object): pick_place, pick, place, look, go_home, move_to.
Contact skills from the project plan (push, press, pull_handle, rotate, wipe) are added only after they are
validated on a benchmark task family that needs them.
"""
from __future__ import annotations

from typing import Dict

from spar.skills.base import ContractError, Execution, Skill
from spar.skills.motion import GoHomeSkill, LookSkill, MoveToSkill
from spar.skills.pick_place import PickPlaceSkill, PickSkill, PlaceSkill

SKILL_REGISTRY: Dict[str, Skill] = {s.name: s for s in (PickPlaceSkill(), PickSkill(), PlaceSkill(), LookSkill(),
                                                         GoHomeSkill(), MoveToSkill())}


def get_skill(name: str) -> Skill:
    try:
        return SKILL_REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown skill '{name}'; available: {sorted(SKILL_REGISTRY)}") from None


def register_skill(skill: Skill) -> None:
    if skill.name in SKILL_REGISTRY:
        raise ValueError(f"skill '{skill.name}' already registered")
    SKILL_REGISTRY[skill.name] = skill


__all__ = ["ContractError", "Execution", "Skill", "SKILL_REGISTRY", "get_skill", "register_skill",
           "PickPlaceSkill", "PickSkill", "PlaceSkill", "LookSkill", "GoHomeSkill", "MoveToSkill"]
