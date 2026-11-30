"""Opt-in execution add-ons for the pick-and-place agent (SparAgent).

They were built while running SPAR with the open Qwen3.5-9B as the planner (docs/qwen35_9b.md) and come in tiers;
each tier includes the lower ones:

  tier 0  run the 9B reliably                     json_repair, json_retry
  tier 1  execute the whole plan and recover      multi_step, numbered_selection, relative_placement, grasp_fallback

Selection, in an experiment config (top-level key):

    addons:
      tier: 1                              # a tier
    addons:
      features: [json_repair, json_retry]  # or an explicit list, e.g. for ablations

Every add-on is off unless selected: without an `addons` section SPAR runs exactly as without this package. Add-ons
use only legal inputs (RGB-D, calibration, robot state, the instruction and the planner's answer), never simulator
object state or benchmark success.

How they act: most are run-time patches of SPAR classes, installed in a fixed order (several wrap the same method,
and the order is the one the measured runs used); some are switches read by small hooks in SPAR's own code
(multi_step and numbered_selection in SparAgent.run, json_repair and json_retry in OpenAICompatPlanner).
Installation is process-wide: SparAgent applies the selection of its config when it is constructed (`configure`),
and a config without add-ons removes every patch again, so the patched classes are restored exactly.
"""
from __future__ import annotations

import importlib
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple

# name -> (tier, "module:function" that installs it or "" for a switch read by a hook, summary).
# The order of this dict is the install order.
FEATURES: Dict[str, Tuple[int, str, str]] = {
    "json_repair": (0, "spar.addons:_install_json_repair",
                    "recover a complete plan that the planner wrote in the wrong JSON nesting"),
    "json_retry": (0, "spar.addons:_install_json_retry",
                   "ask the planner once more when its reply is not one complete JSON object"),
    "multi_step": (1, "", "execute every call of the plan in order (in simulation SPAR runs only the first)"),
    "numbered_selection": (1, "", "the planner confirms the pick target by number on a view with numbered objects"),
    "relative_placement": (1, "spar.addons.relative_placement:install",
                           "place to the left of / right of / in front of / behind an object, on a free table spot"),
    "grasp_fallback": (1, "spar.addons.grasp_fallback:install",
                       "try the other grasp strategy when the planned one finds no collision-free grasp"),
}
TIERS = sorted({t for t, _, _ in FEATURES.values()})

_installed: List[str] = []                  # selected features, in install order
_episode: Dict[str, bool] = {}             # per-episode overrides of a feature switch (see `override`)
_originals: List[Tuple[Any, str, bool, Any]] = []   # (owner, attribute, owned, original value), first patch only
_snapshots: List[Tuple[Any, Any]] = []      # (mutable list / dict, copy of its original content)


# ------------------------------------------------------------------------------------------------ selection
def parse(spec: Optional[Dict[str, Any]]) -> List[str]:
    """Features selected by an `addons` config section, in install order. Raises ValueError on a bad section."""
    spec = dict(spec or {})
    if not spec:
        return []
    unknown = sorted(set(spec) - {"tier", "features"})
    if unknown:
        raise ValueError(f"unknown keys {unknown}; allowed: ['features', 'tier']")
    if ("tier" in spec) == ("features" in spec):
        raise ValueError("give exactly one of 'tier' or 'features'")
    if "tier" in spec:
        tier = spec["tier"]
        if isinstance(tier, bool) or tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
        return [n for n, (t, _, _) in FEATURES.items() if t <= tier]
    names = spec["features"]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("features must be a list of add-on names")
    bad = sorted(set(names) - set(FEATURES))
    if bad:
        raise ValueError(f"unknown add-ons {bad}; available: {list(FEATURES)}")
    return [n for n in FEATURES if n in names]


def configure(spec: Optional[Dict[str, Any]]) -> List[str]:
    """Make the installed add-ons exactly the ones `spec` selects (nothing to do when they already are)."""
    want = parse(spec)
    if want == _installed:
        return list(_installed)
    uninstall()
    try:
        for name in want:
            _installed.append(name)
            target = FEATURES[name][1]
            if target:
                mod, _, fn = target.partition(":")
                getattr(importlib.import_module(mod), fn)()
    except Exception:
        uninstall()
        raise
    return list(_installed)


def installed() -> List[str]:
    return list(_installed)


def uninstall() -> None:
    """Remove every add-on: patched attributes and edited tables get their original values back."""
    while _originals:
        owner, attr, owned, value = _originals.pop()
        if owned:
            setattr(owner, attr, value)
        else:
            delattr(owner, attr)
    while _snapshots:
        obj, saved = _snapshots.pop()
        if isinstance(obj, list):
            obj[:] = saved
        else:
            obj.clear()
            obj.update(saved)
    _installed.clear()
    _episode.clear()


# ------------------------------------------------------------------------------------------------ switches
def enabled(name: str) -> bool:
    """Whether a feature is on for the current episode (its selection, unless an add-on overrode it)."""
    return _episode.get(name, name in _installed)


def override(name: str, value: bool) -> None:
    """Switch a feature on or off for the rest of the current episode (e.g. run every call of a plan that ends
    with a drawer close). `episode_scope` restores the selection when the episode ends."""
    _episode[name] = bool(value)


@contextmanager
def episode_scope():
    """Overrides made inside the block are undone when it ends."""
    saved = dict(_episode)
    try:
        yield
    finally:
        _episode.clear()
        _episode.update(saved)


# ------------------------------------------------------------------------------------------------ patch helpers
def patch(owner: Any, attr: str, value: Any) -> None:
    """Set owner.attr (a class, module or instance attribute), remembering the original for `uninstall`."""
    if not any(o is owner and a == attr for o, a, _, _ in _originals):
        owned = attr in vars(owner)
        _originals.append((owner, attr, owned, vars(owner)[attr] if owned else None))
    setattr(owner, attr, value)


def keep(obj: Any) -> Any:
    """Remember the content of a shared list or dict that an add-on edits in place, for `uninstall`."""
    if not any(o is obj for o, _ in _snapshots):
        _snapshots.append((obj, list(obj) if isinstance(obj, list) else dict(obj)))
    return obj


# ------------------------------------------------------------------------------------------------ hooks
def select_pick_by_number(planner, obs, instruction: str, call, q: Dict, tr: Dict, hint: Optional[str] = None,
                          key: str = "numbered_selection") -> None:
    """Hook of SparAgent.run (numbered_selection): before a call is executed, the planner picks its target by
    number on a view with numbered objects (spar.addons.numbered_marks); records tr[key]."""
    from spar.addons import numbered_marks
    from spar.planning.vlm import VLMPlanner
    if isinstance(planner, VLMPlanner):
        numbered_marks.choose_pick(planner, obs, instruction, call, q, tr, hint=hint, key=key)


# ------------------------------------------------------------------------------------------------ tier 0
def _install_json_repair():
    from spar.planning.openai_compat import OpenAICompatPlanner
    patch(OpenAICompatPlanner, "json_repair", True)


def _install_json_retry():
    from spar.planning.openai_compat import OpenAICompatPlanner
    patch(OpenAICompatPlanner, "json_retries", 1)
