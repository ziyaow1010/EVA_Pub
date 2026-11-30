"""Opt-in execution add-ons for the pick-and-place agent (SparAgent).

They were built while running SPAR with the open Qwen3.5-9B as the planner (docs/qwen35_9b.md) and come in tiers;
each tier includes the lower ones:

  tier 0  run the 9B reliably                     json_repair, json_retry, compact_plan
  tier 1  execute the whole plan and recover      multi_step, numbered_selection, relative_placement, grasp_fallback
  tier 2  more skills                             container_center, compartments, elevated_object_grasp,
                                                  relation_reference, drawer_place, close_drawer, look_fix,
                                                  wrist_reject, descend_tolerance, high_place, articulated_skills,
                                                  low_object_pick, handle_grasp

Selection, in an experiment config (top-level key):

    addons:
      tier: 2                              # a tier
    addons:
      features: [json_repair, json_retry]  # or an explicit list, e.g. for ablations

Every add-on is off unless selected: without an `addons` section SPAR runs exactly as without this package. Add-ons
use only legal inputs (RGB-D, calibration, robot state, the instruction and the planner's answer), never simulator
object state or benchmark success.

How they act: most are run-time patches of SPAR classes, installed in a fixed order (several wrap the same method,
and the order is the one the measured runs used); some are switches read by small hooks in SPAR's own code
(multi_step and numbered_selection in SparAgent.run, json_repair and json_retry in OpenAICompatPlanner,
compact_plan in VLMPlanner).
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
    "compact_plan": (0, "spar.addons:_install_compact_plan",
                     "ask for the plan without written reasoning: about a quarter of the output tokens"),
    "multi_step": (1, "", "execute every call of the plan in order (in simulation SPAR runs only the first)"),
    "numbered_selection": (1, "", "the planner confirms the pick target by number on a view with numbered objects"),
    "relative_placement": (1, "spar.addons.relative_placement:install",
                           "place to the left of / right of / in front of / behind an object, on a free table spot"),
    "grasp_fallback": (1, "spar.addons.grasp_fallback:install",
                       "try the other grasp strategy when the planned one finds no collision-free grasp"),
    "container_center": (2, "spar.addons.more_skills:install_container_center",
                         "drop into a bowl at the centre of its rim circle, not the middle of its visible points"),
    "compartments": (2, "spar.addons.more_skills:install_compartments",
                     "place into the front / back / left / right compartment that the instruction names"),
    "elevated_object_grasp": (2, "spar.addons.more_skills:install_elevated_regrow",
                              "segment an object standing on another object above its local support"),
    "relation_reference": (2, "spar.addons.more_skills:install_relation_reference",
                           "the reference of a relative placement is the object the instruction names"),
    "drawer_place": (2, "spar.addons.more_skills:install_drawer_place",
                     "place into an open drawer: its cavity found from depth inside the planner's box"),
    "close_drawer": (2, "spar.addons.more_skills:install_close_drawer",
                     "a close_drawer skill (push the open drawer shut), also after 'put X in the drawer and close it'"),
    "look_fix": (2, "spar.addons.more_skills:install_look_fix",
                 "after the wrist look: re-ground a pick that got too old, and use the side view's support height"),
    "wrist_reject": (2, "spar.addons.more_skills:install_wrist_reject",
                     "ignore a wrist grounding that saw less than half of the object"),
    "descend_tolerance": (2, "spar.addons.more_skills:install_descend_tolerance",
                          "a grasp descent that stops within 2 cm of its target counts as reached"),
    "high_place": (2, "spar.addons.more_skills:install_high_place",
                   "'on top of' a tall support = the centre of its top surface"),
    "articulated_skills": (2, "spar.addons.articulated:install",
                           "turn_on / turn_off a knob, open_drawer / close_drawer by the handle, open_door / close_door"),
    "low_object_pick": (2, "spar.addons.articulated:install_low_object_pick",
                        "a pick point on a part level with the support (inside a pan): use the object's box"),
    "handle_grasp": (2, "spar.addons.articulated:install_handle_grasp",
                     "lift a wide, low object with a long narrow end (a pan) by that handle"),
}
TIERS = sorted({t for t, _, _ in FEATURES.values()})

_installed: List[str] = []                  # selected features, in install order
_episode: Dict[str, bool] = {}             # per-episode overrides of a feature switch (see `override`)
_originals: List[Tuple[Any, str, bool, Any]] = []   # (owner, attribute, owned, original value), first patch only
_snapshots: List[Tuple[Any, Any]] = []      # (mutable list / dict, copy of its original content)
_once: set = set()                          # keys of shared helpers installed by the first feature that needs them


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
    _once.clear()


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


def once(key: str) -> bool:
    """True the first time `key` is asked for since the last `uninstall` (a helper shared by several features
    is installed by the first of them)."""
    if key in _once:
        return False
    _once.add(key)
    return True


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


def _install_compact_plan():
    from spar.planning.vlm import VLMPlanner
    patch(VLMPlanner, "compact_plan", True)
