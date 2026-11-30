"""Add-on selection and installation on the real SPAR classes (CPU only, no simulator, no model server)."""
import copy
import hashlib
import json
import pathlib

import pytest

from spar import addons
from spar.config import ConfigError, SparConfig

ROOT = pathlib.Path(__file__).resolve().parents[2]
TIER_CONFIGS = sorted((ROOT / "configs" / "experiments").glob("qwen35_9b_tier*.yaml"))

# What each tier must change. Keys: "module.Class.attr" or "module.attr" (a function / value replaced) or
# "module.NAME" for a table edited in place; anything not listed must stay identical.
EXPECTED = {
    0: {"spar.planning.openai_compat.OpenAICompatPlanner.json_repair",
        "spar.planning.openai_compat.OpenAICompatPlanner.json_retries",
        "spar.planning.vlm.VLMPlanner.compact_plan"},
    # multi_step and numbered_selection are switches read by SparAgent.run; the other two are patches
    1: {"spar.agent.core.SparAgent._run_call", "spar.agent.core.SparAgent._maybe_relocate",
        "spar.perception.grounding.GeometricGrounder.ground", "spar.planning.vlm.plan_from_json",
        "spar.planning.vlm.SYSTEM", "spar.planning.vlm.PLAN_SCHEMA"},
    2: {"spar.perception.grounding.GeometricGrounder._support_region", "spar.skills.pick_place.PickPlaceSkill.compile",
        "spar.agent.targets.PromptLocator.locate", "spar.planning.vlm.SKILLS_DOC", "spar.agent.core.SparAgent.run",
        "spar.agent.core.SparAgent._maybe_look", "spar.skills.base.Execution.move",
        "spar.addons.numbered_marks.choose_pick"},
}
WATCHED_CLASSES = [
    ("spar.agent.core", "SparAgent"), ("spar.perception.grounding", "GeometricGrounder"),
    ("spar.agent.targets", "PromptLocator"), ("spar.skills.pick_place", "PickPlaceSkill"),
    ("spar.skills.base", "Execution"), ("spar.planning.openai_compat", "OpenAICompatPlanner"),
    ("spar.planning.vlm", "VLMPlanner"),
]
WATCHED_MODULE_ATTRS = [("spar.planning.vlm", "plan_from_json"), ("spar.planning.vlm", "SYSTEM"),
                        ("spar.addons.numbered_marks", "choose_pick")]
WATCHED_TABLES = [("spar.planning.vlm", "PLAN_SCHEMA"), ("spar.planning.vlm", "SKILLS_DOC")]


def _snapshot():
    import importlib
    snap = {}
    for mod, cls in WATCHED_CLASSES:
        c = getattr(importlib.import_module(mod), cls)
        for k, v in vars(c).items():
            if not k.startswith("__"):
                snap[f"{mod}.{cls}.{k}"] = v
    for mod, name in WATCHED_MODULE_ATTRS:
        snap[f"{mod}.{name}"] = getattr(importlib.import_module(mod), name)
    for mod, name in WATCHED_TABLES:
        snap[f"{mod}.{name}"] = copy.deepcopy(getattr(importlib.import_module(mod), name))
    return snap


def _changed(before, after):
    keys = set(before) | set(after)
    out = set()
    for k in keys:
        a, b = before.get(k, "<missing>"), after.get(k, "<missing>")
        same = (a == b) if isinstance(a, (dict, list, str, int, float, bool)) else (a is b)
        if not same:
            out.add(k)
    return out


def _expected(tier):
    return set().union(*(EXPECTED[t] for t in EXPECTED if t <= tier))


@pytest.fixture(autouse=True)
def _clean():
    addons.uninstall()
    yield
    addons.uninstall()


def test_tier_configs_exist_for_every_tier():
    assert [p.name for p in TIER_CONFIGS] == [f"qwen35_9b_tier{t}.yaml" for t in addons.TIERS]


@pytest.mark.parametrize("path", TIER_CONFIGS, ids=lambda p: p.name)
def test_tier_configs_load_directly_and_through_spar_eval(path):
    from spar_bench.evaluate import config_for_suite
    tier = int(path.stem[-1])
    cfg = SparConfig.from_yaml(path)
    assert cfg.addons == {"tier": tier} and cfg.agent.planner.kind == "openai_compat"
    assert cfg.agent.planner.model == "Qwen3.5-9B" and cfg.agent.planner.structured_output is False
    assert not cfg.open_agent
    for suite in ("libero_object", "libero_goal", "libero_spatial_swap", "libero_10_plus"):
        c = config_for_suite(str(path.relative_to(ROOT)), suite)
        assert c.addons == {"tier": tier} and c.benchmark["libero"]["suite"] == suite
    assert addons.installed() == []  # loading a config installs nothing


@pytest.mark.parametrize("tier", addons.TIERS)
def test_each_tier_installs_exactly_its_features_and_uninstall_restores_everything(tier):
    before = _snapshot()
    names = addons.configure({"tier": tier})
    assert names == [n for n, (t, _, _) in addons.FEATURES.items() if t <= tier]
    assert _changed(before, _snapshot()) == _expected(tier)
    assert addons.configure({"tier": tier}) == names  # idempotent
    assert _changed(before, _snapshot()) == _expected(tier)
    addons.uninstall()
    assert addons.installed() == [] and _changed(before, _snapshot()) == set()


def test_switching_tiers_in_one_process_never_stacks_patches():
    before = _snapshot()
    for tier in list(addons.TIERS) + list(reversed(addons.TIERS)):
        addons.configure({"tier": tier})
        assert _changed(before, _snapshot()) == _expected(tier)
    addons.configure({})
    assert _changed(before, _snapshot()) == set()


def test_explicit_feature_list_is_installed_in_registry_order():
    names = list(addons.FEATURES)
    assert addons.configure({"features": list(reversed(names[:2]))}) == names[:2]


def test_agent_applies_its_config_and_a_plain_config_removes_the_add_ons():
    from spar import SparAgent
    from spar.planning import RulePlanner
    before = _snapshot()
    top = max(addons.TIERS)
    SparAgent(SparConfig.from_yaml(TIER_CONFIGS[-1]), robot=None, planner=RulePlanner())
    assert addons.installed() == addons.parse({"tier": top})
    SparAgent(SparConfig(), robot=None, planner=RulePlanner())
    assert addons.installed() == [] and _changed(before, _snapshot()) == set()


def test_bad_selections_are_config_errors():
    for bad in ({"tier": 7}, {"tier": True}, {"tier": 0, "features": []}, {"features": ["teleport"]},
                {"features": "json_repair"}, {"level": 1}):
        with pytest.raises(ConfigError):
            SparConfig.from_dict({"addons": bad})
    with pytest.raises(ConfigError):
        SparConfig.from_dict({"addons": {"tier": 0}, "open_agent": {"enabled": True}})


def test_configs_without_add_ons_keep_their_hash():
    """The hash of a config without `addons` is computed exactly as before the key existed."""
    for path in sorted((ROOT / "configs" / "experiments").glob("*.yaml")):
        cfg = SparConfig.from_yaml(path)
        if cfg.addons:
            continue
        d = cfg.as_dict()
        for k in ("source_path", "addons"):
            d.pop(k, None)
        for optional in ("open_agent", "real"):
            if not d.get(optional):
                d.pop(optional, None)
        assert cfg.hash() == hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]
    a, b = SparConfig.from_dict({}), SparConfig.from_dict({"addons": {"tier": 0}})
    assert a.hash() != b.hash()


def test_episode_overrides_are_scoped():
    addons.configure({"tier": 0})
    assert addons.enabled("json_repair") and not addons.enabled("no_such_feature")
    with addons.episode_scope():
        addons.override("json_repair", False)
        assert not addons.enabled("json_repair")
    assert addons.enabled("json_repair")
