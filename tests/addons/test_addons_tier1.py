"""Tier 1 add-ons end to end on CPU: SparAgent with a scripted 9B-style planner, a synthetic RGB-D scene and a robot
that teleports and carries boxes (tests/addons/conftest.py). Every test also runs the same episode without the
add-on to show that SPAR's own behaviour is unchanged."""
import pathlib

import numpy as np
import pytest

from spar import SparAgent, SparConfig, addons
from spar.planning.openai_compat import OpenAICompatPlanner

ROOT = pathlib.Path(__file__).resolve().parents[2]

BOX = dict(size_xy=[0.04, 0.04], height=0.06)
PLATE = dict(size_xy=[0.16, 0.16], height=0.015, colour=(230, 230, 230))


@pytest.fixture(autouse=True)
def _clean():
    addons.uninstall()
    yield
    addons.uninstall()


def _agent(world, tier, scene, plan, marks=None):
    cfg = SparConfig.from_yaml(ROOT / "configs" / "experiments" / f"qwen35_9b_tier{tier}.yaml")
    cfg.agent.planner.view_px = 0  # the fake robot has no high-resolution view
    server = world["FakeServer"](plan, marks or (lambda body: {}))
    planner = OpenAICompatPlanner("http://fake/v1", "Qwen3.5-9B", coord_space="norm1000", structured_output=False,
                                  opener=server)
    robot = world["FakeRobot"](scene)
    return SparAgent(cfg, robot, planner=planner), robot, server


def _number_of(world, scene, xy):
    """the mark number the numbered view gives the object at xy"""
    from spar.addons.numbered_marks import objects_from_depth
    objs = objects_from_depth(world["FakeRobot"](scene).observe())
    return 1 + min(range(len(objs)), key=lambda i: np.linalg.norm(np.array(objs[i]["centroid"][:2]) - xy))


def _scene(world, **extra):
    boxes = {"red": dict(BOX, xy=[0.45, -0.10]), "plate": dict(PLATE, xy=[0.55, 0.12])}
    boxes.update(extra)
    return world["Scene"](boxes)


def test_plain_pick_and_place_succeeds_with_every_tier(world):
    for tier in addons.TIERS:
        scene = _scene(world)
        plan = world["plan_json"]({"red": ("red box", "pick_target", 0.45, -0.10, 0.02),
                                   "plate": ("white plate", "place_target", 0.55, 0.12, 0.08)},
                                  [{"pick": "red", "place": "plate"}])
        n = _number_of(world, scene, [0.45, -0.10])
        agent, robot, _ = _agent(world, tier, scene, lambda b: plan, marks=lambda b: {"pick": n, "place": 0})
        tr = agent.run("put the red box on the plate")
        assert tier < 1 or tr["numbered_selection"]["agrees_with_plan"] is True
        assert tr["claimed_success"] is True, (tier, tr.get("failure_category"), tr.get("failure_detail"))
        assert np.allclose(scene.boxes["red"]["xy"], [0.55, 0.12], atol=0.02)
        assert scene.boxes["red"]["base_z"] == pytest.approx(0.015)


def test_multi_step_runs_every_call_of_the_plan(world):
    def run(tier):
        scene = _scene(world, blue=dict(BOX, xy=[0.40, 0.05], colour=(30, 30, 200)))
        plan = world["plan_json"]({"red": ("red box", "pick_target", 0.45, -0.10, 0.02),
                                   "blue": ("blue box", "pick_target", 0.40, 0.05, 0.02),
                                   "plate": ("white plate", "place_target", 0.55, 0.12, 0.08)},
                                  [{"pick": "red", "place": "plate"}, {"pick": "blue", "place": "plate"}])
        agent, _, _ = _agent(world, tier, scene, lambda b: plan)
        return agent.run("put both the red box and the blue box on the plate"), scene

    tr0, s0 = run(0)  # SPAR in simulation: only the first call
    assert tr0["claimed_success"] is True and "steps" not in tr0
    assert np.allclose(s0.boxes["blue"]["xy"], [0.40, 0.05])
    tr1, s1 = run(1)
    assert [st["claimed_success"] for st in tr1["steps"]] == [True, True] and tr1["claimed_success"] is True
    assert [a["step"] for a in tr1["attempts"]] == [0, 1]
    for b in ("red", "blue"):
        assert abs(s1.boxes[b]["xy"][0] - 0.55) < 0.06 and abs(s1.boxes[b]["xy"][1] - 0.12) < 0.06


def test_relative_placement_sets_the_object_down_beside_the_reference(world):
    plan = world["plan_json"]({"red": ("red box", "pick_target", 0.45, -0.10, 0.02),
                               "plate": ("white plate", "reference", 0.55, 0.12, 0.08)},
                              [{"pick": "red", "place": "left_of_plate"}])  # an invented place id
    scene = _scene(world)
    agent, _, _ = _agent(world, 0, scene, lambda b: plan)
    tr = agent.run("put the red box to the left of the plate")
    assert tr["failure_category"] == "relation_or_planning_error"  # SPAR alone: unknown object id
    scene = _scene(world)
    agent, _, server = _agent(world, 1, scene, lambda b: plan)
    tr = agent.run("put the red box to the left of the plate")
    assert "'left_of'" in server.bodies[0]["messages"][0]["content"]  # the prompt offers the relation
    call = tr["plan"]["ordered_skill_calls"][0]
    assert call["semantic_targets"]["place"] == "plate" and call["placement"] == "left_of"
    rp = tr["attempts"][0]["relative_placement"]
    assert rp["free"]["free_check"] == "ok" and tr["claimed_success"] is True
    x, y = scene.boxes["red"]["xy"]
    # left = -y (LIBERO's convention): measured half extents of plate and box + 3 cm from the plate's centre
    assert y == pytest.approx(rp["reference_xy"][1] - (rp["r_ref"] + rp["r_obj"] + 0.03), abs=1e-6)
    assert x == pytest.approx(0.55, abs=0.01) and y + 0.02 < 0.12 - 0.08  # beside the plate, not on it
    assert scene.boxes["red"]["base_z"] == 0.0


def test_free_spot_search_steps_around_an_obstacle(world):
    from spar.addons.relative_placement import _free_spot
    from spar.types import GroundingRequest, GroundingResult, GroundingStatus, GeometryType, SkillRequirements
    scene = _scene(world, green=dict(BOX, xy=[0.55, -0.01], colour=(30, 200, 30)))  # sits on the first spot
    obs = world["FakeRobot"](scene).observe()
    gq = GroundingResult(GroundingStatus.OK, GroundingRequest("plate", GeometryType.SUPPORT_REGION,
                                                              SkillRequirements(0.08)), camera_id="side")
    spot, info = _free_spot(obs, gq, None, np.array([0.55, 0.12]), np.array([0.0, -1.0]), 0.13, 0.02, 0.0)
    assert info["free_check"] == "ok" and (info["step_out_m"] > 0 or info["side_m"] != 0)
    assert np.linalg.norm(spot - np.array([0.55, -0.01])) > 0.035


def test_numbered_selection_corrects_a_wrong_pick_point(world):
    scene = _scene(world, red2=dict(BOX, xy=[0.40, 0.02]))  # a look-alike
    pointing = {"red": ("red box", "pick_target", 0.40, 0.02, 0.02),  # points at the wrong box
                "plate": ("white plate", "place_target", 0.55, 0.12, 0.08)}
    corrected = {"red": ("red box", "pick_target", 0.45, -0.10, 0.02),
                 "plate": ("white plate", "place_target", 0.55, 0.12, 0.08)}
    number = _number_of(world, scene, [0.45, -0.10])

    def plan(body):
        circled = "inside the red circle" in body["messages"][1]["content"][-1]["text"]
        return world["plan_json"](corrected if circled else pointing, [{"pick": "red", "place": "plate"}])

    agent, _, _ = _agent(world, 0, scene, plan)
    agent.run("put the red box with the label on the plate")
    assert np.allclose(scene.boxes["red2"]["xy"][:1], [0.55], atol=0.02)  # SPAR alone moved the look-alike
    scene = _scene(world, red2=dict(BOX, xy=[0.40, 0.02]))
    agent, _, server = _agent(world, 1, scene, plan, marks=lambda b: {"pick": number, "place": 0})
    tr = agent.run("put the red box with the label on the plate")
    rec = tr["numbered_selection"]
    assert rec["status"] == "ok" and rec["chosen"] == number and rec["overridden"] is True
    marks = [b for b in server.bodies if b["messages"][0]["role"] != "system"]
    plans = [b for b in server.bodies if b["messages"][0]["role"] == "system"]
    assert len(marks) == 1 and "Answer with JSON only" in marks[0]["messages"][0]["content"][-1]["text"]
    assert len(plans) == 2 and all("Be brief" in b["messages"][0]["content"] for b in plans)  # plan + repoint: compact
    assert np.allclose(scene.boxes["red"]["xy"], [0.55, 0.12], atol=0.02)
    assert np.allclose(scene.boxes["red2"]["xy"], [0.40, 0.02])


def test_numbered_selection_keeps_the_plan_on_a_bad_answer(world):
    scene = _scene(world)
    plan = world["plan_json"]({"red": ("red box", "pick_target", 0.45, -0.10, 0.02),
                               "plate": ("white plate", "place_target", 0.55, 0.12, 0.08)},
                              [{"pick": "red", "place": "plate"}])
    agent, _, _ = _agent(world, 1, scene, lambda b: plan, marks=lambda b: {"pick": 99})
    tr = agent.run("put the red box on the plate")
    assert tr["numbered_selection"]["status"] == "no_valid_number" and tr["claimed_success"] is True


def test_grasp_fallback_tries_the_other_strategy(monkeypatch):
    from spar.perception.grounding import GeometricGrounder
    from spar.types import GeometryType, GroundingRequest, GroundingResult, GroundingStatus, SkillRequirements
    seen = []

    def fake_ground(self, req, obs):  # stands in for SPAR's grounding: only the rim grasp is feasible
        s = req.skill_requirements.extra.get("grasp_strategy")
        seen.append(s)
        ok = s == "top_down_rim"
        return GroundingResult(GroundingStatus.OK if ok else GroundingStatus.UNSUPPORTED, req,
                               message="" if ok else "no collision-free grasp")

    monkeypatch.setattr(GeometricGrounder, "ground", fake_ground)
    req = GroundingRequest("bowl", GeometryType.GRASP_POSE, SkillRequirements(0.08, {"grasp_strategy": "top_down_center"}))
    g = GeometricGrounder(None, "x", {}, lambda: 0.0)
    try:
        assert g.ground(req, None).status == GroundingStatus.UNSUPPORTED
        addons.configure({"features": ["grasp_fallback"]})
        res = g.ground(req, None)
        assert res.status == GroundingStatus.OK
        assert res.evidence_refs["grasp_fallback"] == "top_down_center->top_down_rim" and seen[-2:] == [
            "top_down_center", "top_down_rim"]
        assert req.skill_requirements.extra["grasp_strategy"] == "top_down_center"  # the request is left as it was
    finally:
        addons.uninstall()  # before monkeypatch restores SPAR's own method
    assert GeometricGrounder.ground is fake_ground
