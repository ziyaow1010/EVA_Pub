"""Tier 2 add-ons on CPU: what they do to the planner's prompt and plans, and their geometry on synthetic data."""
import json
import pathlib

import numpy as np
import pytest

from spar import SparAgent, SparConfig, addons
from spar.planning.openai_compat import OpenAICompatPlanner

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean():
    addons.uninstall()
    yield
    addons.uninstall()


def _plan(instruction, objects, calls, status="ok"):
    """plan_from_json (as patched by the add-ons) on a hand-written answer; objects: id -> role"""
    import spar.planning.vlm as V
    data = {"objects": [{"object_id": k, "description": k.replace("_", " "), "role": r, "point_px": [500, 500],
                         "bbox_px": [400, 400, 600, 600]} for k, r in objects.items()],
            "skill_calls": [dict({"skill_name": "pick_place", "placement": "inside", "relation_constraints": [],
                                  "termination": ""}, **c) for c in calls],
            "status": status, "rationale": ""}
    return V.plan_from_json("t", instruction, json.loads(json.dumps(data)), 1000, 1000, "a", "m", {})


def test_tier2_prompt_offers_the_new_skills_and_placements_in_a_fixed_order():
    seen = []

    def opener(req, timeout=None):
        import io
        seen.append(json.loads(req.data.decode()))
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())

    from spar.types import CameraFrame, CameraStatus, Observation, Pose, RobotState
    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=np.zeros((256, 256, 3), np.uint8))
    obs = Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
    addons.configure({"tier": 2})
    OpenAICompatPlanner("http://fake/v1", "Qwen3.5-9B", structured_output=False, opener=opener).plan("t", "x", obs)
    system = seen[0]["messages"][0]["content"]
    lib = json.loads(system[system.index("Skill library: ") + len("Skill library: "):system.index("\n\nAnswer with")])
    assert list(lib) == ["pick_place", "close_drawer", "open_drawer", "turn_on", "turn_off", "open_door", "close_door"]
    schema = json.loads(system[system.index("JSON schema:\n") + len("JSON schema:\n"):])
    call = schema["properties"]["skill_calls"]["items"]["properties"]
    assert call["skill_name"]["enum"] == ["pick_place", "close_drawer", "open_drawer", "turn_on", "turn_off",
                                          "open_door", "close_door"]
    assert call["placement"]["enum"] == ["inside", "on_top", "left_of", "right_of", "in_front_of", "behind"]
    addons.uninstall()
    import spar.planning.vlm as V
    assert list(V.SKILLS_DOC) == ["pick_place"] and "left_of" not in V.SYSTEM


def test_close_requests_become_close_drawer_calls():
    addons.configure({"tier": 2})
    with addons.episode_scope():  # each plan stands for one episode (SparAgent.run opens the scope)
        p = _plan("close the top drawer of the cabinet", {"top_drawer": "pick_target", "cabinet": "place_target"},
                  [{"pick": "top_drawer", "place": "cabinet"}])
        c = p.ordered_skill_calls[0]
        assert c.skill_name == "pick_place" and c.addon_skill == "close_drawer"
        assert "addon:close_drawer" in c.relation_constraints
        assert not addons.enabled("numbered_selection")  # a plan that starts with a close skips the numbered view
    assert addons.enabled("numbered_selection")
    with addons.episode_scope():
        p = _plan("put the black bowl in the top drawer and close it",
                  {"black_bowl": "pick_target", "top_drawer": "place_target"},
                  [{"pick": "black_bowl", "place": "top_drawer"}])
        assert [getattr(c, "addon_skill", None) for c in p.ordered_skill_calls] == [None, "close_drawer"]
        assert addons.enabled("multi_step") and addons.enabled("numbered_selection")
    p = _plan("put the black bowl in the top drawer", {"black_bowl": "pick_target", "top_drawer": "place_target"},
              [{"pick": "black_bowl", "place": "top_drawer"},
               {"skill_name": "close_drawer", "pick": "top_drawer", "place": "cabinet"}])
    assert len(p.ordered_skill_calls) == 1  # a close the instruction did not ask for is dropped


def test_articulated_skills_are_accepted_and_marked():
    addons.configure({"tier": 2})
    p = _plan("turn on the stove", {"stove_knob": "pick_target"},
              [{"skill_name": "turn_on", "pick": "stove_knob", "place": "stove"}], status="unsupported")
    c = p.ordered_skill_calls[0]
    assert p.status == "ok" and c.addon_skill == "turn_on" and c.semantic_targets["place"] == "stove_knob"
    assert p.usage["articulated_calls"] == ["turn_on"]
    addons.uninstall()
    p = _plan("turn on the stove", {"stove_knob": "pick_target"},
              [{"skill_name": "turn_on", "pick": "stove_knob", "place": "stove"}], status="unsupported")
    assert p.status == "error"  # SPAR alone: unknown place id


def test_relation_reference_and_compartment_phrases():
    addons.configure({"tier": 2})
    p = _plan("put the white bowl to the right of the plate",
              {"white_bowl": "pick_target", "microwave": "place_target", "plate": "reference"},
              [{"pick": "white_bowl", "place": "microwave", "placement": "right_of"}])
    c = p.ordered_skill_calls[0]
    assert c.semantic_targets["place"] == "plate" and c.placement == "right_of"
    p = _plan("place the book in the right compartment of the caddy",
              {"black_book": "pick_target", "desk_caddy": "place_target"},
              [{"pick": "black_book", "place": "right_compartment"}])
    c = p.ordered_skill_calls[0]  # relative_placement read "right" from the id; it is a compartment, not a relation
    assert c.semantic_targets["place"] == "desk_caddy" and c.placement == "inside"


def test_container_center_uses_the_rim_circle_of_a_bowl():
    from spar.perception.grounding import GeometricGrounder
    from spar.types import GeometryType, GroundingRequest, GroundingResult, GroundingStatus, SkillRequirements
    rng = np.random.default_rng(0)
    th = rng.uniform(0, 2 * np.pi, 400)
    rim = np.c_[0.5 + 0.05 * np.cos(th), 0.1 + 0.05 * np.sin(th), np.full(400, 0.06)]
    far_wall = np.c_[rng.uniform(0.535, 0.55, 2000), rng.uniform(0.08, 0.12, 2000), rng.uniform(0.02, 0.05, 2000)]
    pts = np.r_[rim, far_wall]  # a bowl seen from the side: its far inner wall dominates the visible points

    def region():
        g = GeometricGrounder(None, "x", {}, lambda: 0.0)
        res = GroundingResult(GroundingStatus.OK, GroundingRequest("bowl", GeometryType.SUPPORT_REGION,
                                                                   SkillRequirements(0.08)))
        res.region = {}
        return g._support_region(res, pts, 0.0)

    before = region()
    assert before.region["center_xy_m"][0] > 0.505
    addons.configure({"features": ["container_center"]})
    after = region()
    assert np.allclose(after.region["center_xy_m"], [0.5, 0.1], atol=0.003)
    assert after.region["center_source"] == "rim_circle" and np.allclose(after.pose.position_m[:2], [0.5, 0.1], atol=0.003)


def test_descend_tolerance_accepts_a_descent_that_stops_just_short(world):
    from spar.skills.base import Execution

    class Short(world["FakeRobot"]):
        stop_short = 0.0

        def servo_to(self, T, *a):
            T = np.array(T, float)
            T[2, 3] += self.stop_short
            super().servo_to(T, *a)
            return self.stop_short == 0.0, 5

    robot = Short(world["Scene"]({}))
    T = robot.tcp_T_base()
    P = {"pos_tol_m": 0.008, "rot_tol_rad": 0.08, "max_steps_per_segment": 150}
    robot.stop_short = 0.015
    assert Execution(robot, P).move("descend", T, False) is False
    addons.configure({"features": ["descend_tolerance"]})
    ex = Execution(robot, P)
    assert ex.move("descend", T, False) is True and ex.events[-1].kind == "descend_tolerance"
    assert Execution(robot, P).move("lower", T, False) is False  # only the grasp descent
    robot.stop_short = 0.03
    assert Execution(robot, P).move("descend", T, False) is False


# an open drawer in front of a cabinet: floor 15 cm high, walls 20 cm, cabinet top 25 cm
DRAWER_SCENE = {"cabinet": dict(xy=[0.66, 0.0], size_xy=[0.16, 0.30], height=0.25, colour=(150, 100, 60)),
                "floor": dict(xy=[0.49, 0.0], size_xy=[0.18, 0.24], height=0.15),
                "wall_l": dict(xy=[0.49, -0.125], size_xy=[0.18, 0.01], height=0.20),
                "wall_r": dict(xy=[0.49, 0.125], size_xy=[0.18, 0.01], height=0.20),
                "front": dict(xy=[0.395, 0.0], size_xy=[0.01, 0.26], height=0.20)}


def test_drawer_cavity_is_found_from_depth(world):
    from spar.addons.more_skills import drawer_cavity_mask, drawer_geometry
    to_px = world["to_px"]
    obs = world["FakeRobot"](world["Scene"](dict(DRAWER_SCENE))).observe()
    a, b = to_px(0.40, -0.13, 0.2), to_px(0.58, 0.13, 0.2)
    box = [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]
    m, info = drawer_cavity_mask(obs, box)
    assert m is not None and info["floor_z_m"] == pytest.approx(0.15, abs=0.006)
    geo, _ = drawer_geometry(obs, box)
    assert geo is not None and geo["dir"][0] > 0.9  # pushed towards the cabinet (+x here)


def _close_run(world, addon_spec):
    """Dry run of "close the top drawer" through SparAgent (the fake drawer does not move)."""
    import copy
    plan = world["plan_json"]({"top_drawer": ("open top drawer", "pick_target", 0.49, 0.0, 0.13),
                               "cabinet": ("wooden cabinet", "place_target", 0.66, 0.0, 0.15)},
                              [{"skill_name": "close_drawer", "pick": "top_drawer", "place": "cabinet"}])
    cfg = SparConfig.from_yaml(ROOT / "configs" / "experiments" / "qwen35_9b_tier2.yaml")
    cfg.agent.planner.view_px = 0
    cfg.addons = addon_spec
    server = world["FakeServer"](lambda b: plan, lambda b: {})
    planner = OpenAICompatPlanner("http://fake/v1", "Qwen3.5-9B", coord_space="norm1000", structured_output=False,
                                  opener=server)
    robot = world["FakeRobot"](world["Scene"](copy.deepcopy(DRAWER_SCENE)))
    return SparAgent(cfg, robot, planner=planner).run("close the top drawer")


def test_close_drawer_skill_runs_through_the_agent(world):
    tr = _close_run(world, {"tier": 2})  # the articulated skill: push the handle / front panel
    art = tr["articulated"][0]
    assert art["skill"] == "close_drawer" and art["close_push"]["progress_m"] and "error" not in art["handle"]
    assert "articulated_errors" not in tr and "numbered_selection" not in tr  # skipped for the episode
    tr = _close_run(world, {"features": ["json_repair", "json_retry", "close_drawer"]})  # the cavity-based push
    rec = tr["close_drawer"][0]
    assert rec["cavity"][0]["floor_z_m"] == pytest.approx(0.15, abs=0.006) and len(rec["pushes"]) == 2
    assert rec["closed"] is False and tr["failure_category"] == "manipulation_pose_error"  # the fake drawer never moves
    assert "close_drawer_error" not in tr
    tr = _close_run(world, {"tier": 1})  # without the add-on SPAR reports the skill as unsupported
    assert tr["failure_category"] == "unsupported"
