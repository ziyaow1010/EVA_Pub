import numpy as np
import pytest

from robot_agent.agent import RuleBasedAgent
from robot_agent.schemas import (ErrorCode, GeometryType, GroundingRequest, GroundingResult, GroundingStatus, Pose,
                                 SkillRequirements)
from robot_agent.skills.pick_place import ContractError, compile_contract

SKILL = dict(approach_clearance_m=0.1, transport_clearance_m=0.12, release_clearance_m=0.03,
             empty_grasp_width_m=0.004, pos_tol_m=0.008, rot_tol_rad=0.08, max_steps_per_segment=150,
             gripper_steps=15, timeout_s=60, local_retry_budget=1)
WS = {"x": [0.2, 1.0], "y": [-0.6, 0.6], "z": [-0.1, 0.8]}


def _g(kind, status=GroundingStatus.OK, pos=(0.5, 0.1, 0.05)):
    req = GroundingRequest("x", kind, SkillRequirements(0.08))
    g = GroundingResult(status=status, request=req, timestamp=1.0, observation_id="obs1")
    g.pose = Pose(list(pos), [1, 0, 0, 0])
    g.region = {"object_bottom_below_tcp_m": 0.04, "rim_z_m": 0.06, "center_xy_m": [0.4, -0.2],
                "aabb_xy_m": [[0.35, -0.25], [0.45, -0.15]]}
    return g


def test_two_pose_contract_and_release_height_uses_object_offset():
    cmd = compile_contract(_g(GeometryType.GRASP_POSE), _g(GeometryType.SUPPORT_REGION), SKILL, WS, 1.0)
    assert cmd.pose_count == 2 and set(cmd.key_poses) == {"pick", "place"}
    # TCP is NOT sent to the container floor: rim + held-object offset + clearance
    assert np.isclose(cmd.key_poses["place"].position_m[2], 0.06 + 0.04 + 0.03)
    assert all(p.frame == "base" for p in cmd.key_poses.values())


@pytest.mark.parametrize("status", [GroundingStatus.AMBIGUOUS, GroundingStatus.INSUFFICIENT_DEPTH,
                                    GroundingStatus.STALE, GroundingStatus.NOT_FOUND])
def test_bad_grounding_is_never_executed(status):
    with pytest.raises(ContractError):
        compile_contract(_g(GeometryType.GRASP_POSE, status), _g(GeometryType.SUPPORT_REGION), SKILL, WS, 1.0)


def test_out_of_workspace_rejected():
    with pytest.raises(ContractError) as e:
        compile_contract(_g(GeometryType.GRASP_POSE, pos=(2.0, 0, 0.05)), _g(GeometryType.SUPPORT_REGION), SKILL, WS, 1)
    assert e.value.code == ErrorCode.OUT_OF_WORKSPACE


def test_rule_agent_emits_no_coordinates():
    p = RuleBasedAgent().plan("t", "pick up the alphabet soup and place it in the basket")
    assert p.status == "ok"
    assert [o.description for o in p.object_queries] == ["alphabet soup", "basket"]
    assert all(o.point_hint_px is None for o in p.object_queries)
    assert RuleBasedAgent().plan("t", "open the drawer").status == "unsupported"


def test_vlm_plan_validation_rejects_metric_fields_and_bad_refs():
    from robot_agent.agent.vlm import plan_from_json
    good = {"status": "ok", "rationale": "", "objects": [
        {"object_id": "a", "description": "red soup can", "role": "pick_target", "point_px": [120, 110]},
        {"object_id": "b", "description": "wicker basket", "role": "place_target", "point_px": [400, 999]}],
        "skill_calls": [{"skill_name": "pick_place", "pick": "a", "place": "b", "relation_constraints": [],
                         "termination": "a in b"}]}
    p = plan_from_json("t", "i", good, 256, 256, "x", "m", {})
    assert p.status == "ok" and p.object_queries[0].point_hint_px == [120, 110]
    assert p.object_queries[1].point_hint_px is None  # out-of-image hint dropped
    bad = dict(good, objects=[dict(good["objects"][0], position_m=[0.1, 0.2, 0.3])])
    assert plan_from_json("t", "i", bad, 256, 256, "x", "m", {}).status == "error"
    dangling = dict(good, skill_calls=[dict(good["skill_calls"][0], place="zzz")])
    assert plan_from_json("t", "i", dangling, 256, 256, "x", "m", {}).status == "error"


def test_claude_agent_request_shape_and_parsing_with_fake_client():
    """API path is exercised end to end without network: request fields and plan parsing."""
    import json
    import types
    import numpy as np
    from robot_agent.agent.vlm import ClaudeVLMAgent
    from robot_agent.schemas import CameraFrame, CameraStatus, Observation, Pose, RobotState
    plan = {"status": "ok", "rationale": "", "objects": [
        {"object_id": "a", "description": "red soup can", "role": "pick_target", "point_px": [98, 148]},
        {"object_id": "b", "description": "basket", "role": "place_target", "point_px": [208, 147],
         "bbox_px": [178, 105, 238, 161]}],
        "skill_calls": [{"skill_name": "pick_place", "pick": "a", "place": "b", "relation_constraints": [],
                         "termination": "a in b"}]}
    seen = {}

    class FakeMessages:
        def create(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                                         usage=types.SimpleNamespace(input_tokens=1000, output_tokens=200),
                                         content=[types.SimpleNamespace(type="text", text=json.dumps(plan))])
    client = types.SimpleNamespace(beta=types.SimpleNamespace(messages=FakeMessages()))
    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=np.zeros((256, 256, 3), np.uint8))
    obs = Observation("o1", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
    p = ClaudeVLMAgent(client=client).plan("t", "pick up the tomato sauce and place it in the basket", obs)
    assert p.status == "ok" and p.object_queries[0].point_hint_px == [98, 148]
    assert p.object_queries[1].bbox_hint_px == [178, 105, 238, 161]
    assert seen["model"] == "claude-opus-5" and seen["thinking"] == {"type": "adaptive"}
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert seen["messages"][0]["content"][0]["type"] == "image"
    assert p.usage["tokens_in"] == 1000


def test_agent_self_check_request_and_correction_parsing():
    import json
    import types
    import numpy as np
    from robot_agent.agent.vlm import ClaudeVLMAgent, verify_targets
    from robot_agent.schemas import CameraFrame, CameraStatus, ObjectQuery, Observation, Pose, RobotState
    reply = {"targets": [{"object_id": "a", "is_correct": False, "corrected_point_px": [67, 123],
                          "reason": "highlighted a bottle, not the pudding box"},
                         {"object_id": "b", "is_correct": True, "corrected_point_px": [], "reason": "basket"}]}
    seen = {}

    class FakeMessages:
        def create(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                                         usage=types.SimpleNamespace(input_tokens=3000, output_tokens=150),
                                         content=[types.SimpleNamespace(type="text", text=json.dumps(reply))])
    agent = ClaudeVLMAgent(client=types.SimpleNamespace(beta=types.SimpleNamespace(messages=FakeMessages())))
    rgb = np.zeros((256, 256, 3), np.uint8)
    m1 = np.zeros((256, 256), bool); m1[110:130, 140:150] = True
    m2 = np.zeros((256, 256), bool); m2[105:160, 180:235] = True
    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=rgb)
    obs = Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
    out = verify_targets(agent, obs, [ObjectQuery("a", "chocolate pudding", "pick_target"),
                                      ObjectQuery("b", "basket", "place_target")], [m1, m2])
    imgs = [c for c in seen["messages"][0]["content"] if c["type"] == "image"]
    assert len(imgs) == 3  # full overlay + two crops
    assert out["targets"][0]["corrected_point_px"] == [67, 123] and out["targets"][1]["is_correct"]
