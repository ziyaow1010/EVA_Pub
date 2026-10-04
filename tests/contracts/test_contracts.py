import numpy as np
import pytest

from spar.planning import RulePlanner
from spar.types import (ErrorCode, GeometryType, GroundingRequest, GroundingResult, GroundingStatus, Pose,
                                 SkillRequirements)
from spar.skills import ContractError, PickPlaceSkill


def compile_contract(pick, place, params, workspace, now=None):
    return PickPlaceSkill().compile({"pick": pick, "place": place}, params, workspace)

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
    p = RulePlanner().plan("t", "pick up the alphabet soup and place it in the basket")
    assert p.status == "ok"
    assert [o.description for o in p.object_queries] == ["alphabet soup", "basket"]
    assert all(o.point_hint_px is None for o in p.object_queries)
    assert RulePlanner().plan("t", "open the drawer").status == "unsupported"


def test_vlm_plan_validation_rejects_metric_fields_and_bad_refs():
    from spar.planning.claude import plan_from_json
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
    from spar.planning.claude import ClaudeAPIPlanner
    from spar.types import CameraFrame, CameraStatus, Observation, Pose, RobotState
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
    planner = ClaudeAPIPlanner(client=client)
    planner.view_upscale = 1  # request shape only; coordinate mapping is tested separately
    p = planner.plan("t", "pick up the tomato sauce and place it in the basket", obs)
    assert p.status == "ok" and p.object_queries[0].point_hint_px == [98, 148]
    assert p.object_queries[1].bbox_hint_px == [178, 105, 238, 161]
    assert seen["model"] == "claude-opus-5" and seen["thinking"] == {"type": "adaptive"}
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert seen["messages"][0]["content"][0]["type"] == "image"
    assert p.usage["tokens_in"] == 1000


def test_agent_self_check_is_discriminative_over_all_plan_objects():
    import json
    import types
    import numpy as np
    from spar.planning.claude import ClaudeAPIPlanner, verify_targets
    from spar.types import CameraFrame, CameraStatus, ObjectQuery, Observation, Pose, RobotState
    reply = {"targets": [{"object_id": "a", "chosen_object_id": "c", "mask_ok": False,
                          "reason": "the selected bottle is the bbq sauce; ketchup is object c"},
                         {"object_id": "b", "chosen_object_id": "b", "mask_ok": True, "reason": "basket"}]}
    seen = {}

    class FakeMessages:
        def create(self, **kw):
            seen.update(kw)
            return types.SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                                         usage=types.SimpleNamespace(input_tokens=3000, output_tokens=150),
                                         content=[types.SimpleNamespace(type="text", text=json.dumps(reply))])
    agent = ClaudeAPIPlanner(client=types.SimpleNamespace(beta=types.SimpleNamespace(messages=FakeMessages())))
    rgb = np.zeros((256, 256, 3), np.uint8)
    m1 = np.zeros((256, 256), bool); m1[130:160, 90:105] = True
    m2 = np.zeros((256, 256), bool); m2[105:160, 180:235] = True
    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=rgb)
    obs = Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
    a = ObjectQuery("a", "ketchup", "pick_target", [95, 146])
    b = ObjectQuery("b", "basket", "place_target", [208, 133], [178, 105, 240, 163])
    c = ObjectQuery("c", "red bottle", "distractor", [65, 117])
    out = verify_targets(agent, obs, [a, b], [m1, m2], [a, b, c])
    imgs = [x for x in seen["messages"][0]["content"] if x["type"] == "image"]
    assert len(imgs) == 4  # overlay + crops of all three plan objects
    t = {x["object_id"]: x for x in out["targets"]}
    assert t["a"]["chosen_object_id"] == "c" and not t["a"]["is_correct"] and t["b"]["is_correct"]


def test_planner_upscales_the_view_and_maps_points_back():
    import json
    import types
    import numpy as np
    from spar.planning.claude import ClaudeAPIPlanner
    from spar.types import CameraFrame, CameraStatus, Observation, Pose, RobotState
    plan = {"status": "ok", "rationale": "", "objects": [
        {"object_id": "a", "description": "can", "role": "pick_target", "point_px": [294, 444],
         "bbox_px": [270, 420, 318, 468]},
        {"object_id": "b", "description": "basket", "role": "place_target", "point_px": [624, 399],
         "bbox_px": [534, 315, 720, 489]}],
        "skill_calls": [{"skill_name": "pick_place", "pick": "a", "place": "b", "relation_constraints": [],
                         "termination": ""}]}

    class FakeMessages:
        def create(self, **kw):
            FakeMessages.kw = kw
            return types.SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                                         usage=types.SimpleNamespace(input_tokens=1, output_tokens=1),
                                         content=[types.SimpleNamespace(type="text", text=json.dumps(plan))])
    agent = ClaudeAPIPlanner(client=types.SimpleNamespace(beta=types.SimpleNamespace(messages=FakeMessages())))
    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=np.zeros((256, 256, 3), np.uint8))
    obs = Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
    p = agent.plan("t", "pick up the can and place it in the basket", obs)
    assert "768 wide and 768 high" in FakeMessages.kw["system"]
    assert p.object_queries[0].point_hint_px == [98, 148]
    assert p.object_queries[1].bbox_hint_px == [178, 105, 240, 163]


def test_config_rejects_unknown_keys_and_validates():
    from spar.config import ConfigError, SparConfig
    with pytest.raises(ConfigError):
        SparConfig.from_dict({"agent": {"planer": {"kind": "rule"}}})  # typo must not be ignored
    with pytest.raises(ConfigError):
        SparConfig.from_dict({"agent": {"planner": {"kind": "gpt"}}})
    with pytest.raises(ConfigError):
        SparConfig.from_dict({"agent": {"planner": {"kind": "claude_code"}}})  # needs cli_path
    cfg = SparConfig.from_dict({"agent": {"closed_loop": {"max_attempts": 2}}})
    assert cfg.agent.closed_loop.max_attempts == 2 and cfg.agent.planner.kind == "rule"


def test_all_shipped_experiment_configs_load():
    import pathlib
    from spar.config import SparConfig
    root = pathlib.Path(__file__).resolve().parents[2] / "configs" / "experiments"
    files = sorted(root.glob("*.yaml"))
    assert files
    for f in files:
        SparConfig.from_yaml(f)


def test_skill_registry_and_split_pick_place():
    from spar.skills import SKILL_REGISTRY, get_skill
    assert {"pick_place", "pick", "place", "look", "go_home", "move_to"} <= set(SKILL_REGISTRY)
    with pytest.raises(KeyError):
        get_skill("teleport")
    pick_cmd = get_skill("pick").compile({"pick": _g(GeometryType.GRASP_POSE)}, SKILL, WS)
    assert pick_cmd.pose_count == 1
    with pytest.raises(ContractError):  # place needs the held object's pick information
        get_skill("place").compile({"place": _g(GeometryType.SUPPORT_REGION)}, SKILL, WS)
    params = dict(SKILL, object_bottom_below_tcp_m=0.04, held_orientation_xyzw=[1, 0, 0, 0])
    place_cmd = get_skill("place").compile({"place": _g(GeometryType.SUPPORT_REGION)}, params, WS)
    assert np.isclose(place_cmd.key_poses["place"].position_m[2], 0.06 + 0.04 + 0.03)


def test_planner_uses_native_hires_view_and_maps_points_back():
    import json
    import types
    import numpy as np
    from spar.planning.claude import ClaudeAPIPlanner
    from spar.types import CameraFrame, CameraStatus, Observation, Pose, RobotState
    plan = {"task_understanding": {"goal_state": "", "constraints": [], "target_object_analysis": "", "steps": []},
            "status": "ok", "rationale": "", "objects": [
        {"object_id": "a", "description": "can", "role": "pick_target", "point_px": [256, 488], "bbox_px": [220, 440, 300, 540]},
        {"object_id": "b", "description": "basket", "role": "place_target", "point_px": [820, 540], "bbox_px": [704, 420, 944, 660]}],
        "skill_calls": [{"skill_name": "pick_place", "pick": "a", "place": "b", "grasp_strategy": "top_down_center",
                         "grasp_point_px": [256, 488], "grasp_reason": "", "placement": "inside",
                         "relation_constraints": [], "termination": ""}]}

    class FakeMessages:
        def create(self, **kw):
            FakeMessages.kw = kw
            return types.SimpleNamespace(stop_reason="end_turn", model=kw["model"],
                                         usage=types.SimpleNamespace(input_tokens=1, output_tokens=1),
                                         content=[types.SimpleNamespace(type="text", text=json.dumps(plan))])
    agent = ClaudeAPIPlanner(client=types.SimpleNamespace(beta=types.SimpleNamespace(messages=FakeMessages())))
    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=np.zeros((256, 256, 3), np.uint8),
                      rgb_hires=np.zeros((1024, 1024, 3), np.uint8))
    obs = Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
    p = agent.plan("t", "pick up the can and place it in the basket", obs)
    assert "1024 wide and 1024 high" in FakeMessages.kw["system"] and p.usage["view_is_native_hires"]
    assert p.object_queries[0].point_hint_px == [64, 122]
    assert p.ordered_skill_calls[0].grasp_point_px == [64, 122]
    assert p.ordered_skill_calls[0].grasp_strategy == "top_down_center"
    assert p.task_understanding["goal_state"] == ""


def test_verifier_uses_3d_evidence_not_a_stale_pixel():
    """After a successful placement a neighbour may stand where the object's old pixel was; the verifier must
    still claim success (pick site empty in 3D, container gained points)."""
    from spar.types import (CameraFrame, CameraIntrinsics, CameraStatus, ExecutionResult, ExecutionStatus,
                            Observation, RobotState)
    from spar.verification import verify_pick_place

    def obs_from_points(pts):
        # trivial camera: identity extrinsics, one pixel per point (the verifier only needs base-frame points)
        n = len(pts)
        K = CameraIntrinsics(fx=1.0, fy=1.0, cx=0.0, cy=0.0, width=n, height=1)
        z = pts[:, 2]
        T = np.eye(4)
        # back-projection gives ((u-cx)/fx*z, 0, z); choose a camera frame where that reproduces the points
        depth = np.ones((1, n), np.float32)
        cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=np.zeros((1, n, 3), np.uint8), rgb_intrinsics=K,
                          depth_m=depth, depth_intrinsics=K, validity_mask=np.ones((1, n), bool), T_base_camera=T)
        o = Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
        o._pts = pts
        return o

    import spar.verification as V
    orig = V._side_points
    V._side_points = lambda o: o._pts
    try:
        rng = np.random.RandomState(0)
        obj = np.c_[rng.uniform(0.49, 0.51, 80), rng.uniform(-0.21, -0.19, 80), rng.uniform(0.012, 0.05, 80)]
        in_basket = np.c_[rng.uniform(0.58, 0.64, 80), rng.uniform(0.23, 0.29, 80), rng.uniform(0.03, 0.07, 80)]
        table = np.c_[rng.uniform(0.3, 0.8, 500), rng.uniform(-0.4, 0.4, 500), np.zeros(500)]
        region = {"aabb_xy_m": [[0.54, 0.19], [0.68, 0.33]], "rim_z_m": 0.14, "inner_floor_z_est_m": 0.01}
        ok = ExecutionResult(ExecutionStatus.SUCCEEDED, ErrorCode.NONE, None, [], 1.0, 1.0, 0, None, 9)
        before = obs_from_points(np.vstack([table, obj]))
        placed = obs_from_points(np.vstack([table, in_basket]))
        still = obs_from_points(np.vstack([table, obj]))
        gone = obs_from_points(table)
        args = dict(pick_xyz=[0.50, -0.20, 0.05], pick_height_m=0.05, table_z=0.0, place_region=region, result=ok)
        assert verify_pick_place(before, placed, **args).success_claimed is True
        assert verify_pick_place(before, still, **args).success_claimed is False
        assert verify_pick_place(before, gone, **args).success_claimed is None
    finally:
        V._side_points = orig


def test_libero_plus_instruction_tags_are_stripped_but_words_are_kept():
    import re
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[2] / "src" / "spar_bench" / "libero" / "env.py").read_text()
    ns = {}
    exec(src[src.index("def clean_instruction"):src.index("class LiberoSim:")], ns)  # no simulator imports needed
    c = ns["clean_instruction"]
    assert c("pick up the alphabet soup and place it in the basket view 0 0 100 0 0 initstate 11") == \
        "pick up the alphabet soup and place it in the basket"
    assert c("pick up the black bowl on the table and place it on the plate") == \
        "pick up the black bowl on the table and place it on the plate"
    assert c("turn on the light view 0 -15 100 0 0 initstate 0 noise 12") == "turn on the light"


def test_openai_compat_planner_norm1000_coords_and_thinking_output():
    import io
    import json
    import numpy as np
    from spar.planning.openai_compat import OpenAICompatPlanner, extract_json
    from spar.types import CameraFrame, CameraStatus, Observation, Pose, RobotState
    assert extract_json('<think>the can is {left}</think>\n```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    assert extract_json("no json here") is None
    plan = {"task_understanding": {"goal_state": "", "constraints": [], "target_object_analysis": "", "steps": []},
            "status": "ok", "rationale": "", "objects": [
        {"object_id": "a", "description": "can", "role": "pick_target", "point_px": [250, 476], "bbox_px": [215, 430, 293, 527]},
        {"object_id": "b", "description": "basket", "role": "place_target", "point_px": [801, 527], "bbox_px": [688, 410, 922, 645]}],
        "skill_calls": [{"skill_name": "pick_place", "pick": "a", "place": "b", "grasp_strategy": "top_down_center",
                         "grasp_point_px": [250, 476], "grasp_reason": "", "approach": "top_down", "approach_reason": "",
                         "placement": "inside", "relation_constraints": [], "termination": ""}]}
    seen = []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def opener(req, timeout=None):
        body = json.loads(req.data.decode())
        seen.append(body)
        text = "<think>look at the labels first</think>\n" + json.dumps(plan)
        return Resp(json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 1500, "completion_tokens": 700}}).encode())
    pl = OpenAICompatPlanner("http://127.0.0.1:1/v1", "Qwen/Qwen3-VL-8B-Thinking", coord_space="norm1000", opener=opener)
    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=np.zeros((256, 256, 3), np.uint8),
                      rgb_hires=np.zeros((1024, 1024, 3), np.uint8))
    obs = Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
    p = pl.plan("t", "pick up the can and place it in the basket", obs)
    assert p.status == "ok" and p.usage["coord_space"] == "norm1000" and p.usage["tokens_out"] == 700
    assert np.allclose(p.object_queries[0].point_hint_px, [64.0, 121.856])  # 250/1000*256, 476/1000*256
    assert np.allclose(p.object_queries[1].bbox_hint_px, [176.128, 104.96, 236.032, 165.12])
    assert "1000 wide and 1000 high" in seen[0]["messages"][0]["content"]
    assert seen[0]["response_format"]["type"] == "json_schema"
    assert seen[0]["messages"][1]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")
