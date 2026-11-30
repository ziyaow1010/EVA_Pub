"""compact_plan: the request the planner sends equals what the measured runs sent (their transform is kept below
verbatim as the reference), alone and together with the add-ons that also edit the prompt and the schema."""
import io
import json

import numpy as np
import pytest

from spar import addons
from spar.planning.openai_compat import OpenAICompatPlanner
from spar.types import CameraFrame, CameraStatus, Observation, Pose, RobotState


def _reference(system, schema):
    """The transform as it ran in the measured runs (verbatim)."""
    s = json.loads(json.dumps(schema))
    for k in ("task_understanding", "rationale"):
        s["properties"].pop(k, None)
    s["required"] = [k for k in s["required"] if k not in ("task_understanding", "rationale")]
    sc = s["properties"]["skill_calls"]["items"]
    for k in ("grasp_reason", "approach_reason", "relation_constraints", "termination"):
        sc["properties"].pop(k, None)
    sc["required"] = [k for k in sc["required"] if k in sc["properties"]]
    i0 = system.index("Work through the task"); i1 = system.index("Then list every distinct object")
    system = (system[:i0] + "Be brief: no explanations or reasoning text in the answer.\n\n"
              + system[i1:].replace("Then list every distinct object you see (objects), each with a description that "
                                    "separates it from look-alikes",
                                    "List only the objects the instruction names, their look-alikes and the "
                                    "destination (objects), each with a description of at most 8 words that "
                                    "separates it from look-alikes").replace(" Give approach_reason.", ""))
    return system, s


COMPACT_ANSWER = {"objects": [{"object_id": "can", "description": "red can", "role": "pick_target",
                               "point_px": [300, 400], "bbox_px": [280, 380, 320, 420]},
                              {"object_id": "basket", "description": "basket", "role": "place_target",
                               "point_px": [600, 400], "bbox_px": [520, 330, 680, 470]}],
                  "skill_calls": [{"skill_name": "pick_place", "pick": "can", "place": "basket",
                                   "grasp_strategy": "top_down_center", "grasp_point_px": [300, 400],
                                   "approach": "top_down", "placement": "inside"}],
                  "status": "ok"}


@pytest.fixture(autouse=True)
def _clean():
    addons.uninstall()
    yield
    addons.uninstall()


def _sent(replies=None):
    """(system message, user text) of each request one plan() call sends"""
    replies = list(replies or [json.dumps(COMPACT_ANSWER)])
    bodies = []

    def opener(req, timeout=None):
        bodies.append(json.loads(req.data.decode()))
        r = replies.pop(0)
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": r}, "finish_reason": "stop"}]}).encode())

    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=np.zeros((256, 256, 3), np.uint8))
    obs = Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))
    planner = OpenAICompatPlanner("http://fake/v1", "Qwen3.5-9B", coord_space="norm1000", structured_output=False,
                                  opener=opener)
    plan = planner.plan("t", "put the can in the basket", obs)
    return plan, [(b["messages"][0]["content"], b["messages"][1]["content"][-1]["text"]) for b in bodies]


def _expected():
    """the reference transform applied to the prompt and schema as currently patched (what plan() formats)"""
    import spar.planning.vlm as V
    system = V.SYSTEM.format(w=1000, h=1000, skills=json.dumps(V.SKILLS_DOC), grasps=json.dumps(V.GRASP_STRATEGIES),
                             approaches=json.dumps(V.APPROACHES), reach_cm=75, gripper=V.DEFAULT_GRIPPER)
    system, schema = _reference(system, V.PLAN_SCHEMA)
    return system + "\n\nAnswer with one JSON object only, matching this JSON schema:\n" + json.dumps(schema), schema


@pytest.mark.parametrize("spec", [{"features": ["compact_plan"]},
                                  {"features": ["compact_plan", "relative_placement"]},
                                  {"tier": 0}, {"tier": 1}, {"tier": 2}], ids=str)
def test_request_equals_the_measured_runs(spec):
    addons.configure(spec)
    plan, sent = _sent()
    want, schema = _expected()
    assert sent[0][0] == want and sent[0][1] == "Instruction: put the can in the basket"
    assert plan.status == "ok" and plan.ordered_skill_calls[0].semantic_targets == {"pick": "can", "place": "basket"}
    assert set(schema["required"]) == {"objects", "skill_calls", "status"}
    call = schema["properties"]["skill_calls"]["items"]["properties"]
    assert not {"grasp_reason", "approach_reason", "relation_constraints", "termination"} & set(call)
    assert "Work through the task" not in want and "Give approach_reason" not in want
    if "relative_placement" in addons.installed():  # its prompt sentence and placements survive the compaction
        assert "'on_top' of a support, or - when the instruction puts the object NEXT TO" in want
        assert call["placement"]["enum"][-4:] == ["left_of", "right_of", "in_front_of", "behind"]


def test_off_by_default_and_the_retry_restates_the_compact_keys():
    _, sent = _sent([json.dumps(COMPACT_ANSWER)])
    assert "Work through the task" in sent[0][0]  # SPAR's own request
    addons.configure({"tier": 0})
    plan, sent = _sent(["{\"objects\": [", json.dumps(COMPACT_ANSWER)])
    assert plan.status == "ok" and len(sent) == 2
    assert "all required keys (objects, skill_calls, status)" in sent[1][1]
