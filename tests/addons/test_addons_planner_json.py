"""OpenAICompatPlanner's opt-in JSON repair and retry (no network: the HTTP opener is faked)."""
import io
import json
import urllib.error

import numpy as np

from spar.planning.openai_compat import OpenAICompatPlanner, unwrap_schema_shaped
from spar.planning.vlm import PLAN_SCHEMA
from spar.types import CameraFrame, CameraStatus, Observation, Pose, RobotState

GOOD = {"task_understanding": {"goal_state": "can in basket", "constraints": [], "target_object_analysis": "",
                               "steps": []},
        "objects": [{"object_id": "can", "description": "red can", "role": "pick_target", "point_px": [300, 400],
                     "bbox_px": [280, 380, 320, 420]},
                    {"object_id": "basket", "description": "basket", "role": "place_target", "point_px": [600, 400],
                     "bbox_px": [520, 330, 680, 470]}],
        "skill_calls": [{"skill_name": "pick_place", "pick": "can", "place": "basket",
                         "grasp_strategy": "top_down_center", "grasp_point_px": [300, 400], "grasp_reason": "",
                         "approach": "top_down", "approach_reason": "", "placement": "inside",
                         "relation_constraints": [], "termination": ""}],
        "status": "ok", "rationale": "the can goes into the basket"}


class FakeServer:
    """Answers each chat-completions request with the next canned reply text (or raises it if it is an exception)."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.bodies = []

    def __call__(self, req, timeout=None):
        self.bodies.append(json.loads(req.data.decode()))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        resp = {"choices": [{"message": {"content": r}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        return io.BytesIO(json.dumps(resp).encode())


def _obs():
    cam = CameraFrame("side", CameraStatus.AVAILABLE, 0.0, rgb=np.zeros((256, 256, 3), np.uint8))
    return Observation("o", 0.0, {"side": cam}, RobotState(0.0, None, Pose([0, 0, 0], [0, 0, 0, 1]), 0.08, False))


def _planner(server, repair=False, retries=0):
    p = OpenAICompatPlanner("http://fake/v1", "Qwen3.5-9B", coord_space="norm1000", structured_output=False,
                            opener=server)
    p.json_repair, p.json_retries = repair, retries
    return p


def test_both_switches_are_off_by_default():
    assert OpenAICompatPlanner.json_repair is False and OpenAICompatPlanner.json_retries == 0


def test_unwrap_lifts_an_answer_written_inside_the_schema_shape():
    shaped = {"type": "object", "properties": dict(GOOD)}
    usage = {}
    out = unwrap_schema_shaped(shaped, PLAN_SCHEMA, usage)
    assert out == GOOD and usage["schema_unwrapped"] == 1


def test_unwrap_lifts_keys_that_a_misplaced_brace_put_inside_task_understanding():
    rest = {k: v for k, v in GOOD.items() if k != "task_understanding"}
    nested = {"task_understanding": dict(GOOD["task_understanding"], **rest)}
    out = unwrap_schema_shaped(nested, PLAN_SCHEMA, {})
    assert set(out) == set(PLAN_SCHEMA["required"]) and out["skill_calls"] == GOOD["skill_calls"]


def test_unwrap_skips_schema_descriptors_and_leaves_incomplete_answers_alone():
    # "objects" given only as a schema descriptor: it is not an answer, so nothing can be lifted
    bad = {"type": "object", "properties": dict(GOOD, objects={"type": "array", "items": {"type": "object"}})}
    assert unwrap_schema_shaped(bad, PLAN_SCHEMA, {}) is bad
    partial = {"status": "ok"}
    assert unwrap_schema_shaped(partial, PLAN_SCHEMA, {}) is partial
    assert unwrap_schema_shaped(GOOD, PLAN_SCHEMA, {}) is GOOD
    assert unwrap_schema_shaped(None, PLAN_SCHEMA, {}) is None


def test_repair_off_keeps_the_old_behaviour_and_repair_on_recovers_the_plan():
    shaped = json.dumps({"type": "object", "properties": GOOD})
    p = _planner(FakeServer([shaped]))
    assert p.plan("t", "put the can in the basket", _obs()).status == "error"
    p = _planner(FakeServer([shaped]), repair=True)
    plan = p.plan("t", "put the can in the basket", _obs())
    assert plan.status == "ok" and plan.usage["schema_unwrapped"] == 1
    assert [o.object_id for o in plan.object_queries] == ["can", "basket"]


def test_one_retry_after_an_incomplete_reply():
    cut = json.dumps(GOOD)[:700]  # stopped mid-JSON
    server = FakeServer([cut, json.dumps(GOOD)])
    plan = _planner(server, retries=1).plan("t", "put the can in the basket", _obs())
    assert plan.status == "ok"
    assert plan.usage["json_retries"] == 1 and plan.usage["json_retry_ok"] is True and plan.usage["agent_calls"] == 2
    first, second = server.bodies
    assert first["messages"][1]["content"][-1]["text"] == "Instruction: put the can in the basket"
    assert second["messages"][1]["content"][-1]["text"].startswith("Instruction: put the can in the basket\n\nIMPORTANT")
    assert second["messages"][0] == first["messages"][0]  # same system prompt (schema in the prompt)


def test_no_retry_by_default_and_none_after_a_transport_failure():
    server = FakeServer([json.dumps(GOOD)[:700]])
    plan = _planner(server).plan("t", "put the can in the basket", _obs())
    assert plan.status == "error" and len(server.bodies) == 1
    server = FakeServer([urllib.error.URLError("connection refused")])
    plan = _planner(server, retries=1).plan("t", "put the can in the basket", _obs())
    assert plan.status == "error" and len(server.bodies) == 1 and "request_failed" in plan.rationale


def test_a_failed_retry_reports_the_first_error():
    server = FakeServer(["no json here", "still no json"])
    plan = _planner(server, retries=1).plan("t", "put the can in the basket", _obs())
    assert plan.status == "error" and plan.usage["json_retries"] == 1 and "no complete JSON answer" in plan.rationale
