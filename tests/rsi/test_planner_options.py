"""The OpenAI-compatible planner's options for small open models: thinking switch, JSON retry, schema unwrap."""
import io
import json

from spar.planning.openai_compat import OpenAICompatPlanner, unwrap_schema_shaped

SCHEMA = {"type": "object", "required": ["objects", "skill_calls"],
          "properties": {"objects": {"type": "array"}, "skill_calls": {"type": "array"}}}


def endpoint(replies):
    sent = []

    def opener(req, timeout=None):
        sent.append(json.loads(req.data.decode()))
        text = replies[min(len(sent), len(replies)) - 1]
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 1, "completion_tokens": 1}}).encode())
    return opener, sent


def planner(opener, **kw):
    return OpenAICompatPlanner("http://x/v1", "m", structured_output=False, opener=opener, **kw)


def test_thinking_is_set_in_every_request_when_configured():
    opener, sent = endpoint(['{"objects": [], "skill_calls": []}'])
    data, _ = planner(opener, thinking=False)._ask("s", [], "t", SCHEMA)
    assert data == {"objects": [], "skill_calls": []}
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}
    opener, sent = endpoint(['{"objects": [], "skill_calls": []}'])
    planner(opener)._ask("s", [], "t", SCHEMA)
    assert "chat_template_kwargs" not in sent[0]  # None: the server's default


def test_json_retry_asks_again_once():
    opener, sent = endpoint(['{"objects": []', '{"objects": [], "skill_calls": []}'])
    assert planner(opener)._ask("s", [], "t", SCHEMA)[0] is None and len(sent) == 1
    opener, sent = endpoint(['{"objects": []', '{"objects": [], "skill_calls": []}'])
    data, usage = planner(opener, json_retry=1)._ask("s", [], "t", SCHEMA)
    assert data is not None and usage["json_retry_ok"] and "IMPORTANT" in sent[1]["messages"][1]["content"][-1]["text"]


def test_schema_shaped_answer_is_unwrapped():
    nested = {"type": "object", "properties": {"objects": [1], "skill_calls": [2]}}
    assert unwrap_schema_shaped(nested, SCHEMA, {}) == {"objects": [1], "skill_calls": [2]}
    opener, _ = endpoint([json.dumps(nested)])
    assert planner(opener, schema_unwrap=True)._ask("s", [], "t", SCHEMA)[0] == {"objects": [1], "skill_calls": [2]}
    opener, _ = endpoint([json.dumps(nested)])
    assert planner(opener)._ask("s", [], "t", SCHEMA)[0] is None


PLAN = {"objects": [{"object_id": "o1", "point_px": [0.42, 0.61], "bbox_px": [0.4, 0.58, 0.45, 0.65]}],
        "skill_calls": [{"skill_name": "pick_place", "grasp_point_px": [0.43, 0.6]}]}


def test_a_reply_in_0_1_fractions_is_scaled_to_the_grid_when_configured():
    opener, _ = endpoint([json.dumps(PLAN)])
    data, usage = planner(opener, coord01_rescale=True)._ask("s", [], "t", SCHEMA)
    assert data["objects"][0]["point_px"] == [420.0, 610.0] and data["skill_calls"][0]["grasp_point_px"] == [430.0, 600.0]
    assert usage["coord01_rescaled"] == 1
    opener, _ = endpoint([json.dumps(PLAN)])
    data, usage = planner(opener)._ask("s", [], "t", SCHEMA)  # off: as answered
    assert data["objects"][0]["point_px"] == [0.42, 0.61] and "coord01_rescaled" not in usage
    grid = json.loads(json.dumps(PLAN))
    grid["objects"][0]["point_px"] = [420, 610]  # one coordinate above 1: the reply is on the grid already
    opener, _ = endpoint([json.dumps(grid)])
    data, usage = planner(opener, coord01_rescale=True)._ask("s", [], "t", SCHEMA)
    assert data["skill_calls"][0]["grasp_point_px"] == [0.43, 0.6] and "coord01_rescaled" not in usage
