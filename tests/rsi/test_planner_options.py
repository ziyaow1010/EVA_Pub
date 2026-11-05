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
