"""Arms of several models in one experiment: the 9B, Claude Opus through the Claude Code CLI, and a fixed baseline
model that runs in some rounds only."""
import json
from pathlib import Path
import subprocess

import pytest

from spar_rsi.cell import FakeCell, arm_config
from spar_rsi.evolve import reviewer_ask
from spar_rsi.experiment import Experiment, Paths, load_results, schedule
from spar_rsi.inject import applied
from spar_rsi.loop import AutoOperator, run_round
from spar_rsi.report import head_to_head, markdown, table

from test_rsi import CFG, exp_file, lessons_review

OPUS = "configs/experiments/uf850_claude_code.yaml"
CAPTAIN = "configs/experiments/uf850_pickplace_captain4b.yaml"


@pytest.fixture(autouse=True)
def urls(monkeypatch):
    monkeypatch.setenv("SPAR_VLM_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("CAPTAIN_URL", "http://127.0.0.1:2/v1")


def two_models(tmp_path, rounds=3):
    return exp_file(tmp_path, [
        {"id": "9b_fixed", "method": "none", "config": CFG},
        {"id": "9b_lessons", "method": "lessons", "config": CFG},
        {"id": "opus_fixed", "method": "none", "config": OPUS, "planner": {"cli_path": "claude"}},
        {"id": "opus_lessons", "method": "lessons", "config": OPUS, "planner": {"cli_path": "claude"},
         "reviewer": {"effort": "high", "timeout_s": 900}},
        {"id": "captain", "method": "none", "config": CAPTAIN, "rounds": [0, rounds - 1]}], rounds=rounds)


def test_each_arm_is_compared_with_the_fixed_arm_of_the_same_model(tmp_path):
    exp = two_models(tmp_path)
    assert {a.id: exp.control_of(a.id) for a in exp.arms} == {
        "9b_fixed": None, "9b_lessons": "9b_fixed", "opus_fixed": None, "opus_lessons": "opus_fixed", "captain": None}


def test_the_example_experiment_is_valid():
    exp = Experiment.from_yaml("configs/rsi/uf850_rsi.yaml")
    assert exp.control_of("opus_knowledge") == "opus_fixed" and exp.control_of("9b_knowledge") == "9b_fixed"
    assert [a.id for a in exp.arms if a.runs_in(1)] == ["9b_fixed", "9b_lessons", "9b_knowledge", "opus_fixed",
                                                         "opus_lessons", "opus_knowledge"]
    kinds = {a.id: arm_config(a).agent.planner for a in exp.arms}
    assert kinds["opus_lessons"].kind == "claude_code" and kinds["opus_lessons"].cli_path == "claude"
    assert kinds["captain"].model == "captain-4b" and kinds["captain"].coord01_rescale


def test_a_fixed_baseline_runs_only_in_its_rounds(tmp_path):
    exp = two_models(tmp_path)
    assert "captain" not in {s["arm"] for s in schedule(exp, 1)} and "captain" in {s["arm"] for s in schedule(exp, 2)}
    for r in range(exp.rounds):
        run_round(exp, r, FakeCell(lambda i, t: "note:" in t), AutoOperator(), ask=lessons_review([]),
                  out=lambda s: None)
    res = load_results(Paths(exp))
    assert sorted({x["round"] for x in res if x["arm"] == "captain"}) == [0, 2]
    assert not Paths(exp).state("captain", 1).exists() and not Paths(exp).state("9b_fixed", 1).exists()
    rows = {(x["arm"], x["round"]): x for x in table(exp)}
    # against opus_fixed; the held-out "red cube" task is shown the "cube" note too
    assert rows[("opus_lessons", 2)]["vs_control"] == {"pairs": 3, "better": 3, "worse": 0, "p": 0.25}
    hh = {(x["arm"], x["other"]): x for x in head_to_head(exp)}
    assert hh[("9b_lessons", "captain")]["round"] == 2 and hh[("9b_lessons", "captain")]["pairs"] == 3
    assert "against every other arm" in markdown(exp)


def test_the_arm_review_settings_go_over_the_experiments(tmp_path, monkeypatch):
    import spar_real.runner as runner
    seen = {}

    class P:
        def __init__(self, pc):
            seen[pc.kind] = pc

        def _ask(self, *a):
            return {}, {}
    monkeypatch.setattr(runner, "real_planner", lambda pc, fast=True: P(pc))
    exp = two_models(tmp_path)
    exp.reviewer = {"thinking": True, "max_tokens": 12000}
    reviewer_ask(exp, exp.arm("9b_lessons"))
    reviewer_ask(exp, exp.arm("opus_lessons"))
    assert seen["openai_compat"].thinking is True and seen["openai_compat"].max_tokens == 12000
    assert seen["claude_code"].effort == "high" and seen["claude_code"].timeout_s == 900
    assert seen["claude_code"].cli_path == "claude"


def test_opus_gets_the_lessons_in_front_of_the_instruction(tmp_path, monkeypatch):
    import spar_real.planner as fast
    import spar_real.runner as runner
    from spar.planning.vlm import PLAN_SCHEMA
    sent = {}

    def run(cmd, input=None, **kw):
        sent["cmd"], sent["input"] = cmd, input
        out = json.dumps({"type": "result", "structured_output": {"objects": [], "skill_calls": []}, "usage": {}})
        return subprocess.CompletedProcess(cmd, 0, stdout=out + "\n", stderr="")
    monkeypatch.setattr(fast.subprocess, "run", run)
    exp = two_models(tmp_path)
    cfg = arm_config(exp.arm("opus_lessons"))
    cfg.agent.planner.local_work_dir = str(tmp_path / "io")
    st = {"method": "lessons", "notes": [{"id": "n1", "when": "carrot", "text": "grip the carrot across its middle",
                                          "born": 1}], "entries": [], "memory": []}
    with applied(st, "lessons", "put the carrot in the blue bowl", False) as used:
        planner = runner.real_planner(cfg.agent.planner, True)
        data, usage = planner._ask("system", [], "Instruction: put the carrot in the blue bowl", PLAN_SCHEMA)
    assert type(planner).__name__ == "FastClaudeCodePlanner" and used["notes"] == ["n1"]
    text = json.loads(sent["input"])["message"]["content"][-1]["text"]
    assert text.startswith("Lessons from your earlier attempts") and "grip the carrot across" in text
    assert sent["cmd"][0] == "claude" and "--effort" in sent["cmd"] and data == {"objects": [], "skill_calls": []}


def test_an_episode_that_stops_with_an_error_is_still_labelled(tmp_path):
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG}], rounds=1)

    class Broken:
        def run(self, *a, **kw):
            raise KeyError("point_px")
    out = []
    run_round(exp, 0, Broken(), AutoOperator(), out=out.append)
    res = load_results(Paths(exp))
    assert len(res) == 3 and all(x["failure_category"] == "agent_error" and not x["success"] for x in res)
    assert "KeyError" in res[0]["digest"] and any("stopped with an error" in s for s in out)


def test_the_9b_test_on_the_cell_is_one_round_of_every_task(tmp_path):
    import yaml
    from spar_rsi.cli import fake_judge
    d = yaml.safe_load(open("configs/rsi/uf850_9b_eval.yaml"))
    d["out_dir"] = str(tmp_path / "out")
    (tmp_path / "eval.yaml").write_text(yaml.safe_dump(d))
    exp = Experiment.from_yaml(tmp_path / "eval.yaml")
    plan = schedule(exp, 0)
    assert len(plan) == 16 and {s["arm"] for s in plan} == {"9b"} and exp.control_of("9b") is None
    assert arm_config(exp.arm("9b")).agent.planner.model == "Qwen3.5-9B"
    run_round(exp, 0, FakeCell(lambda i, t: True), AutoOperator(human=False), judge=fake_judge, out=lambda s: None)
    res = load_results(Paths(exp))
    assert len(res) == 16 and all(x["judge_success"] is not None for x in res)
    md = markdown(exp)
    assert "9b" in md and f"{sum(x['success'] for x in res)}/16" in md.replace(" ", "")


def test_the_4b_config_is_the_9b_config_with_the_smaller_model():
    from spar import SparConfig
    c9 = SparConfig.from_yaml("configs/experiments/uf850_pickplace_qwen35_9b.yaml")
    c4 = SparConfig.from_yaml("configs/experiments/uf850_pickplace_qwen35_4b.yaml")
    assert (c9.agent.planner.model, c4.agent.planner.model) == ("Qwen3.5-9B", "Qwen3.5-4B")
    c4.agent.planner.model = c9.agent.planner.model
    assert c4.agent.planner == c9.agent.planner and c4.perception == c9.perception
    assert c4.method_id != c9.method_id


def test_the_4b_arms_of_the_rsi_experiment_work_when_switched_on(tmp_path, monkeypatch):
    import re
    import yaml
    monkeypatch.setenv("QWEN4B_URL", "http://127.0.0.1:3/v1")
    text = Path("configs/rsi/uf850_rsi.yaml").read_text()
    on = re.sub(r"^  # (- \{id: 4b_\w+.*\n)  #(    planner.*\n)", r"  \1  \2", text, flags=re.M)
    d = yaml.safe_load(on)
    d["out_dir"] = str(tmp_path / "out")
    (tmp_path / "rsi.yaml").write_text(yaml.safe_dump(d))
    exp = Experiment.from_yaml(tmp_path / "rsi.yaml")
    assert exp.control_of("4b_lessons") == "4b_fixed" and exp.control_of("4b_knowledge") == "4b_fixed"
    pc = arm_config(exp.arm("4b_lessons")).agent.planner
    assert pc.model == "Qwen3.5-4B" and pc.base_url == "${QWEN4B_URL}"
    assert {a.id for a in exp.arms if a.runs_in(1)} >= {"9b_fixed", "4b_fixed", "4b_lessons", "4b_knowledge"}


def test_the_review_may_take_as_long_as_a_slow_local_server_needs():
    from spar_rsi.evolve import reviewer_ask
    exp = Experiment.from_yaml("configs/rsi/uf850_rsi.yaml")
    assert reviewer_ask(exp, exp.arm("9b_lessons")).__self__.timeout_s == 1800
    assert reviewer_ask(exp, exp.arm("9b_lessons")).__self__.thinking is True
