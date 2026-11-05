"""spar_rsi without a robot or a model: what reaches the planner, the update rules, the round loop, the report."""
import json

import pytest
import yaml

from spar_rsi.cell import FakeCell
from spar_rsi.evolve import evolve_arm
from spar_rsi.experiment import Experiment, Paths, append_result, load_results, schedule
from spar_rsi.inject import applied, is_planning_call, preamble, wrap_planner
from spar_rsi.loop import AutoOperator, ConsoleOperator, run_round
from spar_rsi.report import mcnemar_p, table
from spar_rsi.state import memory_for, notes_for, when_matches

CFG = "configs/experiments/uf850_pickplace_qwen35_9b.yaml"
OPEN_CFG = "configs/experiments/uf850_open_qwen35_9b.yaml"


@pytest.fixture(autouse=True)
def vlm_url(monkeypatch):
    monkeypatch.setenv("SPAR_VLM_URL", "http://127.0.0.1:1/v1")


def exp_file(tmp_path, arms, rounds=3, trials=1, label="human", **extra):
    d = {"name": "t", "out_dir": str(tmp_path / "out"), "rounds": rounds, "trials_per_task": trials, "label": label,
         **extra,
         "tasks": [{"id": "carrot", "instruction": "put the carrot in the blue bowl", "split": "evolve"},
                   {"id": "cube", "instruction": "put the green cube into the cup", "split": "evolve"},
                   {"id": "red", "instruction": "put the red cube into the cup", "split": "heldout"}],
         "arms": arms}
    p = tmp_path / "exp.yaml"
    p.write_text(yaml.safe_dump(d))
    return Experiment.from_yaml(p)


class Planner:
    def __init__(self):
        self.seen = []

    def _ask(self, system, images, text, schema):
        self.seen.append(text)
        return {}, {}


def test_notes_are_shown_by_their_when_words():
    assert when_matches("bowl, cup", "put the carrot in the blue bowl")
    assert when_matches("blue bowl", "put the carrot in the blue bowl")
    assert not when_matches("bow", "put the carrot in the blue bowl")  # whole words only
    assert when_matches("any", "anything")
    notes = [{"id": "n1", "when": "cube", "text": "a"}, {"id": "n2", "when": "bowl", "text": "b"}]
    assert [n["id"] for n in notes_for(notes, "put the red cube into the cup")] == ["n1"]


def test_only_planning_calls_get_the_preamble():
    p = wrap_planner(Planner(), "LESSONS")
    p._ask("s", [], "Instruction: x", {"properties": {"skill_calls": {}}})
    p._ask("s", [], "triage", {"properties": {"difficulty": {}}})
    p._ask("s", [], "step", {"properties": {"waypoints": {}}})
    assert p.seen == ["LESSONS\n\nInstruction: x", "triage", "LESSONS\n\nstep"]
    assert is_planning_call({"properties": {"waypoints": {}}}) and not is_planning_call(None)


def test_preamble_per_method():
    st = {"notes": [{"id": "n1", "when": "carrot", "text": "grip the carrot across"}],
          "entries": [{"id": "learned_1", "title": "T", "use_when": "always", "body": "- b"}],
          "memory": [{"instruction": "put the carrot in the blue bowl", "plan": "PLAN"}]}
    t, used = preamble(st, "lessons", "put the carrot in the bowl", False, 0.5)
    assert "grip the carrot across" in t and used["notes"] == ["n1"]
    t, used = preamble(st, "memory", "put the carrot in the blue bowl", False, 0.5)
    assert "PLAN" in t and used["memory"]
    t, used = preamble(st, "knowledge", "x", False, 0.5)
    assert "[T]" in t and used["entries"] == ["learned_1"]
    t, used = preamble(st, "knowledge", "x", True, 0.5)  # the open agent gets them through its library instead
    assert t == "" and used["entries"] == []
    t, _ = preamble(st, "none", "put the carrot in the bowl", False, 0.5)
    assert t == ""


def test_memory_prefers_the_same_instruction_then_overlap():
    mem = [{"instruction": "put the carrot in the blue bowl", "plan": "A"},
           {"instruction": "put the corn in the bowl", "plan": "B"}]
    assert memory_for(mem, "Put the carrot in the blue bowl", 0.5)["plan"] == "A"
    assert memory_for(mem, "put the corn in the red bowl", 0.5)["plan"] == "B"
    assert memory_for(mem, "open the drawer", 0.5) is None


def test_learned_entries_join_the_open_agents_library_for_the_run():
    import spar_real.open_real as open_real
    st = {"entries": [{"id": "learned_1", "title": "T", "use_when": "always", "body": "- b"}], "notes": [], "memory": []}
    with applied(st, "knowledge", "x", True):
        assert "learned_1" in open_real.real_library() and "release_height" in open_real.real_library()
    assert "learned_1" not in open_real.real_library()


def test_schedule_rotates_the_arm_that_goes_first(tmp_path):
    exp = exp_file(tmp_path, [{"id": a, "method": "none", "config": CFG} for a in ("a", "b", "c")], trials=2)
    s = schedule(exp, 0)
    assert len(s) == 3 * 2 * 3
    firsts = [s[i]["arm"] for i in range(0, len(s), 3)]
    assert set(firsts) == {"a", "b", "c"}
    assert s == schedule(exp, 0) and s != schedule(exp, 1)


def lessons_review(text_box):
    def ask(system, images, text, schema):
        text_box.append(text)
        return {"edits": [{"op": "add", "when": "carrot", "text": "note:carrot grip across"},
                          {"op": "add", "when": "cube", "text": "note:cube from above"}]}, {}
    return ask


def test_rounds_improve_with_notes_and_held_out_tasks_stay_out_of_the_review(tmp_path):
    exp = exp_file(tmp_path, [{"id": "fixed", "method": "none", "config": CFG},
                              {"id": "lessons", "method": "lessons", "config": CFG}])
    judge = lambda ins, text: "note:" in text
    seen = []
    for r in range(exp.rounds):
        run_round(exp, r, FakeCell(judge), AutoOperator(), ask=lessons_review(seen), out=lambda s: None)
    rows = {(x["arm"], x["round"]): x for x in table(exp)}
    assert rows[("fixed", 2)]["all"].startswith("0/3")
    assert rows[("lessons", 0)]["all"].startswith("0/3") and rows[("lessons", 1)]["all"].startswith("3/3")
    assert rows[("lessons", 1)]["vs_control"] == {"pairs": 3, "better": 3, "worse": 0, "p": 0.25}
    assert len(seen) == 2  # one review after round 0 and one after round 1; none after the last round
    assert "red cube" not in seen[0]  # the held-out task is never reviewed
    st = json.loads(Paths(exp).state("lessons", 1).read_text())
    assert [n["id"] for n in st["notes"]] == ["n1", "n2"] and all(n["born"] == 1 for n in st["notes"])
    res = load_results(Paths(exp))
    assert {tuple(x["notes_used"]) for x in res if x["arm"] == "lessons" and x["round"] == 1} == {("n1",), ("n2",)}


def test_a_note_that_does_worse_than_before_is_dropped(tmp_path):
    exp = exp_file(tmp_path, [{"id": "l", "method": "lessons", "config": CFG}], rounds=9)
    paths = Paths(exp)
    paths.state("l", 1).parent.mkdir(parents=True)
    # rounds 0..1: carrot succeeded without the note; rounds 2..7 with the note it always failed (6 uses)
    for r in range(8):
        append_result(paths, {"round": r, "arm": "l", "task": "carrot", "trial": 0, "split": "evolve",
                              "instruction": "put the carrot in the blue bowl", "success": r < 2,
                              "notes_used": ["n1"] if r >= 2 else [], "time_s": 1})
    paths.state("l", 7).write_text(json.dumps({"method": "lessons", "next_id": 2, "entries": [], "memory": [],
                                               "notes": [{"id": "n1", "when": "carrot", "text": "t", "born": 2}]}))
    log = evolve_arm(exp, paths, "l", 7, ask=lambda *a: ({"edits": []}, {}))
    assert log["dropped_by_rule"] == ["n1"] and log["stats"]["n1"]["shown"] == 6
    assert json.loads(paths.state("l", 8).read_text())["notes"] == []


def test_knowledge_entries_with_coordinates_or_task_wording_are_rejected(tmp_path):
    exp = exp_file(tmp_path, [{"id": "k", "method": "knowledge", "config": CFG}])
    paths = Paths(exp)
    for t in ("carrot", "cube"):
        append_result(paths, {"round": 0, "arm": "k", "task": t, "trial": 0, "split": "evolve", "instruction": t,
                              "success": False, "time_s": 1, "digest": "task: x"})
    ops = [{"op": "add", "title": "Round objects", "use_when": "a round object is picked", "body": "- grip deep"},
           {"op": "add", "title": "Where", "use_when": "always", "body": "- go to [0.42, 0.10, 0.05]"},
           {"op": "add", "title": "Carrot", "use_when": "always", "body": "- Put the carrot in the blue bowl first"}]
    log = evolve_arm(exp, paths, "k", 0, ask=lambda *a: ({"ops": ops}, {}))
    assert log["applied"] == [("add", "learned_1")]
    assert [r["why"] for r in log["rejected"]] == ["coordinates", "task wording"]


def test_a_failed_review_carries_the_state_over(tmp_path):
    exp = exp_file(tmp_path, [{"id": "l", "method": "lessons", "config": CFG}])
    paths = Paths(exp)
    append_result(paths, {"round": 0, "arm": "l", "task": "carrot", "trial": 0, "split": "evolve",
                          "instruction": "x", "success": False, "time_s": 1})
    log = evolve_arm(exp, paths, "l", 0, ask=lambda *a: (None, {"error": "request_failed"}))
    assert log["error"] == "request_failed" and json.loads(paths.state("l", 1).read_text())["notes"] == []


def test_a_void_episode_is_run_again_and_labelled_ones_are_not(tmp_path):
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG}], rounds=1)
    # episode 1 void; episode 2 done, no note; episode 3 not done, with a note; then episode 1 again: quit
    answers = iter(["", "x", "", "y", "", "", "n", "slipped", "q"])
    op = ConsoleOperator(input_fn=lambda q: next(answers), out=lambda s: None)
    run_round(exp, 0, FakeCell(lambda i, t: False), op, out=lambda s: None)
    res = load_results(Paths(exp))
    assert len(res) == 2 and {x["label_note"] for x in res} == {"", "slipped"}
    assert {x["success"] for x in res} == {True, False}  # the person's verdict, not the agent's claim
    calls = []
    for _ in range(2):  # the void one runs again, once
        run_round(exp, 0, FakeCell(lambda i, t: calls.append(i)), AutoOperator(), out=lambda s: None)
    assert len(calls) == 1 and len(load_results(Paths(exp))) == 3
    # a void given in the same pass is run again before the round ends
    (tmp_path / "b").mkdir()
    exp2 = exp_file(tmp_path / "b", [{"id": "f", "method": "none", "config": CFG}], rounds=1)
    answers = iter(["", "x", "", "y", "", "", "n", "", "", "y", ""])
    run_round(exp2, 0, FakeCell(lambda i, t: False), ConsoleOperator(input_fn=lambda q: next(answers),
                                                                    out=lambda s: None), out=lambda s: None)
    assert len(load_results(Paths(exp2))) == 3


def test_open_agent_config_is_accepted(tmp_path):
    exp = exp_file(tmp_path, [{"id": "o", "method": "knowledge", "config": OPEN_CFG}], rounds=1)
    run_round(exp, 0, FakeCell(lambda i, t: True), AutoOperator(), out=lambda s: None)
    assert len(load_results(Paths(exp))) == 3


def test_mcnemar():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(3, 0) == 0.25
    assert abs(mcnemar_p(10, 2) - 0.0386) < 1e-3


def test_an_arm_can_learn_from_the_agents_own_claim(tmp_path):
    exp = exp_file(tmp_path, [{"id": "s", "method": "lessons", "config": CFG, "label": "self"}])
    paths = Paths(exp)
    append_result(paths, {"round": 0, "arm": "s", "task": "carrot", "trial": 0, "split": "evolve", "instruction": "x",
                          "success": False, "claimed_success": True, "time_s": 1, "digest": "task: 'x'"})
    seen = []
    evolve_arm(exp, paths, "s", 0, ask=lambda sy, im, text, sc: seen.append(text) or ({"edits": []}, {}))
    assert "## What worked this round\n[1]" in seen[0]  # the claim counts as a success for this arm


def test_failure_images_come_from_the_episode_directory(tmp_path):
    import numpy as np
    from spar_rsi.evolve import failure_images
    d = tmp_path / "ep"
    d.mkdir()
    np.savez(d / "obs_round1_side_7.npz", rgb=np.zeros((720, 1280, 3), np.uint8))
    imgs = failure_images([{"episode_json": str(d / "episode.json")}, {"episode_json": None}], 4)
    assert len(imgs) == 1 and isinstance(imgs[0], str)


def test_pooled_comparison(tmp_path):
    from spar_rsi.report import pooled
    exp = exp_file(tmp_path, [{"id": "f", "method": "none", "config": CFG},
                              {"id": "l", "method": "lessons", "config": CFG}])
    for r in range(3):
        run_round(exp, r, FakeCell(lambda i, t: "note:" in t), AutoOperator(), ask=lessons_review([]),
                  out=lambda s: None)
    ev = next(x for x in pooled(exp) if x["split"] == "evolve")
    assert ev["pairs"] == 4 and ev["better"] == 4 and ev["p"] == 0.125
