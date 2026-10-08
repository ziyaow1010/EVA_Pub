"""Evaluation driver and report: pure logic, no simulator and no model calls."""
import json
import time

from spar_bench.eval_analysis import eval_report
from spar_bench.evaluate import (EXIT_WAIT, STANDARD_BUDGET, episode_plan, infra_error, parse_ids, remaining,
                                 session_wait_epoch)


def test_parse_ids_and_plan_order():
    assert parse_ids("0-2,7") == [0, 1, 2, 7]
    plan = episode_plan(["libero_goal", "libero_10"], [0, 1], [10, 11])
    assert len(plan) == 8
    assert [e["init_state"] for e in plan] == [10] * 4 + [11] * 4  # initial-state-major: a partial run stays balanced
    assert plan[0] == {"suite": "libero_goal", "task_id": 0, "init_state": 10, "seed": 10}
    assert STANDARD_BUDGET["libero_10"] == 520 and EXIT_WAIT == 75


def test_session_limit_message_gives_a_future_reset():
    now = time.time()
    t = session_wait_epoch("no structured output: You've hit your session limit · resets 10:40pm (America/New_York)", now)
    assert t is not None and now < t <= now + 86400 + 60
    assert session_wait_epoch("timeout", now) is None


def test_infrastructure_failures_are_found_and_redone(tmp_path):
    bad = {"failure_category": "infrastructure_failure", "usage": {"calls": [{"error": "session limit"}]}}
    assert infra_error(bad) == "session limit" and infra_error({"failure_category": None}) is None
    plan = episode_plan(["libero_goal"], [0, 1], [10])
    d0 = tmp_path / "libero_goal" / "libero_goal_t00_i010_s10"
    d0.mkdir(parents=True)
    (d0 / "episode.json").write_text(json.dumps({"failure_category": None, "success": True}))
    d1 = tmp_path / "libero_goal" / "libero_goal_t01_i010_s10"
    d1.mkdir(parents=True)
    (d1 / "episode.json").write_text(json.dumps(bad))
    assert remaining(plan, tmp_path) == [plan[1]]  # the finished one is skipped, the failed one is redone


def _row(suite, task, init, success, final, claimed, calls=4, diff="hard", know=("hand_clearance",)):
    return {"episode_id": f"{suite}_t{task:02d}_i{init:03d}_s{init}", "task_id": f"{suite}:{task}", "task_name": f"task {task}",
            "init_state_id": init, "instruction": "do it", "success": success, "failure_category": None if success else "x",
            "claimed_success": claimed, "usage": {"agent_calls": calls, "latency_s": 50.0, "cost_usd": 0.5},
            "timing_s": {"episode_total": 200.0}, "sim_steps": 150, "step_budget": 300, "n_attempts": 2,
            "triage": {"difficulty": diff}, "knowledge": list(know),
            "evaluation": {"suite": suite, "task_id": str(task), "success_final_state": final, "first_success_step": 100 if success else None},
            "rounds": [{"round": 0, "step": {"assessment": "a"}, "execution": [{"name": "w", "skipped": "aborted: x"}]}]}


def test_report_covers_both_readings_and_failures(tmp_path):
    runs = tmp_path / "runs"
    rows = [_row("libero_goal", 0, 10, True, True, True), _row("libero_goal", 1, 10, True, False, True),
            _row("libero_goal", 2, 10, False, False, True), _row("libero_10", 0, 10, False, False, False)]
    for r in rows:
        d = runs / r["evaluation"]["suite"] / r["episode_id"]
        d.mkdir(parents=True)
        (d / "episode.json").write_text(json.dumps(r))
    (runs / "_infra" / "old").mkdir(parents=True)
    (runs / "_infra" / "old" / "episode.json").write_text(json.dumps(_row("libero_goal", 9, 10, True, True, True)))
    S = eval_report(str(runs), str(tmp_path / "rep"))
    assert S["n_episodes"] == 4 and S["suites"]["libero_goal"]["success"] == 2
    assert S["suites"]["libero_goal"]["final_state_success"] == 1  # one task was reached and then undone
    text = (tmp_path / "rep" / "report.md").read_text()
    assert "false positive" in text and "libero_goal_t01_i010_s10" in text  # the disturbed episode is named
    assert "aborted" in (tmp_path / "rep" / "failures.md").read_text()
    assert (tmp_path / "rep" / "episodes.csv").exists()


def test_libero_pro_suites_use_the_budget_of_the_suite_they_perturb():
    from spar_bench.evaluate import config_for_suite
    cfg = config_for_suite("configs/experiments/libero_open_claude_code.yaml", "libero_goal_swap")
    lib = cfg.benchmark["libero"]
    assert lib["max_steps"] == 300 and lib["bddl_dir"].endswith("bddl_files/libero_goal_swap")
    assert lib["init_dir"].endswith("init_files/libero_goal_swap") and lib["variant"] == "libero_pro"
    assert "bddl_dir" not in config_for_suite("configs/experiments/libero_open_claude_code.yaml", "libero_goal").benchmark["libero"]


def test_plan_with_a_subset_per_suite_and_stable_shards(tmp_path):
    plan = episode_plan(["a", "b"], {"a": [3, 7], "b": [1]}, [0])
    assert [(e["suite"], e["task_id"]) for e in plan] == [("a", 3), ("a", 7), ("b", 1)]
    # a shard is every k-th PLANNED episode: finishing one does not move the others between shards
    shard1 = [e for n, e in enumerate(plan) if n % 2 == 1]
    d = tmp_path / "a" / "a_t03_i000_s0"
    d.mkdir(parents=True)
    (d / "episode.json").write_text(json.dumps({"success": True}))
    assert remaining(shard1, tmp_path) == shard1


def test_weekly_limit_reset_is_parsed():
    from spar_bench.evaluate import session_wait_epoch
    t = session_wait_epoch("You've hit your weekly limit · resets Oct 13, 1pm (America/New_York)", now=0)
    assert t is not None and t > 0
    assert session_wait_epoch("You've hit your session limit · resets 3:10am (America/New_York)") is not None
