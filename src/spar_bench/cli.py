"""`spar` command line.

    spar run    --config configs/experiments/libero_object_claude_code.yaml --task-id 0 --init-state 0
    spar suite  --manifest benchmarks/splits/dev_claude_code_full.json --out outputs/runs/dev
    spar report --runs outputs/runs/dev --output outputs/report
    spar eval   --out outputs/runs/eval_v1 --suites libero_10,libero_goal --init-states 10-14
    spar eval-report --runs outputs/runs/eval_v1 --output outputs/report/eval_v1
    spar check-config --config configs/experiments/libero_object_claude_code.yaml
    spar skills
"""
from __future__ import annotations

import argparse
import json
import logging
import sys


def _cmd_run(a):
    from spar import SparConfig
    from spar_bench.runner import run_episode
    cfg = SparConfig.from_yaml(a.config)
    rec = run_episode(cfg, a.task_id, a.init_state, a.seed if a.seed is not None else a.init_state, a.out)
    print(f"{rec['episode_id']}: success={rec['success']} failure={rec['failure_category']} "
          f"attempts={rec.get('n_attempts')} agent_calls={rec['usage'].get('agent_calls')} "
          f"sim_time={rec['sim_time_s']:.1f}s wall={rec['timing_s']['episode_total']:.1f}s")
    return 0 if rec["success"] else 1


def _cmd_suite(a):
    from spar_bench.suite import run_suite
    tasks = [int(x) for x in a.task_ids.split(",")] if a.task_ids else None
    r = run_suite(a.manifest, a.out, config=a.config, limit=a.limit, resume=not a.no_resume, task_ids=tasks)
    return 0 if r["completed"] == r["episodes"] else 1


def _cmd_eval(a):
    from spar_bench.evaluate import parse_ids, run_eval
    i, _, k = a.shard.partition("/")
    episodes = None
    if a.episodes:  # an explicit list of episodes, e.g. the failures of an earlier run
        import json
        from spar.config import resolve_path
        episodes = [{"suite": s, "task_id": int(t), "init_state": int(i), "seed": int(i)}
                    for s, t, i in json.loads(resolve_path(a.episodes).read_text())["episodes"]]
    if a.tasks.endswith(".json"):
        import json
        from spar.config import resolve_path
        tasks = json.loads(resolve_path(a.tasks).read_text())["tasks"]
    else:
        tasks = None if a.tasks == "all" else parse_ids(a.tasks)
    return run_eval(a.config, a.suites.split(","), tasks, parse_ids(a.init_states), a.out,
                    shard=(int(i), int(k or 1)), status_only=a.status, episodes=episodes)


def _cmd_eval_report(a):
    from spar_bench.eval_analysis import eval_report
    eval_report(a.runs, a.output)
    return 0


def _cmd_report(a):
    from spar_bench.analysis import report
    report(a.runs, a.output)
    return 0


def _cmd_check_config(a):
    from spar import SparConfig
    cfg = SparConfig.from_yaml(a.config)
    print(json.dumps({"ok": True, "hash": cfg.hash(), "resolved": cfg.as_dict()}, indent=2))
    return 0


def _cmd_skills(a):
    from spar.skills import SKILL_REGISTRY
    for name, s in sorted(SKILL_REGISTRY.items()):
        print(json.dumps(s.contract()))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="spar", description="SPAR: Sparse Planning for Agentic Robotics")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one LIBERO episode")
    r.add_argument("--config", required=True)
    r.add_argument("--task-id", type=int, default=0)
    r.add_argument("--init-state", type=int, default=0)
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--out", default="outputs/runs/single")
    r.set_defaults(fn=_cmd_run)
    s = sub.add_parser("suite", help="run a manifest of episodes (resumes by default)")
    s.add_argument("--manifest", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--config", default=None, help="override the manifest's config")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--no-resume", action="store_true")
    s.add_argument("--task-ids", default=None, help="comma-separated task ids (split a manifest across jobs)")
    s.set_defaults(fn=_cmd_suite)
    v = sub.add_parser("eval", help="multi-suite evaluation: suites x tasks x initial states, resumable, quota-aware")
    v.add_argument("--config", default="configs/experiments/libero_open_claude_code.yaml")
    v.add_argument("--suites", default="libero_spatial,libero_object,libero_goal,libero_10")
    v.add_argument("--tasks", default="0-9", help="task ids, 'all' for every task of each suite, or a subset file "
                   "(.json with {\"tasks\": {suite: [ids]}})")
    v.add_argument("--init-states", default="10-14")
    v.add_argument("--out", required=True)
    v.add_argument("--shard", default="0/1", help="i/k: run every k-th planned episode, starting at i (skipping finished ones)")
    v.add_argument("--episodes", default=None, help="a .json with {\"episodes\": [[suite, task, init], ...]} "
                   "instead of suites x tasks x initial states")
    v.add_argument("--status", action="store_true", help="print the number of remaining episodes and exit")
    v.set_defaults(fn=_cmd_eval)
    ve = sub.add_parser("eval-report", help="full analysis of a `spar eval` output directory")
    ve.add_argument("--runs", required=True)
    ve.add_argument("--output", required=True)
    ve.set_defaults(fn=_cmd_eval_report)
    p = sub.add_parser("report", help="aggregate episode.json files")
    p.add_argument("--runs", required=True)
    p.add_argument("--output", required=True)
    p.set_defaults(fn=_cmd_report)
    c = sub.add_parser("check-config", help="validate an experiment config and print its resolved values")
    c.add_argument("--config", required=True)
    c.set_defaults(fn=_cmd_check_config)
    k = sub.add_parser("skills", help="list registered skills and their contracts")
    k.set_defaults(fn=_cmd_skills)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
