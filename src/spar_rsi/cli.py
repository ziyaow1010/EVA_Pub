"""spar-rsi: rounds of self-improvement of the SPAR agent on the real cell.

  spar-rsi status   --exp configs/rsi/uf850_rsi.yaml
  spar-rsi run      --exp configs/rsi/uf850_rsi.yaml --round 0           # interactive; resumable
  spar-rsi evolve   --exp configs/rsi/uf850_rsi.yaml --round 0           # normally done by `run` at the end of a round
  spar-rsi state    --exp configs/rsi/uf850_rsi.yaml --arm lessons       # what an arm has learned so far
  spar-rsi report   --exp configs/rsi/uf850_rsi.yaml
  spar-rsi selftest --exp configs/rsi/uf850_rsi.yaml --out /tmp/rsi_selftest   # whole loop, no robot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _exp(a):
    from spar_rsi.experiment import Experiment
    exp = Experiment.from_yaml(a.exp)
    if getattr(a, "dry_run", False):  # plans only, nothing moves: kept apart from the real results
        exp.out_dir = str(Path(exp.out_dir) / "dry_run")
    return exp


def _arms(a):
    return a.arms.split(",") if getattr(a, "arms", None) else None


def _ask(q: str) -> bool:
    try:
        return input(f"  {q} [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def cmd_status(a):
    from spar_rsi.experiment import Paths, load_results, schedule
    exp = _exp(a)
    paths, res = Paths(exp), load_results(Paths(exp))
    print(f"{exp.name}: {len(exp.tasks)} tasks ({sum(t.split == 'evolve' for t in exp.tasks)} learned from), "
          f"{len(exp.arms)} arms, {exp.rounds} rounds, results in {paths.root}")
    for r in range(exp.rounds):
        n = len(schedule(exp, r))
        k = sum(1 for x in res if int(x["round"]) == r)
        states = [a.id for a in exp.arms if a.runs_in(r) and a.method != "none"
                  and (paths.state(a.id, r).exists() or r == 0)]
        print(f"  round {r}: {k}/{n} episodes labelled; state ready for: {', '.join(states) or '-'}")
    return 0


def cmd_run(a):
    from spar_rsi.cell import RealCell
    from spar_rsi.loop import ConsoleOperator, run_round
    exp = _exp(a)
    gate = "none" if a.yes else "step" if a.step else "first"
    run_round(exp, a.round, RealCell(dry_run=a.dry_run, gate=gate, ask=_ask), ConsoleOperator(), arms=_arms(a),
              evolve=not a.no_evolve)
    return 0


def cmd_evolve(a):
    from spar_rsi.evolve import evolve_arm
    from spar_rsi.experiment import Paths
    from spar_rsi.loop import round_complete, summary_of
    exp = _exp(a)
    paths = Paths(exp)
    for arm in _arms(a) or [x.id for x in exp.arms if x.method != "none"]:
        if not round_complete(exp, paths, arm, a.round) and not a.force:
            print(f"{arm}: round {a.round} is not complete (use --force to update from what there is)")
            continue
        print(f"{arm}: {summary_of(evolve_arm(exp, paths, arm, a.round, force=a.force))}")
    return 0


def cmd_state(a):
    from spar_rsi.experiment import Paths
    exp = _exp(a)
    paths = Paths(exp)
    r = a.round if a.round is not None else max([k for k in range(exp.rounds + 1) if paths.state(a.arm, k).exists()]
                                                 or [0])
    p = paths.state(a.arm, r)
    if not p.exists():
        print(f"{a.arm}: no state for round {r} yet (round 0 starts empty)")
        return 0
    st = json.loads(p.read_text())
    print(f"{a.arm} ({st['method']}), state used in round {r}:")
    for n in st["notes"]:
        print(f"  note {n['id']} [when: {n['when']}] (since round {n['born']}): {n['text']}")
    for e in st["entries"]:
        print(f"  entry {e['id']} (since round {e['born']}): {e['title']} | use when {e['use_when']}\n    "
              + e["body"].replace("\n", "\n    "))
    for m in st["memory"]:
        print(f"  remembered success (round {m['round']}): {m['instruction']}\n    " + m["plan"].replace("\n", "\n    "))
    return 0


def cmd_report(a):
    from spar_rsi.report import failures, markdown
    exp = _exp(a)
    text = markdown(exp) + "\n## Failures\n" + failures(exp)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    return 0


def cmd_selftest(a):
    """The whole loop without a robot: a fake cell where an episode succeeds when a note mentioning the task's first
    content word was put in front of the instruction, and the arms' configured reviewer model (or, with
    --fake-reviewer, a stand-in that writes such a note for every failure)."""
    from spar_rsi.cell import FakeCell
    from spar_rsi.loop import AutoOperator, run_round
    from spar_rsi.report import markdown
    from spar_rsi.state import content_words
    exp = _exp(a)
    exp.out_dir = a.out

    def judge(instruction, text):  # a learned hint helps; without one, every other task succeeds
        w, t = sorted(content_words(instruction))[0], text.lower()
        if f"note:{w}" in t or "what you planned then" in t or "grip deeper" in t:
            return True
        return sum(map(ord, instruction)) % 2 == 0

    def fake_review(system, images, text, schema):
        import re
        wrong = text.split("## What went wrong this round")[-1].split("## What worked this round")[0]
        fails = re.findall(r"task: '([^']+)'", wrong)
        key = "edits" if "edits" in schema["properties"] else "ops"
        if key == "edits":
            items = [{"op": "add", "when": sorted(content_words(t))[0], "text": f"note:{sorted(content_words(t))[0]}"}
                     for t in dict.fromkeys(fails)]
        else:
            items = [{"op": "add", "title": "a rule", "use_when": "always", "body": "- grip deeper"}]
        return {key: items}, {"agent_calls": 1}

    for r in range(exp.rounds):
        run_round(exp, r, FakeCell(judge), AutoOperator(), ask=fake_review if a.fake_reviewer else None)
    print(markdown(exp))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="spar-rsi", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--exp", required=True, help="experiment file (configs/rsi/...)")
        p.set_defaults(fn=fn)
        return p

    add("status", cmd_status, "what has been run and labelled")
    r = add("run", cmd_run, "run one round on the robot (interactive, resumable), then update every arm")
    r.add_argument("--round", type=int, required=True)
    r.add_argument("--arms", default=None, help="comma-separated arm ids (default: all)")
    r.add_argument("--dry-run", action="store_true", help="perceive and plan only, nothing moves (separate results)")
    r.add_argument("--step", action="store_true", help="confirm every arm move")
    r.add_argument("--yes", action="store_true", help="never ask before moving")
    r.add_argument("--no-evolve", action="store_true", help="do not update the arms at the end of the round")
    e = add("evolve", cmd_evolve, "update arms from a finished round")
    e.add_argument("--round", type=int, required=True)
    e.add_argument("--arms", default=None)
    e.add_argument("--force", action="store_true", help="redo the update / update from an incomplete round")
    s = add("state", cmd_state, "show what an arm has learned")
    s.add_argument("--arm", required=True)
    s.add_argument("--round", type=int, default=None)
    p = add("report", cmd_report, "tables per arm and round, and the failures")
    p.add_argument("--out", default=None)
    t = add("selftest", cmd_selftest, "the whole loop on a fake cell (no robot)")
    t.add_argument("--out", required=True)
    t.add_argument("--fake-reviewer", action="store_true", help="no model calls at all")
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
