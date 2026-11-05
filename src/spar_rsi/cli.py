"""spar-rsi: rounds of self-improvement of the SPAR agent on the real cell.

  spar-rsi status   --exp configs/rsi/uf850_rsi.yaml
  spar-rsi web      --exp configs/rsi/uf850_rsi.yaml                     # the same from a web page, with recording
  spar-rsi run      --exp configs/rsi/uf850_rsi.yaml --round 0           # in the terminal; resumable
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


def _no_record(exp, a):
    if getattr(a, "no_record", False):
        exp.record = {**exp.record, "enabled": False}
    return exp


_FAKE = {"checks": 0}


def fake_judge(system, images, text, schema):
    """A stand-in judge (no model): done for every other task, from the task's wording; a set-up that matches four
    times in five; a made-up failure description."""
    props = schema["properties"]
    if "matches" in props:
        _FAKE["checks"] += 1
        ok = _FAKE["checks"] % 5 != 4
        return {"matches": ok, "differences": "" if ok else "fake check: the bowl is about 3 cm further left than in "
                "the reference"}, {"agent_calls": 1}
    if "what_went_wrong" in props:
        return {"what_went_wrong": "fake description: the gripper closed next to the object and lifted nothing",
                "moment_s": 0.1}, {"agent_calls": 1}
    task = text.split("Task:")[-1].split("\n")[0].strip()
    done = sum(map(ord, task)) % 2 == 0
    return {"done": done, "confidence": "medium", "reason": f"fake judge: {'done' if done else 'not done'}",
            "scene_changed": ""}, {"agent_calls": 1}


def fake_review(system, images, text, schema):
    """A stand-in reviewer (no model): a note naming each failed task, or one general entry."""
    import re
    from spar_rsi.state import content_words
    wrong = text.split("## What went wrong this round")[-1].split("## What worked this round")[0]
    fails = re.findall(r"task: '([^']+)'", wrong)
    if "edits" in schema["properties"]:
        words = [sorted(content_words(t))[0] for t in dict.fromkeys(fails)]
        return {"edits": [{"op": "add", "when": w, "text": f"note:{w}"} for w in words]}, {"agent_calls": 1}
    entry = {"op": "add", "title": "a rule", "use_when": "always", "body": "- grip deeper"}
    return {"ops": [entry]}, {"agent_calls": 1}


def cmd_web(a):
    from spar_rsi.cell import FakeCell, RealCell
    from spar_rsi.web import serve
    exp = _no_record(_exp(a), a)
    if a.fake:  # no robot and no model: to try the page
        exp.out_dir = str(Path(exp.out_dir) / "fake")
        cell = FakeCell(lambda instruction, text: "note:" in text or sum(map(ord, instruction)) % 3 == 0, pace_s=6.0)
        serve(exp, cell, a.host, a.port, judge=fake_judge if exp.judge or a.fake else None, ask=fake_review)
        return 0
    gate = "none" if a.yes else "step" if a.step else "first"
    serve(exp, RealCell(dry_run=a.dry_run, gate=gate, ask=None), a.host, a.port)
    return 0


def cmd_run(a):
    from spar_rsi.cell import RealCell
    from spar_rsi.loop import ConsoleOperator, run_round
    exp = _no_record(_exp(a), a)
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
    r.add_argument("--no-record", action="store_true", help="no camera / arm recording")
    w = add("web", cmd_web, "run the rounds and look through the recordings from a web page")
    w.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to open it from another machine (a token is required)")
    w.add_argument("--port", type=int, default=8765)
    w.add_argument("--dry-run", action="store_true", help="perceive and plan only, nothing moves (separate results)")
    w.add_argument("--step", action="store_true", help="confirm every arm move on the page")
    w.add_argument("--yes", action="store_true", help="never ask before moving")
    w.add_argument("--no-record", action="store_true", help="no camera / arm recording")
    w.add_argument("--fake", action="store_true", help="no robot and no model: a stand-in cell and judge, to try "
                                                       "the page (results under <out_dir>/fake)")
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
