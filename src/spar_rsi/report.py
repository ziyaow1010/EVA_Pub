"""Per arm and round: success on the tasks learned from and on the held-out tasks, time per episode, size of the state,
and paired comparisons (same task and trial) against the arm's round 0 and against its control arm (the same agent and
model without updates) in the same round; then the updated rounds together against the control, and every pair of arms
in the last round both ran (e.g. an arm after its updates against a fixed baseline model)."""
from __future__ import annotations

import json
from math import comb
from typing import Any, Dict, List, Optional, Tuple

from spar_rsi.experiment import Experiment, Paths, load_results


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs (b: only the first succeeded, c: only the second)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def _paired(a: List[Dict], b: List[Dict]) -> Tuple[int, int, int]:
    """(pairs, a only, b only) over episodes with the same task and trial."""
    ia = {(x["task"], int(x["trial"])): bool(x["success"]) for x in a}
    ib = {(x["task"], int(x["trial"])): bool(x["success"]) for x in b}
    common = set(ia) & set(ib)
    return len(common), sum(ia[k] and not ib[k] for k in common), sum(ib[k] and not ia[k] for k in common)


def _time(x: Dict) -> float:
    """Seconds of the episode; up to the moment the person marked as the end (t_end), when they did."""
    return float(x["t_end"]) if x.get("t_end") is not None else float(x["time_s"])


def _frac(xs: List[Dict]) -> str:
    k = sum(bool(x["success"]) for x in xs)
    return f"{k}/{len(xs)} ({100 * k / len(xs):.0f}%)" if xs else "-"


def table(exp: Experiment) -> List[Dict[str, Any]]:
    paths = Paths(exp)
    res = load_results(paths)
    rows = []
    for arm in exp.arms:
        control = exp.control_of(arm.id)
        for r in range(exp.rounds):
            xs = [x for x in res if x["arm"] == arm.id and int(x["round"]) == r]
            if not xs:
                continue
            row: Dict[str, Any] = {"arm": arm.id, "method": arm.method, "round": r, "n": len(xs),
                                   "learned_from": _frac([x for x in xs if x["split"] == "evolve"]),
                                   "held_out": _frac([x for x in xs if x["split"] == "heldout"]),
                                   "all": _frac(xs),
                                   "time_s": round(sum(_time(x) for x in xs) / len(xs), 1),
                                   "judge_only": sum(1 for x in xs if x.get("human_success") is None
                                                     and x.get("judge_success") is not None)}
            st = paths.state(arm.id, r)
            if st.exists():
                s = json.loads(st.read_text())
                row["state"] = {"notes": len(s["notes"]), "entries": len(s["entries"]), "memory": len(s["memory"])}
            for name, other in (("vs_round0", [x for x in res if x["arm"] == arm.id and int(x["round"]) == 0]),
                                ("vs_control", [x for x in res if x["arm"] == control and int(x["round"]) == r])):
                if (name == "vs_round0" and r == 0) or (name == "vs_control" and control is None) or not other:
                    continue
                n, b, c = _paired(xs, other)
                if n:  # small rounds: round 0 may have had other tasks
                    row[name] = {"pairs": n, "better": b, "worse": c, "p": round(mcnemar_p(b, c), 3)}
            rows.append(row)
    return rows


def pooled(exp: Experiment, first: int = 1) -> List[Dict[str, Any]]:
    """Each arm against the control arm over rounds >= first together, paired by round, task and trial: one round
    of a handful of tasks cannot show a difference; the updated rounds together can."""
    res = load_results(Paths(exp))
    out = []
    for arm in exp.arms:
        control = exp.control_of(arm.id)
        if control is None:
            continue
        for split in ("evolve", "heldout"):
            pick = lambda a: {(int(x["round"]), x["task"], int(x["trial"])): bool(x["success"]) for x in res
                              if x["arm"] == a and int(x["round"]) >= first and x["split"] == split}
            ia, ic = pick(arm.id), pick(control)
            common = sorted(set(ia) & set(ic))
            if not common:
                continue
            b = sum(ia[k] and not ic[k] for k in common)
            c = sum(ic[k] and not ia[k] for k in common)
            out.append({"arm": arm.id, "control": control, "split": split, "pairs": len(common),
                        "arm_success": sum(ia[k] for k in common), "control_success": sum(ic[k] for k in common),
                        "better": b, "worse": c, "p": round(mcnemar_p(b, c), 3)})
    return out


def head_to_head(exp: Experiment) -> List[Dict[str, Any]]:
    """Every arm that updates itself against every other arm, in the last round both ran, all tasks, paired by task
    and trial: e.g. the 9B after its updates against a fixed baseline model that runs only in some rounds."""
    res = load_results(Paths(exp))
    by = lambda a, r: {(x["task"], int(x["trial"])): bool(x["success"]) for x in res
                       if x["arm"] == a and int(x["round"]) == r}
    rounds = lambda a: {int(x["round"]) for x in res if x["arm"] == a}
    out = []
    for arm in exp.arms:
        if arm.method == "none":
            continue
        for other in exp.arms:
            both = rounds(arm.id) & rounds(other.id)
            if other.id == arm.id or not both:
                continue
            r = max(both)
            ia, io = by(arm.id, r), by(other.id, r)
            common = sorted(set(ia) & set(io))
            b = sum(ia[k] and not io[k] for k in common)
            c = sum(io[k] and not ia[k] for k in common)
            out.append({"arm": arm.id, "other": other.id, "round": r, "pairs": len(common),
                        "arm_success": sum(ia[k] for k in common), "other_success": sum(io[k] for k in common),
                        "better": b, "worse": c, "p": round(mcnemar_p(b, c), 3)})
    return out


def curve(exp: Experiment, window: int = 3) -> Dict[str, List[Dict[str, Any]]]:
    """Per arm and round: success on the tasks learned from in that round, and over the last `window` rounds (a round
    of a few tasks is noisy; the window shows the trend)."""
    res = [x for x in load_results(Paths(exp)) if x["split"] == "evolve"]
    out: Dict[str, List[Dict[str, Any]]] = {}
    for arm in exp.arms:
        pts = []
        for r in range(exp.rounds):
            now = [bool(x["success"]) for x in res if x["arm"] == arm.id and int(x["round"]) == r]
            if not now:
                continue
            win = [bool(x["success"]) for x in res if x["arm"] == arm.id and r - window < int(x["round"]) <= r]
            pts.append({"round": r, "k": sum(now), "n": len(now), "wk": sum(win), "wn": len(win)})
        if pts:
            out[arm.id] = pts
    return out


def judge_agreement(exp: Experiment) -> Dict[str, Any]:
    """The judge's verdicts against the person's, on the episodes that have both."""
    both = [x for x in load_results(Paths(exp)) if x.get("judge_success") is not None
            and x.get("human_success") is not None]
    fp = sum(1 for x in both if x["judge_success"] and not x["human_success"])
    fn = sum(1 for x in both if not x["judge_success"] and x["human_success"])
    return {"n": len(both), "agree": len(both) - fp - fn, "judge_done_person_not": fp, "judge_not_person_done": fn}


def markdown(exp: Experiment) -> str:
    rows = table(exp)
    head = ("| arm | method | round | tasks learned from | held-out tasks | all | s / episode | state | "
            "vs round 0 (+/-, p) | vs control (+/-, p) | judge only |\n|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [f"# {exp.name}", "", f"verdicts the updates learn from: {exp.label}; trials per task per round: "
             f"{exp.trials_per_task}. Success is the person's verdict where given, else the judge's (\"judge only\" "
             "counts those); seconds run to the end the person marked, where marked.", "", head]
    for x in rows:
        st = x.get("state") or {}
        st_s = " ".join(f"{k} {v}" for k, v in st.items() if v) or "-"
        cmp = lambda d: f"+{d['better']}/-{d['worse']}, p={d['p']}" if d else "-"
        lines.append(f"| {x['arm']} | {x['method']} | {x['round']} | {x['learned_from']} | {x['held_out']} | {x['all']}"
                     f" | {x['time_s']} | {st_s} | {cmp(x.get('vs_round0'))} | {cmp(x.get('vs_control'))} | "
                     f"{x['judge_only']} |")
    lines += by_task(exp)
    pl = pooled(exp)
    if pl:
        lines += ["", "## Updated rounds (1 and later) together, against the control arm, paired", "",
                  "| arm | control | tasks | pairs | arm succeeded | control succeeded | +/- | p |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {x['arm']} | {x['control']} | {'learned from' if x['split'] == 'evolve' else 'held out'} | "
                  f"{x['pairs']} | {x['arm_success']} | {x['control_success']} | +{x['better']}/-{x['worse']} | "
                  f"{x['p']} |" for x in pl]
    cv = curve(exp) if exp.rounds > 1 else None
    if cv:
        arms = list(cv)
        rounds = sorted({p["round"] for pts in cv.values() for p in pts})
        lines += ["", "## Learning curve: tasks learned from, the last 3 rounds together (that round alone)", "",
                  "| round | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
        for r in rounds:
            cells = []
            for a in arms:
                p = next((p for p in cv[a] if p["round"] == r), None)
                cells.append(f"{100 * p['wk'] / p['wn']:.0f}% of {p['wn']} ({p['k']}/{p['n']})" if p else "-")
            lines.append(f"| {r} | " + " | ".join(cells) + " |")
    hh = head_to_head(exp)
    if hh:
        lines += ["", "## Each arm that updates itself against every other arm, in the last round both ran, all tasks, "
                  "paired", "", "| arm | other arm | round | pairs | arm succeeded | other succeeded | +/- | p |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {x['arm']} | {x['other']} | {x['round']} | {x['pairs']} | {x['arm_success']} | "
                  f"{x['other_success']} | +{x['better']}/-{x['worse']} | {x['p']} |" for x in hh]
    ja = judge_agreement(exp)
    if ja["n"]:
        lines += ["", f"## The judge against the person: {ja['agree']} of {ja['n']} agree; judge said done and the "
                  f"person not: {ja['judge_done_person_not']}; judge said not done and the person done: "
                  f"{ja['judge_not_person_done']}"]
    return "\n".join(lines) + "\n"


def by_task(exp: Experiment) -> List[str]:
    """Success per task and arm, every round together; then the failed episodes by the agent's own category (where
    a chain of perception, grasp and placement broke)."""
    res = load_results(Paths(exp))
    arms = [a.id for a in exp.arms if any(x["arm"] == a.id for x in res)]
    if not res:
        return []
    lines = ["", "## By task, every round together", "", "| task | " + " | ".join(arms) + " |",
             "|---|" + "---|" * len(arms)]
    for t in exp.tasks:
        lines.append(f"| {t.id} | " + " | ".join(_frac([x for x in res if x["arm"] == a and x["task"] == t.id])
                                                  for a in arms) + " |")
    cats: Dict[Tuple[str, str], int] = {}
    for x in res:
        if not x["success"]:
            k = (x["arm"], x.get("failure_category") or "none (the agent claimed done)")
            cats[k] = cats.get(k, 0) + 1
    if cats:
        lines += ["", "## Failed episodes by the agent's own failure category", "", "| arm | category | episodes |",
                  "|---|---|---|"]
        lines += [f"| {a} | {c} | {n} |" for (a, c), n in sorted(cats.items(), key=lambda kv: (kv[0][0], -kv[1]))]
    return lines


def failures(exp: Experiment, arm: Optional[str] = None) -> str:
    """Every failed episode with the agent's own category and the person's note: where to improve next."""
    res = sorted(load_results(Paths(exp)), key=lambda x: (x["arm"], int(x["round"]), x["task"]))
    out = []
    for x in res:
        if x["success"] or (arm and x["arm"] != arm):
            continue
        out.append(f"- {x['arm']} r{x['round']} {x['task']}: agent {x.get('failure_category') or 'claimed done'}"
                   + (f"; judge: {x['judge_reason']}" if x.get("judge_reason") else "")
                   + (f"; note: {x['label_note']}" if x.get("label_note") else ""))
    return "\n".join(out) + "\n"
