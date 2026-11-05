"""Per arm and round: success on the tasks learned from and on the held-out tasks, time per episode, size of the state,
and paired comparisons (same task and trial) against the arm's round 0 and against the control arm in the same round."""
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


def _frac(xs: List[Dict]) -> str:
    k = sum(bool(x["success"]) for x in xs)
    return f"{k}/{len(xs)} ({100 * k / len(xs):.0f}%)" if xs else "-"


def table(exp: Experiment) -> List[Dict[str, Any]]:
    paths = Paths(exp)
    res = load_results(paths)
    control = next((a.id for a in exp.arms if a.method == "none"), None)
    rows = []
    for arm in exp.arms:
        for r in range(exp.rounds):
            xs = [x for x in res if x["arm"] == arm.id and int(x["round"]) == r]
            if not xs:
                continue
            row: Dict[str, Any] = {"arm": arm.id, "method": arm.method, "round": r, "n": len(xs),
                                   "learned_from": _frac([x for x in xs if x["split"] == "evolve"]),
                                   "held_out": _frac([x for x in xs if x["split"] == "heldout"]),
                                   "all": _frac(xs),
                                   "time_s": round(sum(x["time_s"] for x in xs) / len(xs), 1)}
            st = paths.state(arm.id, r)
            if st.exists():
                s = json.loads(st.read_text())
                row["state"] = {"notes": len(s["notes"]), "entries": len(s["entries"]), "memory": len(s["memory"])}
            for name, other in (("vs_round0", [x for x in res if x["arm"] == arm.id and int(x["round"]) == 0]),
                                ("vs_control", [x for x in res if x["arm"] == control and int(x["round"]) == r])):
                if (name == "vs_round0" and r == 0) or (name == "vs_control" and arm.id == control) or not other:
                    continue
                n, b, c = _paired(xs, other)
                row[name] = {"pairs": n, "better": b, "worse": c, "p": round(mcnemar_p(b, c), 3)}
            rows.append(row)
    return rows


def pooled(exp: Experiment, first: int = 1) -> List[Dict[str, Any]]:
    """Each arm against the control arm over rounds >= first together, paired by round, task and trial: one round
    of a handful of tasks cannot show a difference; the updated rounds together can."""
    res = load_results(Paths(exp))
    control = next((a.id for a in exp.arms if a.method == "none"), None)
    out = []
    for arm in exp.arms:
        if arm.id == control:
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
            out.append({"arm": arm.id, "split": split, "pairs": len(common), "arm_success": sum(ia[k] for k in common),
                        "control_success": sum(ic[k] for k in common), "better": b, "worse": c,
                        "p": round(mcnemar_p(b, c), 3)})
    return out


def markdown(exp: Experiment) -> str:
    rows = table(exp)
    head = ("| arm | method | round | tasks learned from | held-out tasks | all | s / episode | state | "
            "vs round 0 (+/-, p) | vs control (+/-, p) |\n|---|---|---|---|---|---|---|---|---|---|")
    lines = [f"# {exp.name}", "", f"label used by the updates: {exp.label}; trials per task per round: "
             f"{exp.trials_per_task}", "", head]
    for x in rows:
        st = x.get("state") or {}
        st_s = " ".join(f"{k} {v}" for k, v in st.items() if v) or "-"
        cmp = lambda d: f"+{d['better']}/-{d['worse']}, p={d['p']}" if d else "-"
        lines.append(f"| {x['arm']} | {x['method']} | {x['round']} | {x['learned_from']} | {x['held_out']} | {x['all']}"
                     f" | {x['time_s']} | {st_s} | {cmp(x.get('vs_round0'))} | {cmp(x.get('vs_control'))} |")
    pl = pooled(exp)
    if pl:
        lines += ["", "## Updated rounds (1 and later) together, against the control arm, paired", "",
                  "| arm | tasks | pairs | arm succeeded | control succeeded | +/- | p |", "|---|---|---|---|---|---|---|"]
        lines += [f"| {x['arm']} | {'learned from' if x['split'] == 'evolve' else 'held out'} | {x['pairs']} | "
                  f"{x['arm_success']} | {x['control_success']} | +{x['better']}/-{x['worse']} | {x['p']} |" for x in pl]
    return "\n".join(lines) + "\n"


def failures(exp: Experiment, arm: Optional[str] = None) -> str:
    """Every failed episode with the agent's own category and the person's note: where to improve next."""
    res = sorted(load_results(Paths(exp)), key=lambda x: (x["arm"], int(x["round"]), x["task"]))
    out = []
    for x in res:
        if x["success"] or (arm and x["arm"] != arm):
            continue
        out.append(f"- {x['arm']} r{x['round']} {x['task']}: agent {x.get('failure_category') or 'claimed done'}"
                   + (f"; note: {x['label_note']}" if x.get("label_note") else ""))
    return "\n".join(out) + "\n"
