"""Short text views of an episode record (what spar_real.runner.run_instruction returns), for the review call, and
the plan of a success, for the memory arm. No coordinates: the next scene is laid out differently."""
from __future__ import annotations

from typing import Any, Dict, List


def _clip(s: Any, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 3] + "..."


def is_open(rec: Dict[str, Any]) -> bool:
    return rec.get("agent") == "open" or "rounds" in rec


def _classic_plan(rec: Dict[str, Any]) -> List[str]:
    plan = rec.get("plan") or {}
    desc = {o.get("object_id"): o.get("description", "") for o in plan.get("object_queries") or []}
    out = []
    for c in plan.get("ordered_skill_calls") or []:
        t = c.get("semantic_targets") or {}
        out.append(f"{c.get('skill_name', 'pick_place')}: pick {_clip(desc.get(t.get('pick'), t.get('pick')), 60)!r} "
                   f"-> place {_clip(desc.get(t.get('place'), t.get('place')), 60)!r}; grasp {c.get('grasp_strategy')}, "
                   f"approach {c.get('approach')}, placement {c.get('placement')}")
    return out


def _open_rounds(rec: Dict[str, Any], detail: bool) -> List[str]:
    out = []
    for rnd in rec.get("rounds") or []:
        step = rnd.get("step") or {}
        wps = step.get("waypoints") or []
        line = f"round {rnd.get('round')}: {_clip(step.get('assessment'), 160)}"
        if wps:
            names = ", ".join(f"{w.get('name')}({'close' if w.get('gripper_after_arrival') == 'closed' else 'open'})"
                              for w in wps[:12])
            line += f" | strategy: {_clip(step.get('strategy'), 160)} | waypoints: {names}"
        if detail:
            ex = rnd.get("execution") or []
            if ex:
                reached = sum(1 for e in ex if e.get("reached"))
                flags = [f"{e['name']}: {k}" for e in ex for k in ("lost_grip", "skipped")
                         if e.get(k)]
                flags += [f"{e['name']}: nothing between the fingers" for e in ex
                          if e.get("something_between_fingers") is False]
                line += f" | executed: {reached}/{len(ex)} reached" + (f"; {'; '.join(flags[:4])}" if flags else "")
            if rnd.get("program_problems"):
                line += f" | program problems: {_clip(rnd['program_problems'], 120)}"
        out.append(line)
    return out


def episode_text(rec: Dict[str, Any]) -> str:
    """The episode as the agent's reviewer sees it (the result line is added by the caller)."""
    lines = [f"task: {rec.get('instruction')!r}"]
    if is_open(rec):
        lines += _open_rounds(rec, detail=True)
        if rec.get("knowledge"):
            lines.append(f"knowledge in the prompt: {', '.join(rec['knowledge'])}")
    else:
        lines += _classic_plan(rec)
        for st in rec.get("steps") or []:
            if st.get("failure_category"):
                lines.append(f"move {st.get('step', 0) + 1}: {st.get('failure_category')} after "
                             f"{len(st.get('attempts') or [])} attempt(s)")
    claim = rec.get("claimed_success")
    lines.append(f"your own verdict: {'done' if claim else 'not verified' if claim is None else 'not done'}"
                 + (f" ({rec.get('failure_category')}: {_clip(rec.get('failure_detail'), 160)})"
                    if rec.get("failure_category") else ""))
    if rec.get("backend_fault"):
        lines.append(f"the arm stopped with a fault: {_clip(rec['backend_fault'], 120)}")
    return "\n".join(lines)


def memory_plan(rec: Dict[str, Any]) -> str:
    """What a success planned, without positions: objects, grasp and placement choices, or the stages and waypoints."""
    if is_open(rec):
        return "\n".join(_open_rounds(rec, detail=False)[:6])
    return "\n".join(_classic_plan(rec))
