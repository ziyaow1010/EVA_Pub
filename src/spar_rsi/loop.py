"""One round: every arm runs every task (the person sets up the scene and gives the verdict), then each arm updates.

Resumable: an episode with a verdict in results.jsonl is not run again; a void episode (x) is run again later.
"""
from __future__ import annotations

import shutil
import time
from typing import Any, Callable, Dict, List, Optional

from spar_rsi.cell import arm_config
from spar_rsi.digest import episode_text, memory_plan
from spar_rsi.evolve import Ask, evolve_arm
from spar_rsi.experiment import Experiment, Paths, append_result, load_results, schedule
from spar_rsi.inject import applied, entries_picked
from spar_rsi.state import load_state


class ConsoleOperator:
    """The person at the robot: sets the scene up before each episode and says whether the task was done."""

    def __init__(self, input_fn: Callable[[str], str] = input, out: Callable[[str], None] = print):
        self.input, self.out = input_fn, out

    def setup(self, i: int, n: int, item: Dict[str, Any], task, arm) -> str:
        self.out(f"\n[round {item['round']}  {i + 1}/{n}]  arm {arm.id} ({arm.method})  task {task.id} ({task.split})"
                 f"  trial {item['trial'] + 1}\n  instruction: {task.instruction}"
                 + (f"\n  set up: {task.setup}" if task.setup else "")
                 + "\n  Put the scene back exactly as for the other arms of this task; gripper at home.")
        while True:
            a = self.input("  Enter = start, s = skip for now, q = quit > ").strip().lower()
            if a in ("", "s", "q"):
                return {"": "go", "s": "skip", "q": "quit"}[a]

    def label(self, rec: Dict[str, Any], task, arm, dt: float):
        claim = rec.get("claimed_success")
        self.out(f"  agent says: {'done' if claim else 'not verified' if claim is None else 'not done'}"
                 + (f" ({rec.get('failure_category')})" if rec.get("failure_category") else "")
                 + f"; {dt:.0f} s" + (f"; ARM FAULT {rec['backend_fault']}" if rec.get("backend_fault") else ""))
        while True:
            a = self.input("  Was the task done? y = yes, n = no, x = void (set-up or hardware problem: run again) > ")
            a = a.strip().lower()
            if a in ("y", "n", "x"):
                break
        if a == "x":
            return None, ""
        note = self.input("  note for the agent's review, optional (e.g. wrong object / missed grasp / slipped / "
                          "placed off / tipped over / collision / no plan) > ").strip()
        return a == "y", note


class AutoOperator:
    """No person: every scene is ready and the verdict is the episode's own outcome (fake cell, tests)."""

    def __init__(self, out: Callable[[str], None] = lambda s: None):
        self.out = out

    def setup(self, *a) -> str:
        return "go"

    def label(self, rec, task, arm, dt):
        return bool(rec.get("claimed_success")), ""


def round_complete(exp: Experiment, paths: Paths, arm_id: str, r: int) -> bool:
    have = {(x["task"], int(x["trial"])) for x in load_results(paths) if x["arm"] == arm_id and int(x["round"]) == r}
    return all((t.id, k) in have for t in exp.tasks for k in range(exp.trials_per_task))


def ensure_state(exp: Experiment, paths: Paths, arm_id: str, r: int, ask: Optional[Ask] = None) -> None:
    """State r exists, or round r-1 is complete and the update is made now. An arm without updates needs none."""
    if r == 0 or exp.arm(arm_id).method == "none" or paths.state(arm_id, r).exists():
        return
    if not round_complete(exp, paths, arm_id, r - 1):
        raise RuntimeError(f"arm {arm_id}: round {r - 1} is not complete, so round {r} cannot start")
    evolve_arm(exp, paths, arm_id, r - 1, ask=ask)


def run_round(exp: Experiment, r: int, cell, operator, arms: Optional[List[str]] = None, evolve: bool = True,
              ask: Optional[Ask] = None, out: Callable[[str], None] = print) -> Dict[str, Any]:
    paths = Paths(exp)
    paths.root.mkdir(parents=True, exist_ok=True)
    snap = paths.root / "experiment.yaml"
    if exp.source_path and not snap.exists():
        shutil.copy(exp.source_path, snap)
    ids = [a.id for a in exp.arms if (arms is None or a.id in arms) and a.runs_in(r)]
    for a in ids:
        ensure_state(exp, paths, a, r, ask)
    done = {(int(x["round"]), x["arm"], x["task"], int(x["trial"])) for x in load_results(paths)}
    todo = [s for s in schedule(exp, r, ids) if (r, s["arm"], s["task"], s["trial"]) not in done]
    out(f"round {r}: {len(todo)} episodes to run ({len(done)} already labelled in the experiment)")
    ran = 0
    for i, s in enumerate(todo):
        task, arm = exp.task(s["task"]), exp.arm(s["arm"])
        st = load_state(paths, arm.id, r, arm.method)
        cfg = arm_config(arm)
        open_agent = bool((cfg.open_agent or {}).get("enabled"))
        go = operator.setup(i, len(todo), s, task, arm)
        if go == "quit":
            break
        if go == "skip":
            continue
        with applied(st, arm.method, task.instruction, open_agent, exp.limit("memory_min_overlap")) as used:
            t0 = time.monotonic()
            try:
                rec = cell.run(cfg, task.instruction, paths.episodes(arm.id, r), one_pass=arm.one_pass)
            except Exception as e:  # e.g. a reply the agent's code cannot use: the person still gives the verdict
                out(f"  the episode stopped with an error: {e!r}"[:400])
                rec = error_record(task.instruction, e)
            dt = time.monotonic() - t0
        verdict, note = operator.label(rec, task, arm, dt)
        if verdict is None:
            out("  void: not recorded; it will be run again")
            continue
        if open_agent:
            used["entries"] = entries_picked(rec)
        append_result(paths, {
            "round": r, "arm": arm.id, "method": arm.method, "task": task.id, "trial": s["trial"], "split": task.split,
            "instruction": task.instruction, "success": verdict, "label_note": note,
            "claimed_success": rec.get("claimed_success"), "failure_category": rec.get("failure_category"),
            "time_s": round(dt, 1), "planner_s": round(float((rec.get("usage") or {}).get("latency_s") or 0), 1),
            "notes_used": used["notes"], "entries_used": used["entries"], "memory_used": used["memory"],
            "episode_json": rec.get("episode_json"), "backend_fault": rec.get("backend_fault"),
            "model": cfg.agent.planner.model, "config": arm.config, "digest": episode_text(rec),
            "memory_plan": memory_plan(rec) if verdict else "", "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
        ran += 1
    logs = {}
    if evolve:
        for a in ids:
            if exp.arm(a).method != "none" and round_complete(exp, paths, a, r) and r + 1 < exp.rounds:
                logs[a] = evolve_arm(exp, paths, a, r, ask=ask)
                out(f"update after round {r}, arm {a}: {summary_of(logs[a])}")
    return {"ran": ran, "updates": logs}


def error_record(instruction: str, e: Exception) -> Dict[str, Any]:
    """An episode that stopped with an exception, in the shape of an episode record."""
    detail = f"{type(e).__name__}: {e}"[:300]
    return {"instruction": instruction, "agent": "classic", "claimed_success": None, "failure_category": "agent_error",
            "failure_detail": detail, "error": detail, "plan": None, "steps": [], "episode_json": None}


def summary_of(log: Dict[str, Any]) -> str:
    if not log:
        return "nothing to do"
    if log.get("error"):
        return f"review failed ({log['error'][:120]}); state carried over"
    parts = [f"{k} {log[k]}" for k in ("applied", "dropped_by_rule", "rejected", "added") if log.get(k)]
    parts += [f"{k} {log[k]}" for k in ("n_notes", "n_entries", "n_memory") if k in log]
    return ", ".join(parts) or "no change"
