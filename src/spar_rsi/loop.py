"""One round: every arm runs every task (the person sets the scene up), the outcome is checked (by a VLM judge from the
camera images before and after, by the person, or both), then each arm updates.

Resumable: an episode with a result in results.jsonl is not run again; a void episode is run again, later in the same
round.

The operator (ConsoleOperator; spar_rsi.web.WebOperator; AutoOperator for tests) is asked:
  setup(i, n, item, task, arm, ref, cfg, check) -> "go" | "skip" | "quit"
      ref: the first set-up of this task in the round (an image path); check(live, reference) -> the judge's set-up
      check (or None), for an operator that can see the cameras
  start_check                   -> that check at the start, if made (attribute; optional)
  before_image()                -> the side image when the person pressed start, or None        (optional)
  running(recording, control)   -> the episode starts: what to show live, the stop button       (optional)
  images(saved)                 -> the images before and after were saved (relative paths)      (optional)
  judging()                     -> the judge is looking                                         (optional)
  label(rec, task, arm, dt, judged, need) -> {"void": bool, "human": True | False | None, "note": str}
      need: the person's verdict is required (label: human, or the judge gave none)
  result(row)                   -> what was recorded                                            (optional)
  updated(row)                  -> the same episode later, with the judge's failure description (optional)

Without a person: a success ends (t_end) when the gripper let go after its last grasp; for a failure the judge
watches the recording and says what went wrong (the note for the review) and from when it could no longer succeed.
"""
from __future__ import annotations

import shutil
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from spar_rsi.cell import arm_config
from spar_rsi.digest import episode_text, memory_plan
from spar_rsi.evolve import Ask, evolve_arm
from spar_rsi.experiment import (Experiment, Paths, append_result, key, load_results, schedule, success,
                                 update_result)
from spar_rsi.inject import applied, entries_picked
from spar_rsi.judge import check_setup, describe_failure, judge_ask, judge_episode
from spar_rsi.record import DEFAULT_RECORD, Control, Recording, jpeg_bytes, pick_frames, read_jsonl, release_time
from spar_rsi.state import load_state


class ConsoleOperator:
    """The person at the robot, in the terminal: sets the scene up before each episode and, when needed, says whether
    the task was done (Enter takes the judge's verdict)."""

    def __init__(self, input_fn: Callable[[str], str] = input, out: Callable[[str], None] = print):
        self.input, self.out = input_fn, out

    def setup(self, i: int, n: int, item: Dict[str, Any], task, arm, ref=None, cfg=None, check=None) -> str:
        self.out(f"\n[round {item['round']}  {i + 1}/{n}]  arm {arm.id} ({arm.method})  task {task.id} ({task.split})"
                 f"  trial {item['trial'] + 1}\n  instruction: {task.instruction}"
                 + (f"\n  set up: {task.setup}" if task.setup else "")
                 + (f"\n  as in: {ref}" if ref else "")
                 + "\n  Put the scene back exactly as for the other arms of this task; gripper at home.")
        while True:
            a = self.input("  Enter = start, s = skip for now, q = quit > ").strip().lower()
            if a in ("", "s", "q"):
                return {"": "go", "s": "skip", "q": "quit"}[a]

    def label(self, rec: Dict[str, Any], task, arm, dt: float, judged: Optional[Dict[str, Any]] = None,
              need: bool = True) -> Dict[str, Any]:
        claim = rec.get("claimed_success")
        self.out(f"  agent says: {'done' if claim else 'not verified' if claim is None else 'not done'}"
                 + (f" ({rec.get('failure_category')})" if rec.get("failure_category") else "")
                 + f"; {dt:.0f} s" + (f"; ARM FAULT {rec['backend_fault']}" if rec.get("backend_fault") else ""))
        jd = judged.get("done") if judged else None
        if judged:
            self.out("  judge says: " + (f"{'done' if jd else 'not done'} ({judged['confidence']}): {judged['reason']}"
                                         if jd is not None else f"no verdict ({judged.get('error')})"))
        enter = jd is not None
        while True:
            a = self.input(f"  Was the task done? {'Enter = as the judge says, ' if enter else ''}y = yes, n = no, "
                           "x = void (set-up or hardware problem: run again) > ").strip().lower()
            if a in ("y", "n", "x") or (a == "" and enter):
                break
        if a == "x":
            return {"void": True, "human": None, "note": ""}
        human = {"y": True, "n": False}.get(a, jd if need else None)
        note = self.input("  note for the agent's review, optional (e.g. wrong object / missed grasp / slipped / "
                          "placed off / tipped over / collision / no plan) > ").strip()
        return {"void": False, "human": human, "note": note}


class AutoOperator:
    """No person: every scene is ready; the verdict is the agent's own claim (`human=True`: fake cell, tests), or,
    with `human=False`, the judge's when it gives one."""

    def __init__(self, out: Callable[[str], None] = lambda s: None, human: bool = True):
        self.out, self.human = out, human

    def setup(self, *a, **kw) -> str:
        return "go"

    def label(self, rec, task, arm, dt, judged=None, need=True):
        h = bool(rec.get("claimed_success")) if (self.human or need) else None
        return {"void": False, "human": h, "note": ""}


def round_complete(exp: Experiment, paths: Paths, arm_id: str, r: int) -> bool:
    have = {(x["task"], int(x["trial"])) for x in load_results(paths) if x["arm"] == arm_id and int(x["round"]) == r}
    return all((t.id, k) in have for t in exp.tasks_in(r) for k in range(exp.trials_per_task))


def verdicts_missing(exp: Experiment, paths: Paths, arm_id: str, r: int) -> int:
    """Episodes of the round (tasks learned from) without the verdict that the arm's updates learn from."""
    label = exp.arm(arm_id).label or exp.label
    if label == "self":
        return 0
    learn = {t.id for t in exp.tasks if t.split == "evolve"}
    return sum(1 for x in load_results(paths) if x["arm"] == arm_id and int(x["round"]) == r and x["task"] in learn
               and success(x, label) is None)


def ensure_state(exp: Experiment, paths: Paths, arm_id: str, r: int, ask: Optional[Ask] = None) -> None:
    """State r exists, or round r-1 is complete and the update is made now. An arm without updates needs none."""
    if r == 0 or exp.arm(arm_id).method == "none" or paths.state(arm_id, r).exists():
        return
    if not round_complete(exp, paths, arm_id, r - 1):
        raise RuntimeError(f"arm {arm_id}: round {r - 1} is not complete, so round {r} cannot start")
    if verdicts_missing(exp, paths, arm_id, r - 1):
        raise RuntimeError(f"arm {arm_id}: episodes of round {r - 1} have no verdict yet; confirm them first")
    evolve_arm(exp, paths, arm_id, r - 1, ask=ask)


def reference_image(paths: Paths, r: int, task: str, trial: int) -> Optional[str]:
    """The side image at the start of the first episode of this task and trial in this round: how to set it up."""
    rows = [x for x in load_results(paths) if int(x["round"]) == r and x["task"] == task and int(x["trial"]) == trial
            and x.get("before_image")]
    if not rows:
        return None
    return str(paths.root / min(rows, key=lambda x: x.get("ts", ""))["before_image"])


def _try(f, out, what):
    try:
        return f()
    except Exception as e:
        out(f"  could not {what}: {e!r}"[:300])
        return None


def run_round(exp: Experiment, r: int, cell, operator, arms: Optional[List[str]] = None, evolve: bool = True,
              ask: Optional[Ask] = None, out: Callable[[str], None] = print, judge: Optional[Ask] = None
              ) -> Dict[str, Any]:
    """`ask`: the reviewers' model (tests; by default each arm's own); `judge`: the judge's model (tests; by default
    the experiment's judge)."""
    paths = Paths(exp)
    paths.root.mkdir(parents=True, exist_ok=True)
    snap = paths.root / "experiment.yaml"
    if exp.source_path and not snap.exists():
        shutil.copy(exp.source_path, snap)
    ids = [a.id for a in exp.arms if (arms is None or a.id in arms) and a.runs_in(r)]
    for a in ids:
        ensure_state(exp, paths, a, r, ask)
    rc = {**DEFAULT_RECORD, **exp.record}
    judges: Dict[str, Optional[Ask]] = {}
    pending: List[threading.Thread] = []  # failure descriptions still being written
    skipped, ran, stop = set(), 0, False
    while not stop:  # a void episode comes back in the next pass
        done = {key(x) for x in load_results(paths)}
        todo = [s for s in schedule(exp, r, ids) if (r, s["arm"], s["task"], s["trial"]) not in done | skipped]
        if not todo:
            break
        out(f"round {r}: {len(todo)} episodes to run ({len(done)} already in the experiment)")
        for i, s in enumerate(todo):
            res = _episode(exp, paths, r, s, i, len(todo), cell, operator, rc, judges, judge, out, pending)
            if res == "quit":
                stop = True
                break
            if res == "skip":
                skipped.add((r, s["arm"], s["task"], s["trial"]))
            ran += res == "ran"
    for th in pending:
        th.join()
    logs = {}
    if evolve:
        for a in ids:
            if exp.arm(a).method == "none" or not round_complete(exp, paths, a, r) or r + 1 >= exp.rounds:
                continue
            missing = verdicts_missing(exp, paths, a, r)
            if missing:
                out(f"arm {a}: {missing} episodes of round {r} still need a verdict; its update waits for them")
                continue
            logs[a] = evolve_arm(exp, paths, a, r, ask=ask)
            out(f"update after round {r}, arm {a}: {summary_of(logs[a])}")
    return {"ran": ran, "updates": logs}


INFRA_ERRORS = ("request_failed", "cli_timeout", "no result from the cli", "Connection refused", "timed out",
                "URLError")


def void_hint(rec: Dict[str, Any], stopped: bool, start_check: Optional[Dict[str, Any]]) -> Optional[str]:
    """Why this episode should perhaps be run again rather than counted (the person decides)."""
    if start_check and start_check.get("matches") is False:
        return f"set-up did not match the reference at the start: {start_check.get('differences', '')}"[:300]
    if rec.get("backend_fault") and not stopped:
        return f"arm fault: {rec['backend_fault']}"[:300]
    plan = rec.get("plan") or {}
    text = " ".join(str(x) for x in (plan.get("rationale"), (plan.get("usage") or {}).get("error"),
                                       rec.get("failure_detail"), rec.get("error")) if x)
    if any(m in text for m in INFRA_ERRORS):
        return f"the model did not answer: {text}"[:300]
    if rec.get("failure_category") == "agent_error":
        return f"the program stopped with an error: {rec.get('failure_detail')}"[:300]
    return None


def _judge_of(exp, arm, judges, judge, out):
    if not (exp.judge or judge is not None):
        return None
    if arm.id not in judges:
        judges[arm.id] = judge or _try(lambda: judge_ask(exp, arm), out, "set up the judge")
    return judges[arm.id]


def _describe_later(exp, paths, k, rdir, instruction, reason, jask, operator, out) -> threading.Thread:
    """The judge watches the recording of a failed episode; the row gets its description and, unless the person set
    one, the end of the episode."""
    def work():
        frames = pick_frames(rdir)
        d = describe_failure(jask, instruction, frames, read_jsonl(rdir / "actions.jsonl"), reason or "")
        if "error" in d:
            out(f"  failure description: {d['error']}"[:200])
            return

        def change(row):
            if row.get("failure_note_by") == "person" or row.get("success") is not False:
                return None  # the person wrote one, or the verdict changed meanwhile
            row.update(failure_note=d["what_went_wrong"], failure_moment_s=d["moment_s"])
            if row.get("t_end_by") != "person" and d["moment_s"] is not None:
                row.update(t_end=d["moment_s"], t_end_by="auto")
            return row
        new = update_result(paths, k, change)
        if new is not None and hasattr(operator, "updated"):
            operator.updated(new)
    th = threading.Thread(target=work, daemon=True, name="rsi-describe")
    th.start()
    return th


def _episode(exp, paths, r, s, i, n, cell, operator, rc, judges, judge, out, pending) -> str:
    task, arm = exp.task(s["task"]), exp.arm(s["arm"])
    st = load_state(paths, arm.id, r, arm.method)
    cfg = arm_config(arm)
    open_agent = bool((cfg.open_agent or {}).get("enabled"))
    jask = _judge_of(exp, arm, judges, judge, out)
    check = None
    if jask is not None and (exp.judge or {}).get("setup_check", True):
        check = lambda live, ref: check_setup(jask, task.instruction, task.setup, live, ref)
    go = operator.setup(i, n, s, task, arm, reference_image(paths, r, task.id, s["trial"]), cfg, check)
    if go in ("quit", "skip"):
        return go
    rdir = paths.recording(arm.id, r, task.id, s["trial"], time.strftime("%Y%m%d_%H%M%S"))
    rdir.mkdir(parents=True, exist_ok=True)
    images = bool(exp.judge) or judge is not None or rc["enabled"]
    before = getattr(operator, "before_image", lambda: None)()
    if before is None and images:
        before = (_try(lambda: cell.snapshot(cfg, ("side",)), out, "take the image before") or {}).get("side")
    recording = Recording(rdir, **rc) if rc["enabled"] else None
    control = Control()
    if hasattr(operator, "running"):
        operator.running(recording, control)
    with applied(st, arm.method, task.instruction, open_agent, exp.limit("memory_min_overlap")) as used:
        t0 = time.monotonic()
        try:
            rec = cell.run(cfg, task.instruction, paths.episodes(arm.id, r), one_pass=arm.one_pass,
                           recording=recording, control=control)
        except Exception as e:  # e.g. a reply the agent's code cannot use: the outcome is still checked
            out(f"  the episode stopped with an error: {e!r}"[:400])
            rec = error_record(task.instruction, e)
        dt = time.monotonic() - t0
    meta = recording.close(stopped_by_operator=control.stop_requested, stop_t=control.stopped_at) if recording else {}
    after = (_try(lambda: cell.snapshot(cfg, ("side", "wrist")), out, "take the images after") or {}) if images else {}
    saved = {}
    for name, img in (("before", before), *((f"after_{k}", v) for k, v in after.items())):
        if img is not None:
            (rdir / f"{name}.jpg").write_bytes(jpeg_bytes(img, 960, 85))
            saved[name] = str((rdir / f"{name}.jpg").relative_to(paths.root))
    if hasattr(operator, "images"):
        operator.images(saved)
    judged = None
    if exp.judge or judge is not None:
        if hasattr(operator, "judging"):
            operator.judging()
        judged = judge_episode(jask, task.instruction, before, after) if jask else {"error": "no judge"}
    jd = judged.get("done") if judged else None
    need = (arm.label or exp.label) == "human" or jd is None
    lab = operator.label(rec, task, arm, dt, judged, need)
    if lab.get("void"):
        out("  void: not recorded; it will be run again")
        return "void"
    human = lab.get("human")
    verdict = human if human is not None else jd
    if open_agent:
        used["entries"] = entries_picked(rec)
    j = judged or {}
    start_check = getattr(operator, "start_check", None)
    t_end = release_time(rdir) if (verdict and recording) else None
    row = {
        "round": r, "arm": arm.id, "method": arm.method, "task": task.id, "trial": s["trial"], "split": task.split,
        "instruction": task.instruction, "success": verdict, "human_success": human, "judge_success": jd,
        "label_note": lab.get("note", ""), "judge_confidence": j.get("confidence"), "judge_reason": j.get("reason"),
        "judge_scene_changed": j.get("scene_changed"), "judge_error": j.get("error"), "judge_s": j.get("judge_s"),
        "claimed_success": rec.get("claimed_success"), "failure_category": rec.get("failure_category"),
        "time_s": round(dt, 1), "t_end": t_end, "t_end_by": "auto" if t_end is not None else None,
        "failure_note": None, "failure_moment_s": None, "setup_check": start_check,
        "void_hint": void_hint(rec, control.stop_requested, start_check),
        "planner_s": round(float((rec.get("usage") or {}).get("latency_s") or 0), 1),
        "stopped_by_operator": control.stop_requested, "stop_t": control.stopped_at,
        "notes_used": used["notes"], "entries_used": used["entries"], "memory_used": used["memory"],
        "episode_json": rec.get("episode_json"), "backend_fault": rec.get("backend_fault"),
        "recording": str(rdir.relative_to(paths.root)) if recording else None,
        "recording_frames": meta.get("frames"), "before_image": saved.get("before"),
        "after_images": {k[len("after_"):]: v for k, v in saved.items() if k.startswith("after_")},
        "model": cfg.agent.planner.model, "config": arm.config, "digest": episode_text(rec),
        "memory_plan": memory_plan(rec), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    append_result(paths, row)
    if hasattr(operator, "result"):
        operator.result(row)
    if (verdict is False and recording is not None and jask is not None
            and (exp.judge or {}).get("describe_failures", True)):
        pending.append(_describe_later(exp, paths, key(row), rdir, task.instruction, j.get("reason"), jask,
                                       operator, out))
    return "ran"


def correct(exp: Experiment, round_: int, arm: str, task: str, trial: int, **changes) -> Dict[str, Any]:
    """The person's later corrections of an episode: the verdict (human_success), the note, the moment the task was
    done or lost (t_end, seconds on the recording's clock), or void (it is run again). Appended as a new line of
    results.jsonl (the last line wins)."""
    paths = Paths(exp)
    k = (int(round_), arm, task, int(trial))
    bad = set(changes) - {"human_success", "label_note", "t_end", "void", "failure_note", "void_hint_dismissed"}
    if bad:
        raise ValueError(f"cannot change {sorted(bad)}")

    def change(row):
        was = row.get("success")
        row = {**row, **changes, "corrected_ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if "human_success" in changes:
            h = changes["human_success"]
            row["success"] = h if h is not None else row.get("judge_success")
        if "t_end" in changes:
            row["t_end_by"] = "person" if changes["t_end"] is not None else None
        if "failure_note" in changes:
            row["failure_note_by"] = "person" if changes["failure_note"] else None
        if row.get("success") != was:  # what the judge's model derived from the old verdict no longer holds
            if row.get("failure_note_by") != "person":
                row["failure_note"], row["failure_moment_s"] = None, None
            if row.get("t_end_by") != "person":
                rel = release_time(paths.root / row["recording"]) if (row.get("success") and row.get("recording")) \
                    else None
                row["t_end"], row["t_end_by"] = rel, ("auto" if rel is not None else None)
        return row
    row = update_result(paths, k, change)
    if row is None:
        raise KeyError(f"no episode {k}")
    return row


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
