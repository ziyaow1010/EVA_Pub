"""The update after a round: each arm reads its own episodes of the tasks it learns from and writes its next state.

Held-out tasks never enter an update: not in the review, not in the use statistics that decide what is dropped.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from spar_rsi.experiment import Arm, Experiment, Paths, load_results, success
from spar_rsi.inject import LEARNED_PREFIX
from spar_rsi.state import load_state, save_state, when_matches

Ask = Callable[[str, List[str], str, Dict[str, Any]], Tuple[Optional[Dict[str, Any]], Dict[str, Any]]]

AGENT_DESC = {
    "classic": ("For each task you look at one side-camera image and choose which object to pick and where to put it "
                "(image points), a grasp strategy, an approach and a placement; a 3D module measures the geometry from "
                "depth and executes the move."),
    "open": ("For each stage of a task you look at the camera images, ask for 3D measurements of points, and write a "
             "waypoint program (positions, gripper open or closed) that the arm runs; then you see the result and plan "
             "the next stage."),
}
ROBOT = ("You plan the moves of a real robot arm (a 6-joint UFACTORY 850 with a parallel-jaw gripper) on a real table. "
         "It cannot feel contact, and its camera calibration is good to about a centimetre.")

LESSONS_SYSTEM = """{robot} {agent}

You keep a short list of notes that is shown to you before each attempt (only the notes whose "when" words occur in the task instruction). You will see your current notes, with how often each was shown since it was written and how many of those attempts succeeded, then what happened in this round's attempts. "result" is the outcome as checked from the cameras or by the person at the robot; "their note" is the person's comment, if any.

Edit the notes so that your next attempts succeed more often. You may add a note, rewrite a note (keep its id), or delete a note that is not helping. At most {max_edits} edits. Every note must be concrete and usable from the instruction and the image alone, before anything is measured (for example: how to tell look-alike objects apart, which grasp for which kind of object, where to point on a container, how high to let go). At most {words} words per note. Base every edit on the evidence. The "when" words decide in which tasks a note is shown: name words from the task instructions it is about ("any" only if it truly helps every task).

Answer with one JSON object only: {{"edits": [{{"op": "add", "when": "word, word", "text": "..."}}, {{"op": "rewrite", "id": "n3", "when": "word, word", "text": "..."}}, {{"op": "delete", "id": "n2"}}]}}"""

KNOWLEDGE_SYSTEM = """{robot} {agent}

Before each task a triage step picks, from a library of know-how entries, the ones whose "use_when" fits the task; only those are in your prompt. You will see the entries learned from earlier rounds (with how often each was picked and how many of those episodes succeeded), the hand-written entries (id: use_when; do not repeat them), then what happened in this round's episodes. "result" is the outcome as checked from the cameras or by the person at the robot; "their note" is the person's comment, if any.

Turn what went wrong into general manipulation know-how that would have prevented it: how kinds of objects, containers and parts behave and how to handle them with this robot (grip, approach, heights, order, what to check). Never a recipe for one task, never positions or coordinates of this scene, never the wording of a task. Add an entry, rewrite one of the learned entries (keep its id), or delete a learned entry that is not helping. At most {max_ops} edits. Each entry: a title, a one-line use_when (when it applies, in general terms), and a body of a few lines starting with "- ", at most {words} words. Base every edit on the evidence.

Answer with one JSON object only: {{"ops": [{{"op": "add", "title": "...", "use_when": "...", "body": "- ...\\n- ..."}}, {{"op": "rewrite", "id": "learned_2", "title": "...", "use_when": "...", "body": "..."}}, {{"op": "delete", "id": "learned_1"}}]}}"""

EDITS_SCHEMA = {"type": "object", "required": ["edits"], "properties": {"edits": {"type": "array", "items": {
    "type": "object", "required": ["op"], "properties": {
        "op": {"type": "string", "enum": ["add", "rewrite", "delete"]}, "id": {"type": "string"},
        "when": {"type": "string"}, "text": {"type": "string"}}}}}}
OPS_SCHEMA = {"type": "object", "required": ["ops"], "properties": {"ops": {"type": "array", "items": {
    "type": "object", "required": ["op"], "properties": {
        "op": {"type": "string", "enum": ["add", "rewrite", "delete"]}, "id": {"type": "string"},
        "title": {"type": "string"}, "use_when": {"type": "string"}, "body": {"type": "string"}}}}}}

_COORDS = re.compile(r"\[\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?|\b[xyz]\s*=\s*-?\d|\b-?0\.\d{2,}\s*m\b", re.I)


# --------------------------------------------------------------------------------------------------------- helpers
def _rate(xs: List[bool]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def _words_cap(s: str, n: int) -> str:
    w = str(s or "").split()
    return " ".join(w[:n])


def _result_line(rec: Dict[str, Any], label: str) -> str:
    s = success(rec, label)
    res = "done" if s else "not done" if s is False else "unknown"
    seen = f"; seen in the cameras afterwards: {_words_cap(rec['judge_reason'], 60)}" if (
        label == "judge" and rec.get("judge_reason")) else ""
    note = f"; their note: {rec['label_note']}" if rec.get("label_note") else ""
    if rec.get("failure_note"):
        note += f"; what the recording shows: {_words_cap(rec['failure_note'], 60)}"
    return f"result: {res}{seen}{note} ({rec.get('time_s', 0):.0f} s)"


def _section(rows: List[Dict[str, Any]], label: str, shown_key: str, limit: int = 20) -> str:
    out = []
    for i, x in enumerate(rows[:limit], 1):
        shown = x.get(shown_key) or []
        extra = f"\nshown: {', '.join(shown)}" if shown and shown_key == "notes_used" else ""
        out.append(f"[{i}] {x.get('digest', '')}\n{_result_line(x, label)}{extra}")
    return "\n\n".join(out) or "(none)"


def _agent_kind(arm: Arm) -> str:
    from spar import SparConfig
    cfg = SparConfig.from_yaml(arm.config)
    return "open" if (cfg.open_agent or {}).get("enabled") else "classic"


def failure_images(rows: List[Dict[str, Any]], k: int, root=None) -> List[str]:
    """Up to k failed episodes as PNG base64 (best effort): the side camera after the episode when it was recorded
    (paths relative to `root`, the experiment's directory), else the agent's last side-camera observation."""
    import numpy as np
    from spar.planning.vlm import encode_png_b64
    out = []
    for x in rows:
        after = (x.get("after_images") or {}).get("side")
        if after and root is not None and os.path.exists(os.path.join(root, after)):
            from PIL import Image
            out.append(encode_png_b64(np.asarray(Image.open(os.path.join(root, after)).convert("RGB"))))
            if len(out) >= k:
                break
            continue
        d = os.path.dirname(x.get("episode_json") or "")
        files = sorted(glob.glob(os.path.join(d, "obs_*_side_*.npz")), key=os.path.getmtime)
        if not files:
            continue
        rgb = np.load(files[-1])["rgb"]
        step = max(1, int(np.ceil(max(rgb.shape[:2]) / 640)))
        out.append(encode_png_b64(np.ascontiguousarray(rgb[::step, ::step])))
        if len(out) >= k:
            break
    return out


def reviewer_ask(exp: Experiment, arm: Arm) -> Ask:
    """The review call goes to the arm's own planner model, with the review settings of the experiment and then of the
    arm over it (e.g. thinking on for the 9B, a higher effort for Claude): the agent improves itself. Point the arm's
    `reviewer` at another model for a teacher variant."""
    from spar_rsi.cell import arm_config
    from spar_real.runner import real_planner
    cfg = arm_config(arm, {**exp.reviewer, **arm.reviewer})
    planner = real_planner(cfg.agent.planner, True)
    return planner._ask


def _stats(items: List[Dict[str, Any]], rows: List[Dict[str, Any]], used_key: str, label: str,
           match: Callable[[Dict[str, Any], Dict[str, Any]], bool]) -> Dict[str, Dict[str, Any]]:
    """Per note/entry: shown (times in the prompt, with a known result), succeeded, and the success rate of the same tasks
    in the rounds before it was written."""
    out = {}
    for it in items:
        used = [success(x, label) for x in rows if it["id"] in (x.get(used_key) or [])]
        used = [u for u in used if u is not None]
        before = [success(x, label) for x in rows if int(x["round"]) < it.get("born", 0) and match(it, x)]
        before = [b for b in before if b is not None]
        out[it["id"]] = {"shown": len(used), "succeeded": sum(used), "rate": _rate(used), "before_rate": _rate(before),
                         "before_n": len(before)}
    return out


def _drop(stats: Dict[str, Any], exp: Experiment) -> bool:
    return (stats["shown"] >= exp.limit("drop_min_uses") and stats["before_rate"] is not None
            and stats["rate"] <= stats["before_rate"] - exp.limit("drop_margin"))


def _call(ask: Ask, system: str, images: List[str], text: str, schema: Dict[str, Any], key: str,
          log: Dict[str, Any]) -> List[Dict[str, Any]]:
    t = time.monotonic()
    try:
        data, usage = ask(system, images, text, schema)
    except Exception as e:  # the update is skipped, the state carries over unchanged
        log["error"] = repr(e)[:300]
        return []
    log["review_s"] = round(time.monotonic() - t, 1)
    log["usage"] = {k: v for k, v in (usage or {}).items() if isinstance(v, (int, float, str))}
    if data is None:
        log["error"] = (usage or {}).get("error", "no answer")
        return []
    log["raw"] = data
    return [e for e in (data.get(key) or []) if isinstance(e, dict)]


# --------------------------------------------------------------------------------------------------------- methods
def update_lessons(exp: Experiment, arm: Arm, st: Dict[str, Any], r: int, rows_all: List[Dict[str, Any]],
                   ask: Ask, kind: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    tasks = {t.id: t for t in exp.tasks}
    match = lambda n, x: when_matches(n.get("when", ""), tasks[x["task"]].instruction)
    notes = [dict(n) for n in st["notes"]]
    stats = _stats(notes, rows_all, "notes_used", exp.label, match)
    dropped = [n["id"] for n in notes if _drop(stats[n["id"]], exp)]
    notes = [n for n in notes if n["id"] not in dropped]
    rows = [x for x in rows_all if int(x["round"]) == r]
    fails = [x for x in rows if success(x, exp.label) is False]
    succ = [x for x in rows if success(x, exp.label)]
    shown = "\n".join(f"- id {n['id']} [when: {n['when']}] {n['text']}  (shown {stats[n['id']]['shown']} times, "
                      f"{stats[n['id']]['succeeded']} succeeded)" for n in notes) or "(none)"
    text = (f"## Your current notes\n{shown}\n\n## What went wrong this round\n{_section(fails, exp.label, 'notes_used')}"
            f"\n\n## What worked this round\n{_section(succ, exp.label, 'notes_used')}")
    system = LESSONS_SYSTEM.format(robot=ROBOT, agent=AGENT_DESC[kind], max_edits=exp.limit("max_edits"),
                                   words=exp.limit("note_words"))
    images = (failure_images(fails, exp.limit("max_review_images"), exp.out_dir)
              if exp.limit("reviewer_images") else [])
    log: Dict[str, Any] = {"dropped_by_rule": dropped, "stats": stats, "n_fail": len(fails), "n_succ": len(succ),
                           "n_images": len(images)}
    applied = []
    edits = _call(ask, system, images, text, EDITS_SCHEMA, "edits", log) if rows else []
    nid = st["next_id"]
    for ed in edits[: exp.limit("max_edits")]:
        op, words = ed.get("op"), exp.limit("note_words")
        if op == "add" and ed.get("text") and ed.get("when"):
            n = {"id": f"n{nid}", "when": str(ed["when"])[:80], "text": _words_cap(ed["text"], words), "born": r + 1}
            nid += 1
            notes.append(n)
            applied.append(("add", n["id"]))
        elif op == "rewrite" and ed.get("text") and any(n["id"] == ed.get("id") for n in notes):
            for n in notes:
                if n["id"] == ed["id"]:
                    n.update(text=_words_cap(ed["text"], words), when=str(ed.get("when") or n["when"])[:80], born=r + 1)
            applied.append(("rewrite", ed["id"]))
        elif op == "delete" and any(n["id"] == ed.get("id") for n in notes):
            notes = [n for n in notes if n["id"] != ed["id"]]
            applied.append(("delete", ed["id"]))
    if len(notes) > exp.limit("max_notes"):  # keep the notes that succeeded most often (new ones count as half)
        notes = sorted(notes, key=lambda n: -(stats.get(n["id"], {}).get("succeeded", 0) + 0.5))[: exp.limit("max_notes")]
    log.update(applied=applied, n_notes=len(notes))
    return dict(st, notes=notes, next_id=nid), log


def update_knowledge(exp: Experiment, arm: Arm, st: Dict[str, Any], r: int, rows_all: List[Dict[str, Any]],
                     ask: Ask, kind: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from spar_real.open_real import real_library
    entries = [dict(e) for e in st["entries"]]
    # "the same tasks before it existed" for an entry: the tasks it was later picked for
    picked_tasks = {e["id"]: {x["task"] for x in rows_all if e["id"] in (x.get("entries_used") or [])} for e in entries}
    stats = _stats(entries, rows_all, "entries_used", exp.label, lambda e, x: x["task"] in picked_tasks[e["id"]])
    dropped = [e["id"] for e in entries if _drop(stats[e["id"]], exp)]
    entries = [e for e in entries if e["id"] not in dropped]
    rows = [x for x in rows_all if int(x["round"]) == r]
    fails = [x for x in rows if success(x, exp.label) is False]
    succ = [x for x in rows if success(x, exp.label)]
    learned = "\n\n".join(f"id {e['id']}: [{e['title']}] use_when: {e['use_when']}  (picked {stats[e['id']]['shown']} "
                          f"times, {stats[e['id']]['succeeded']} succeeded)\n{e['body']}" for e in entries) or "(none)"
    hand = "\n".join(f"- {i}: {e.use_when}" for i, e in real_library().items())
    text = (f"## Learned entries\n{learned}\n\n## Hand-written entries\n{hand}\n\n## What went wrong this round\n"
            f"{_section(fails, exp.label, 'entries_used')}\n\n## What worked this round\n"
            f"{_section(succ, exp.label, 'entries_used')}")
    system = KNOWLEDGE_SYSTEM.format(robot=ROBOT, agent=AGENT_DESC[kind], max_ops=exp.limit("max_entry_edits"),
                                     words=exp.limit("entry_words"))
    images = (failure_images(fails, exp.limit("max_review_images"), exp.out_dir)
              if exp.limit("reviewer_images") else [])
    log: Dict[str, Any] = {"dropped_by_rule": dropped, "stats": stats, "n_fail": len(fails), "n_succ": len(succ),
                           "n_images": len(images)}
    ops = _call(ask, system, images, text, OPS_SCHEMA, "ops", log) if rows else []
    instructions = [t.instruction.lower() for t in exp.tasks]
    applied, rejected, nid = [], [], st["next_id"]
    for op in ops[: exp.limit("max_entry_edits")]:
        kind_ = op.get("op")
        if kind_ in ("add", "rewrite"):
            e = {"title": _words_cap(op.get("title"), 12), "use_when": _words_cap(op.get("use_when"), 40),
                 "body": _words_cap(op.get("body"), exp.limit("entry_words")).replace(" - ", "\n- ")}
            blob = " ".join(e.values()).lower()
            why = ("empty" if not (e["title"] and e["use_when"] and e["body"]) else
                   "coordinates" if _COORDS.search(blob) else
                   "task wording" if any(i in blob for i in instructions) else "")
            if why:
                rejected.append({"op": op, "why": why})
                continue
            if kind_ == "add":
                e.update(id=f"{LEARNED_PREFIX}{nid}", born=r + 1)
                nid += 1
                entries.append(e)
                applied.append(("add", e["id"]))
            elif any(x["id"] == op.get("id") for x in entries):
                for x in entries:
                    if x["id"] == op["id"]:
                        x.update(e, born=r + 1)
                applied.append(("rewrite", op["id"]))
        elif kind_ == "delete" and any(x["id"] == op.get("id") for x in entries):
            entries = [x for x in entries if x["id"] != op["id"]]
            applied.append(("delete", op["id"]))
    if len(entries) > exp.limit("max_entries"):
        entries = sorted(entries, key=lambda e: -(stats.get(e["id"], {}).get("succeeded", 0) + 0.5))[
            : exp.limit("max_entries")]
    log.update(applied=applied, rejected=rejected, n_entries=len(entries))
    return dict(st, entries=entries, next_id=nid), log


def update_memory(exp: Experiment, arm: Arm, st: Dict[str, Any], r: int,
                  rows_all: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Keep the latest success of every instruction learned from (its plan without positions)."""
    mem = {m["instruction"]: m for m in st["memory"]}
    added = []
    for x in sorted((x for x in rows_all if int(x["round"]) == r), key=lambda x: x.get("ts", "")):
        if success(x, exp.label) and x.get("memory_plan"):
            mem[x["instruction"]] = {"instruction": x["instruction"], "task": x["task"], "round": r,
                                     "plan": x["memory_plan"]}
            added.append(x["task"])
    return dict(st, memory=list(mem.values())), {"added": added, "n_memory": len(mem)}


# ------------------------------------------------------------------------------------------------------------ entry
def evolve_arm(exp: Experiment, paths: Paths, arm_id: str, r: int, ask: Optional[Ask] = None,
               force: bool = False) -> Dict[str, Any]:
    """Write state_r<r+1> of the arm from state_r<r> and its round-r episodes of the tasks it learns from."""
    arm = exp.arm(arm_id)
    exp = dataclasses.replace(exp, label=arm.label or exp.label)  # what this arm's updates learn from
    out = paths.state(arm_id, r + 1)
    if out.exists() and not force:
        return json.loads(paths.evolve_log(arm_id, r).read_text()) if paths.evolve_log(arm_id, r).exists() else {}
    st = load_state(paths, arm_id, r, arm.method)
    learn = {t.id for t in exp.tasks if t.split == "evolve"}
    rows_all = [x for x in load_results(paths) if x["arm"] == arm_id and x["task"] in learn and int(x["round"]) <= r]
    t0 = time.monotonic()
    log: Dict[str, Any] = {"arm": arm_id, "method": arm.method, "after_round": r, "label": exp.label,
                           "n_episodes": sum(1 for x in rows_all if int(x["round"]) == r)}
    if arm.method == "lessons":
        st, extra = update_lessons(exp, arm, st, r, rows_all, ask or reviewer_ask(exp, arm), _agent_kind(arm))
    elif arm.method == "knowledge":
        st, extra = update_knowledge(exp, arm, st, r, rows_all, ask or reviewer_ask(exp, arm), _agent_kind(arm))
    elif arm.method == "memory":
        st, extra = update_memory(exp, arm, st, r, rows_all)
    else:
        extra = {}
    log.update(extra, wall_s=round(time.monotonic() - t0, 1), ts=time.strftime("%Y-%m-%dT%H:%M:%S"))
    save_state(paths, arm_id, r + 1, st)
    paths.evolve_log(arm_id, r).write_text(json.dumps(log, indent=1, default=str))
    return log
