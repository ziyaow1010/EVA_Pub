"""Give an arm's state to the agent for one episode, without changing the agent's code.

- Notes, a remembered success and (for the pick-and-place agent) learned know-how are put in front of the instruction
  in every planning call. In front of the instruction, not at the end of the system prompt: there, right before the
  JSON schema, it made the Qwen3.5-9B answer with a schema-shaped object (coevo 10-11: 15 of 25 plans unparsable).
- Learned knowledge entries join the open agent's library for the run; its triage call picks them like the others.

Planning calls are recognised by their answer schema (the pick-and-place plan has skill_calls, the open agent's step
has waypoints); triage, measurement and verification calls are left as they are.
"""
from __future__ import annotations

import contextlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

from spar_rsi.state import memory_for, notes_for

PLANNING_KEYS = ("skill_calls", "waypoints")
LEARNED_PREFIX = "learned_"


def is_planning_call(schema: Optional[Dict[str, Any]]) -> bool:
    props = (schema or {}).get("properties") or {}
    return any(k in props for k in PLANNING_KEYS)


def render_memory(m: Dict[str, Any]) -> str:
    return (f"An earlier run of a similar task in this robot cell succeeded (task: \"{m['instruction']}\"). "
            f"What you planned then:\n{m['plan']}\n"
            "The scene may be different now: look at the image and decide again.")


def preamble(st: Dict[str, Any], method: str, instruction: str, open_agent: bool,
             min_overlap: float) -> Tuple[str, Dict[str, Any]]:
    """The text put in front of the instruction, and what of the state it shows."""
    used: Dict[str, Any] = {"notes": [], "entries": [], "memory": None}
    parts: List[str] = []
    if method == "lessons":
        ns = notes_for(st.get("notes", []), instruction)
        if ns:
            parts.append("Lessons from your earlier attempts in this robot cell:\n"
                         + "\n".join(f"- {n['text']}" for n in ns))
            used["notes"] = [n["id"] for n in ns]
    elif method == "memory":
        m = memory_for(st.get("memory", []), instruction, min_overlap)
        if m:
            parts.append(render_memory(m))
            used["memory"] = m["instruction"]
    elif method == "knowledge" and not open_agent and st.get("entries"):
        # the pick-and-place agent has no library: show every learned entry
        parts.append("Know-how for this robot cell, learned from earlier runs:\n" + "\n\n".join(
            f"[{e['title']}] (applies when: {e['use_when']})\n{e['body']}" for e in st["entries"]))
        used["entries"] = [e["id"] for e in st["entries"]]
    return "\n\n".join(parts), used


def wrap_planner(planner, text: str):
    """Put `text` in front of the user message of every planning call of this planner instance."""
    if not text:
        return planner
    ask = planner._ask

    def _ask(system, images_b64, user, schema):
        if is_planning_call(schema):
            user = text + "\n\n" + user
        return ask(system, images_b64, user, schema)

    planner._ask = _ask
    planner.rsi_preamble = text
    return planner


@contextlib.contextmanager
def applied(st: Dict[str, Any], method: str, instruction: str, open_agent: bool,
            min_overlap: float = 0.5) -> Iterator[Dict[str, Any]]:
    """For the length of one episode: the planner that spar_real.runner builds is wrapped, and (knowledge, open agent)
    the library holds the learned entries. Yields what of the state was shown."""
    import spar_real.open_real as open_real
    import spar_real.runner as runner

    text, used = preamble(st, method, instruction, open_agent, min_overlap)
    saved = [(runner, "real_planner", runner.real_planner)]
    base_planner = runner.real_planner
    runner.real_planner = lambda pc, fast=True: wrap_planner(base_planner(pc, fast), text)
    if method == "knowledge" and open_agent and st.get("entries"):
        from spar.open.knowledge import Entry
        base_lib = open_real.real_library
        entries = [Entry(e["id"], e["title"], e["use_when"], e["body"]) for e in st["entries"]]

        def library():
            lib = dict(base_lib())
            for e in entries:
                lib[e.id] = e
            return lib

        saved.append((open_real, "real_library", open_real.real_library))
        open_real.real_library = library
    try:
        yield used
    finally:
        for mod, name, f in saved:
            setattr(mod, name, f)


def entries_picked(rec: Dict[str, Any]) -> List[str]:
    """The learned entries the open agent had in its prompt (picked by triage or asked for)."""
    return [k for k in (rec.get("knowledge") or []) if str(k).startswith(LEARNED_PREFIX)]
