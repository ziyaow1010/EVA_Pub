"""An arm's state between rounds: its notes (lessons), its learned knowledge entries, its remembered successes.

state_r<R>.json is what the arm uses in round R; it is written once, by the update after round R-1, and never edited.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from spar_rsi.experiment import Paths

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "in", "into", "on", "onto", "and", "it", "its", "put", "place", "with", "from",
         "at", "for", "then", "that", "this", "each", "them", "is", "be", "by", "up"}


def empty_state(method: str) -> Dict[str, Any]:
    return {"method": method, "notes": [], "entries": [], "memory": [], "next_id": 1}


def load_state(paths: Paths, arm: str, r: int, method: str) -> Dict[str, Any]:
    p = paths.state(arm, r)
    if p.exists():
        return json.loads(p.read_text())
    if r == 0 or method == "none":  # an arm without updates keeps the empty state
        return empty_state(method)
    raise FileNotFoundError(f"{p}: the update after round {r - 1} has not been made (spar-rsi evolve)")


def save_state(paths: Paths, arm: str, r: int, st: Dict[str, Any]) -> None:
    p = paths.state(arm, r)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, indent=1))


def content_words(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def when_matches(when: str, instruction: str) -> bool:
    """A note's "when" is a comma-separated list of words or phrases from task instructions; "any" matches every
    task. A phrase matches when it occurs in the instruction as whole words."""
    ins = " " + " ".join(_WORD.findall(instruction.lower())) + " "
    for w in when.split(","):
        w = " ".join(_WORD.findall(w.lower()))
        if w == "any" or (w and f" {w} " in ins):
            return True
    return False


def notes_for(notes: List[Dict[str, Any]], instruction: str) -> List[Dict[str, Any]]:
    return [n for n in notes if when_matches(n.get("when", ""), instruction)]


def memory_for(memory: List[Dict[str, Any]], instruction: str, min_overlap: float) -> Optional[Dict[str, Any]]:
    """The remembered success to show: the latest one of the same instruction, else the latest of the instructions with
    the largest word overlap (Jaccard over content words), if at least `min_overlap`."""
    norm = lambda s: " ".join(_WORD.findall(s.lower()))
    same = [m for m in memory if norm(m["instruction"]) == norm(instruction)]
    if same:
        return same[-1]
    q = content_words(instruction)
    best, best_j = None, 0.0
    for m in memory:
        w = content_words(m["instruction"])
        j = len(q & w) / max(1, len(q | w))
        if j >= best_j and j >= min_overlap:
            best, best_j = m, j
    return best
