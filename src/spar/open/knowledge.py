"""Manipulation knowledge library for the open agent.

General know-how, one markdown file per topic in `knowledge/` (front matter: title, use_when). The agent never sees
the whole library: a triage call picks the entries that fit the task and only those are put into the planning prompt;
the agent can ask for more later, by id. Entries describe how manipulation works, never what a benchmark expects.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List

LIB_DIR = Path(__file__).parent / "knowledge"


@dataclass(frozen=True)
class Entry:
    id: str
    title: str
    use_when: str
    body: str


def _parse(path: Path) -> Entry:
    text = path.read_text()
    _, head, body = text.split("---", 2)
    meta = dict(line.split(":", 1) for line in head.strip().splitlines())
    return Entry(path.stem, meta["title"].strip(), meta["use_when"].strip(), body.strip())


@lru_cache(maxsize=1)
def load_library() -> Dict[str, Entry]:
    return {p.stem: _parse(p) for p in sorted(LIB_DIR.glob("*.md"))}


def catalog(ids: Iterable[str] = ()) -> str:
    """One line per entry (id: when it applies); all entries when `ids` is empty."""
    lib = load_library()
    return "\n".join(f"- {e.id}: {e.use_when}" for e in lib.values() if not ids or e.id in set(ids))


def render(ids: Iterable[str]) -> str:
    lib = load_library()
    return "\n\n".join(f"[{lib[i].title}]\n{lib[i].body}" for i in ids if i in lib)


def valid(ids: Iterable[str]) -> List[str]:
    """The ids that exist, in the library's order, without duplicates."""
    want = set(ids)
    return [i for i in load_library() if i in want]
