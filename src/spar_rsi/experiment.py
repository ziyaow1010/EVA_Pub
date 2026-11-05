"""The experiment file: tasks, arms, rounds; where results and states are written; the order of the episodes."""
from __future__ import annotations

import json
import random
import threading
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

METHODS = ("none", "lessons", "knowledge", "memory")
SPLITS = ("evolve", "heldout")
LABELS = ("human", "judge", "self")

# limits of the updates (the lessons values are those of the coevo 10-14 rule)
DEFAULT_LIMITS: Dict[str, Any] = {
    "max_edits": 5,             # lessons: edits per round
    "max_notes": 15,            # lessons: notes kept
    "note_words": 45,           # lessons: words per note
    "drop_min_uses": 6,         # lessons/knowledge: a note or entry shown this often ...
    "drop_margin": 0.25,        # ... whose success rate is this far below the same tasks before it existed is dropped
    "max_entry_edits": 3,       # knowledge: edits per round
    "max_entries": 10,          # knowledge: learned entries kept
    "entry_words": 120,         # knowledge: words per entry body
    "memory_min_overlap": 0.5,  # memory: word overlap (Jaccard) of instructions for a past success to be shown
    "reviewer_images": True,    # attach the last side image of failed episodes to the review (needs a VLM reviewer)
    "max_review_images": 4,
}


class ExperimentError(ValueError):
    pass


@dataclass
class Task:
    id: str
    instruction: str
    split: str = "evolve"  # evolve: the arms learn from it | heldout: never reviewed, measures transfer
    setup: str = ""        # what the person puts on the table before each episode


@dataclass
class Arm:
    id: str
    config: str                 # SPAR experiment config (configs/experiments/...)
    method: str = "none"        # none | lessons | knowledge | memory
    planner: Dict[str, Any] = field(default_factory=dict)  # overrides of agent.planner (e.g. another served model)
    one_pass: bool = False      # spar-real run --one-pass (the pick-and-place one-pass agent)
    label: Optional[str] = None  # overrides the experiment's label for this arm's updates (e.g. a "self" ablation)
    reviewer: Dict[str, Any] = field(default_factory=dict)  # this arm's review settings, over the experiment's
    rounds: Any = None  # the rounds the arm runs in (default: all), e.g. [0, 3], or "full" (the experiment's full rounds)
    control: Optional[str] = None  # the "none" arm it is compared with (default: the one with the same config+planner)

    def runs_in(self, r: int) -> bool:
        return self.rounds is None or r in self.rounds


@dataclass
class Experiment:
    name: str
    out_dir: str
    tasks: List[Task]
    arms: List[Arm]
    rounds: int = 4             # round 0 runs every arm with an empty state
    trials_per_task: int = 1
    # Small rounds, more of them: a round runs this many of the tasks learned from (in turn, so each comes back every
    # few rounds), except the full rounds, which run every task, the held-out ones too. None: every round is full.
    tasks_per_round: Optional[int] = None
    full_rounds: Optional[List[int]] = None  # default with tasks_per_round: the last round
    review_before_update: bool = True  # spar-rsi web: the person looks the round over before the arms update
    label: str = "human"        # what the updates learn from: the person's verdict, the VLM judge's ("judge"), or the
                                # agent's own claim ("self")
    seed: int = 0
    reviewer: Dict[str, Any] = field(default_factory=dict)  # overrides of agent.planner for the review call
    # the VLM that says from the images before and after an episode whether the task was done (spar_rsi.judge):
    # {config: <SPAR config>, planner: {...}} for one judge of every arm, or {own: true} for each arm's own model
    judge: Dict[str, Any] = field(default_factory=dict)
    record: Dict[str, Any] = field(default_factory=dict)  # spar_rsi.record.DEFAULT_RECORD overrides; enabled: false
    limits: Dict[str, Any] = field(default_factory=dict)
    source_path: str = ""

    def task(self, tid: str) -> Task:
        return next(t for t in self.tasks if t.id == tid)

    def arm(self, aid: str) -> Arm:
        return next(a for a in self.arms if a.id == aid)

    def limit(self, key: str):
        return self.limits.get(key, DEFAULT_LIMITS[key])

    def full(self) -> List[int]:
        """The rounds that run every task."""
        if self.tasks_per_round is None:
            return list(range(self.rounds))
        return sorted(self.full_rounds) if self.full_rounds is not None else [self.rounds - 1]

    def tasks_in(self, r: int) -> List[Task]:
        """The tasks of round r: every task in a full round; otherwise `tasks_per_round` of the tasks learned from,
        taken in turn from a fixed shuffled order, so that each comes back every few rounds."""
        if r in self.full():
            return list(self.tasks)
        learn = [t for t in self.tasks if t.split == "evolve"]
        random.Random(f"{self.seed}-tasks").shuffle(learn)
        k = min(self.tasks_per_round, len(learn))
        start = k * sum(1 for q in range(r) if q not in self.full())
        picked = {learn[(start + i) % len(learn)].id for i in range(k)}
        return [t for t in self.tasks if t.id in picked]

    def control_of(self, aid: str) -> Optional[str]:
        """The arm without updates that `aid` is compared with: its `control`, else the first "none" arm with the same
        config and planner (the same agent and model). None for a "none" arm itself."""
        a = self.arm(aid)
        if a.control:
            return a.control
        if a.method == "none":
            return None
        return next((b.id for b in self.arms if b.method == "none" and b.id != aid and b.config == a.config
                     and b.planner == a.planner), None)

    @classmethod
    def from_yaml(cls, path) -> "Experiment":
        d = yaml.safe_load(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ExperimentError(f"unknown keys in {path}: {sorted(unknown)}")
        d["tasks"] = [_build(Task, t, "tasks") for t in d.get("tasks") or []]
        d["arms"] = [_build(Arm, a, "arms") for a in d.get("arms") or []]
        d["source_path"] = str(path)
        exp = cls(**d)
        exp.validate()
        return exp

    def validate(self):
        if not self.tasks or not self.arms:
            raise ExperimentError("an experiment needs tasks and arms")
        for kind, ids in (("task", [t.id for t in self.tasks]), ("arm", [a.id for a in self.arms])):
            if len(set(ids)) != len(ids):
                raise ExperimentError(f"{kind} ids must be unique: {ids}")
        for t in self.tasks:
            if t.split not in SPLITS:
                raise ExperimentError(f"task {t.id}: split must be one of {SPLITS}")
        if not any(t.split == "evolve" for t in self.tasks):
            raise ExperimentError("at least one task must have split: evolve")
        for a in self.arms:
            if a.method not in METHODS:
                raise ExperimentError(f"arm {a.id}: method must be one of {METHODS}")
            if a.label is not None and a.label not in LABELS:
                raise ExperimentError(f"arm {a.id}: label must be one of {LABELS}")
            if not Path(a.config).exists():
                raise ExperimentError(f"arm {a.id}: config {a.config} not found (paths are relative to the repo root)")
            if a.rounds == "full":
                a.rounds = self.full()
            if a.rounds is not None and (not a.rounds or any(not 0 <= int(r) < self.rounds for r in a.rounds)):
                raise ExperimentError(f"arm {a.id}: rounds must be a non-empty list of rounds 0..{self.rounds - 1}")
            if a.rounds is not None and a.method != "none" and sorted(a.rounds) != list(range(len(a.rounds))):
                raise ExperimentError(f"arm {a.id}: an arm that updates itself runs every round from 0 on")
            if a.control is not None:
                c = next((b for b in self.arms if b.id == a.control), None)
                if c is None or c.method != "none" or c.id == a.id:
                    raise ExperimentError(f"arm {a.id}: control must be another arm with method none")
        if self.label not in LABELS:
            raise ExperimentError(f"label must be one of {LABELS}")
        bad = set(self.judge) - {"config", "planner", "own", "setup_check", "describe_failures"}
        if bad:
            raise ExperimentError(f"unknown judge settings: {sorted(bad)}")
        if self.judge and not self.judge.get("own"):
            if not self.judge.get("config") or not Path(self.judge["config"]).exists():
                raise ExperimentError("judge.config must name a SPAR config (or set judge.own: true)")
        if (self.label == "judge" or any(a.label == "judge" for a in self.arms)) and not self.judge:
            raise ExperimentError("label: judge needs a judge")
        bad = set(self.record) - {"enabled", "fps", "width", "quality", "robot_hz"}
        if bad:
            raise ExperimentError(f"unknown record settings: {sorted(bad)}")
        bad = set(self.limits) - set(DEFAULT_LIMITS)
        if bad:
            raise ExperimentError(f"unknown limits: {sorted(bad)}")
        if self.rounds < 1 or self.trials_per_task < 1:
            raise ExperimentError("rounds and trials_per_task must be >= 1")
        if self.tasks_per_round is not None and self.tasks_per_round < 1:
            raise ExperimentError("tasks_per_round must be >= 1")
        if self.full_rounds is not None and any(not 0 <= int(r) < self.rounds for r in self.full_rounds):
            raise ExperimentError(f"full_rounds must be rounds 0..{self.rounds - 1}")


def _build(cls, d: Dict[str, Any], where: str):
    known = {f.name for f in fields(cls)}
    unknown = set(d) - known
    if unknown:
        raise ExperimentError(f"unknown keys in {where}: {sorted(unknown)}")
    return cls(**d)


# ----------------------------------------------------------------------------------------------------------- files
class Paths:
    """<out_dir>/results.jsonl (one line per labelled episode), arms/<arm>/state_r<R>.json (the state used in round R),
    arms/<arm>/evolve_r<R>.json (the update after round R), episodes/<arm>/r<R>/<timestamp>/ (SPAR's records)."""

    def __init__(self, exp: Experiment):
        self.root = Path(exp.out_dir)

    @property
    def results(self) -> Path:
        return self.root / "results.jsonl"

    def state(self, arm: str, r: int) -> Path:
        return self.root / "arms" / arm / f"state_r{r}.json"

    def evolve_log(self, arm: str, r: int) -> Path:
        return self.root / "arms" / arm / f"evolve_r{r}.json"

    def episodes(self, arm: str, r: int) -> Path:
        return self.root / "episodes" / arm / f"r{r}"

    def recording(self, arm: str, r: int, task: str, trial: int, stamp: str) -> Path:
        return self.root / "recordings" / f"r{r}" / arm / f"{task}_t{trial}_{stamp}"


def key(rec: Dict[str, Any]) -> Tuple[int, str, str, int]:
    return int(rec["round"]), rec["arm"], rec["task"], int(rec["trial"])


def load_results(paths: Paths) -> List[Dict[str, Any]]:
    """Every labelled episode; when an episode was labelled again, the last line wins; a line with void: true takes
    the episode out (it is run again)."""
    out: Dict[Tuple, Dict[str, Any]] = {}
    if paths.results.exists():
        for line in paths.results.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("void"):
                    out.pop(key(r), None)
                else:
                    out[key(r)] = r
    return list(out.values())


_WRITE = threading.Lock()  # the round's thread, the page's corrections and the failure descriptions all append


def append_result(paths: Paths, rec: Dict[str, Any]) -> None:
    paths.results.parent.mkdir(parents=True, exist_ok=True)
    with _WRITE, open(paths.results, "a") as f:
        f.write(json.dumps(rec) + "\n")


def update_result(paths: Paths, k: Tuple, fn) -> Optional[Dict[str, Any]]:
    """Append the episode `k` changed by fn(latest row) -> new row (None: no change). Atomic against other writers."""
    with _WRITE:
        row = next((x for x in load_results(paths) if key(x) == tuple(k)), None)
        if row is None:
            return None
        new = fn(dict(row))
        if new is None:
            return row
        with open(paths.results, "a") as f:
            f.write(json.dumps(new) + "\n")
        return new


def schedule(exp: Experiment, r: int, arms: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """The episodes of round r. Tasks and trials in a shuffled order (fixed by the seed and the round); for each, every
    arm that runs in round r runs back to back from the same set-up, the arm that goes first rotating, so the arms are
    compared on the same scenes at the same time of day."""
    rng = random.Random(f"{exp.seed}-{r}")
    units = [(t.id, k) for t in exp.tasks_in(r) for k in range(exp.trials_per_task)]
    rng.shuffle(units)
    ids = [a.id for a in exp.arms if (arms is None or a.id in arms) and a.runs_in(r)]
    out = []
    for i, (tid, k) in enumerate(units):
        j = i % len(ids)
        for a in ids[j:] + ids[:j]:
            out.append({"round": r, "task": tid, "trial": k, "arm": a})
    return out


def success(rec: Dict[str, Any], label: str) -> Optional[bool]:
    """What the updates learn from: the person's verdict (human); the VLM judge's unless the person corrected it
    (judge); or the agent's own claim (self). None = not given (yet)."""
    if label == "human":
        return rec["human_success"] if "human_success" in rec else rec.get("success")
    if label == "judge":
        return rec["human_success"] if rec.get("human_success") is not None else rec.get("judge_success")
    c = rec.get("claimed_success")
    return None if c is None else bool(c)
