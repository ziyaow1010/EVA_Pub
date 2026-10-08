"""LIBERO environment construction for benchmarking SPAR (official LIBERO wrappers, robosuite 1.4).

`make_libero_environment` returns four handles with deliberately separated access:
- LiberoSim             : simulator wrapper (harness only)
- LiberoBackend         : method-facing robot (spar.backends.libero)
- LiberoEvaluatorPort   : LIBERO's BDDL success predicate (evaluator only)
- LiberoOracleSegmenter : ORACLE ablation only (simulator instance masks matched by object name)
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from spar.backends.libero import LIBERO_DUMMY_ACTION, LiberoBackend
from spar.config import REPO_ROOT, resolve_path

# LIBERO calls input() on first import unless a config exists; point it at the repo-local config.
os.environ.setdefault("LIBERO_CONFIG_PATH", str(REPO_ROOT / ".libero"))


@dataclass
class LiberoTaskSpec:
    suite: str  # e.g. "libero_object"
    task_id: int
    init_state_id: int
    camera: str = "agentview"
    image_size: int = 256
    settle_steps: int = 10  # standard LIBERO eval waits ~10 steps for objects to settle
    # Custom suite (e.g. LIBERO-PRO perturbations): directories of .bddl files and matching .pruned_init files.
    # Tasks are the bddl files in sorted order; `suite` is then only a label.
    bddl_dir: Optional[str] = None
    init_dir: Optional[str] = None
    max_steps: Optional[int] = None  # control-step budget after settling (standard LIBERO-Object eval: 280)
    # Name in LIBERO's benchmark registry when it differs from the label `suite` (LIBERO-plus registers its 10,030
    # perturbed tasks under the names of the four original suites).
    benchmark: Optional[str] = None


def _install_optional_stubs() -> None:
    """LIBERO-plus imports ImageMagick (wand) and scikit-image for its sensor-noise perturbation only. Stub them
    when they are not installed so the other perturbation families can be built."""
    import sys
    import types
    try:
        import wand.api  # noqa: F401
        import skimage.filters  # noqa: F401
        return
    except Exception:
        pass
    for name in ("wand", "wand.api", "wand.image", "skimage", "skimage.filters"):
        sys.modules.setdefault(name, types.ModuleType(name))

    class _Lib:
        def __getattr__(self, k):
            return types.SimpleNamespace(argtypes=None)
    sys.modules["wand.api"].library = _Lib()
    sys.modules["wand.image"].Image = type("Image", (), {})
    sys.modules["skimage.filters"].gaussian = lambda *a, **k: None


def clean_instruction(text: str) -> str:
    """LIBERO-plus derives task.language from the task name and leaves perturbation tags in it
    ('... in the basket view 0 0 100 0 0 initstate 11'). The agent gets the task instruction without tags."""
    import re
    # tags are always followed by numbers; ordinary words such as "table" or "light" are left alone
    return re.sub(r"\s+(view|initstate|noise|table|tb|light|add|level)(\s+-?\d+)+(\s+(view|initstate|noise|table|tb|"
                  r"light|add|level)(\s+-?\d+)+)*\s*$", "", text).strip()


class LiberoSim:
    """Holds the LIBERO env and its last raw observation. Harness-side only."""

    def __init__(self, spec: LiberoTaskSpec, with_segmentation: bool):
        _install_optional_stubs()
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv, SegmentationRenderEnv

        self.spec = spec
        if spec.bddl_dir:
            import glob
            import torch
            from libero.libero.envs.bddl_utils import get_problem_info
            files = sorted(glob.glob(str(resolve_path(spec.bddl_dir) / "*.bddl")))
            if not 0 <= spec.task_id < len(files):
                raise IndexError(f"task {spec.task_id} not in custom suite {spec.bddl_dir} ({len(files)} tasks)")
            bddl = files[spec.task_id]
            self.task_name = os.path.splitext(os.path.basename(bddl))[0]
            self.instruction = get_problem_info(bddl)["language_instruction"]
            init_path = str(resolve_path(spec.init_dir or spec.bddl_dir) / (self.task_name + ".pruned_init"))
            self.init_states = torch.load(init_path)
        else:
            suite = benchmark.get_benchmark_dict()[spec.benchmark or spec.suite]()
            task = suite.get_task(spec.task_id)
            self.task_name = task.name
            self.instruction_raw = task.language
            self.instruction = clean_instruction(task.language)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            self.init_states = suite.get_task_init_states(spec.task_id)
        kwargs = dict(bddl_file_name=bddl, camera_heights=spec.image_size, camera_widths=spec.image_size,
                      camera_names=[spec.camera, "robot0_eye_in_hand"], camera_depths=True)
        if with_segmentation:
            self.env = SegmentationRenderEnv(camera_segmentations="instance", **kwargs)
        else:
            self.env = OffScreenRenderEnv(**kwargs)
        self.raw_obs: Dict[str, np.ndarray] = {}
        self.steps = 0
        self.first_success_step: Optional[int] = None  # first control step at which LIBERO's goal predicate held

    def reset(self, seed: int):
        self.env.seed(seed)
        self.env.reset()
        self.raw_obs = self.env.set_init_state(self.init_states[self.spec.init_state_id])
        self.steps = 0
        self.first_success_step = None
        self.max_steps = None
        for _ in range(self.spec.settle_steps):
            self.step(LIBERO_DUMMY_ACTION)
        self.max_steps = None if self.spec.max_steps is None else self.steps + self.spec.max_steps

    def step(self, action):
        self.raw_obs, _, _, _ = self.env.step(np.asarray(action, dtype=float))
        self.steps += 1
        # The standard LIBERO evaluation (OpenVLA, openpi, ...) counts an episode as a success as soon as the goal
        # predicate holds at any control step and stops there. The harness keeps running, so it records the step.
        if self.first_success_step is None and self.env.check_success():
            self.first_success_step = self.steps

    @property
    def sim(self):
        return self.env.sim

    @property
    def control_period_s(self) -> float:
        return 1.0 / self.env.env.control_freq


class LiberoEvaluatorPort:
    """Evaluator-only access: LIBERO's own BDDL goal predicate. Never pass to the method."""

    def __init__(self, shared: LiberoSim):
        self._s = shared

    def success(self) -> bool:
        """The goal predicate on the final state."""
        return bool(self._s.env.check_success())

    def first_success_step(self) -> Optional[int]:
        return self._s.first_success_step

    def task_info(self) -> Dict[str, str]:
        return {"suite": self._s.spec.suite, "task_id": str(self._s.spec.task_id),
                "task_name": self._s.task_name, "init_state_id": str(self._s.spec.init_state_id)}


class LiberoOracleSegmenter:
    """ORACLE ablation: simulator instance masks matched to the query by object name.

    Uses privileged simulator object identities. Results produced with it must be labelled
    `grounding_source=oracle_sim_segmentation` and never reported as the main method.
    """

    source = "oracle_sim_segmentation"

    def __init__(self, shared: LiberoSim):
        self._s = shared

    def instance_names(self) -> List[str]:
        return list(self._s.env.env.model.instances_to_ids.keys())

    def segment(self, query: str, camera: str = "side") -> Tuple[Optional[np.ndarray], Dict[str, object]]:
        cam = self._s.spec.camera if camera == "side" else "robot0_eye_in_hand"
        seg = self._s.raw_obs.get(f"{cam}_segmentation_instance")
        if seg is None:
            return None, {"error": "segmentation not rendered"}
        seg = seg[::-1, :, 0]
        names = self.instance_names()
        q = [w for w in query.lower().replace("-", " ").split() if w not in {"the", "a", "an"}]
        scored = []
        for i, name in enumerate(names):
            toks = name.lower().replace("_", " ").split()
            score = sum(1 for w in q if w in toks)
            if score:
                scored.append((score, i, name))
        if not scored:
            return None, {"error": f"no instance matches '{query}'", "instances": names}
        best = max(s[0] for s in scored)
        hits = [s for s in scored if s[0] == best]
        mask = np.zeros(seg.shape, dtype=bool)
        for _, i, _ in hits:
            mask |= seg == i + 1  # robosuite instance ids are offset by 1 (0 = background)
        return mask, {"matched_instances": [h[2] for h in hits], "ambiguous": len(hits) > 1}


def make_libero_environment(spec: LiberoTaskSpec, with_oracle_segmentation: bool = True):
    shared = LiberoSim(spec, with_segmentation=with_oracle_segmentation)
    oracle = LiberoOracleSegmenter(shared) if with_oracle_segmentation else None
    return shared, LiberoBackend(shared), LiberoEvaluatorPort(shared), oracle


class OracleLocator:
    """ORACLE ablation locator: simulator instance masks matched to the query description by object name.
    Satisfies spar.agent.TargetLocator; results must be labelled as oracle and never reported as the method."""

    source = LiberoOracleSegmenter.source

    def __init__(self, oracle: LiberoOracleSegmenter):
        self.oracle = oracle

    def locate(self, slot, query, obs, camera="side"):
        return self.oracle.segment(query.description, camera)
