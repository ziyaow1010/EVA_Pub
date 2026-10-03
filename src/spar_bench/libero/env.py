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

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
# LIBERO calls input() on first import unless a config exists; point it at the repo-local config.
os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(REPO_ROOT, ".libero"))


@dataclass
class LiberoTaskSpec:
    suite: str  # e.g. "libero_object"
    task_id: int
    init_state_id: int
    camera: str = "agentview"
    image_size: int = 256
    settle_steps: int = 10  # standard LIBERO eval waits ~10 steps for objects to settle


class LiberoSim:
    """Holds the LIBERO env and its last raw observation. Harness-side only."""

    def __init__(self, spec: LiberoTaskSpec, with_segmentation: bool):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv, SegmentationRenderEnv

        self.spec = spec
        suite = benchmark.get_benchmark_dict()[spec.suite]()
        task = suite.get_task(spec.task_id)
        self.task_name = task.name
        self.instruction = task.language
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        kwargs = dict(bddl_file_name=bddl, camera_heights=spec.image_size, camera_widths=spec.image_size,
                      camera_names=[spec.camera, "robot0_eye_in_hand"], camera_depths=True)
        if with_segmentation:
            self.env = SegmentationRenderEnv(camera_segmentations="instance", **kwargs)
        else:
            self.env = OffScreenRenderEnv(**kwargs)
        self.init_states = suite.get_task_init_states(spec.task_id)
        self.raw_obs: Dict[str, np.ndarray] = {}
        self.steps = 0

    def reset(self, seed: int):
        self.env.seed(seed)
        self.env.reset()
        self.raw_obs = self.env.set_init_state(self.init_states[self.spec.init_state_id])
        self.steps = 0
        for _ in range(self.spec.settle_steps):
            self.step(LIBERO_DUMMY_ACTION)

    def step(self, action):
        self.raw_obs, _, _, _ = self.env.step(np.asarray(action, dtype=float))
        self.steps += 1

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
        return bool(self._s.env.check_success())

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
