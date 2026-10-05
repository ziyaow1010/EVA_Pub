"""Target localisation: from an object query to a 2D mask in a camera image.

The method uses `PromptLocator`: the planner (or an annotation file) supplies a point or a box per target, and
the mask is the class-agnostic above-support depth region it selects. Benchmarks may inject other locators
(e.g. an oracle) for ablations; the agent only depends on the `TargetLocator` protocol.
"""
from __future__ import annotations

from typing import Dict, Optional, Protocol, Tuple

import numpy as np

from spar.perception.scene import box_depth_components, point_depth_component
from spar.types import ObjectQuery, Observation


class TargetLocator(Protocol):
    source: str

    def locate(self, slot: str, query: ObjectQuery, obs: Observation, camera: str = "side"
               ) -> Tuple[Optional[np.ndarray], Dict]: ...


class PromptLocator:
    """Masks from 2D prompts: {slot: point [u, v]} plus optional {f"{slot}_bbox": [u0, v0, u1, v1]}.

    Boxes are used for containers / support regions, whose walls and interior are separate depth regions.
    Prompts are mutable: the agent updates them after a self-check correction or when re-seeding a retry.
    """

    source = "prompt_depth_component"

    def __init__(self, prompts: Dict[str, list], joined_container_fallback: bool = False):
        self.prompts = dict(prompts)
        self.joined_container_fallback = joined_container_fallback  # see box_depth_components

    def locate(self, slot, query, obs, camera="side"):
        if self.prompts.get(f"{slot}_bbox"):
            return box_depth_components(obs, self.prompts[f"{slot}_bbox"],
                                        joined_fallback=self.joined_container_fallback)
        if self.prompts.get(slot) is None:
            return None, {"error": f"no prompt for {slot}"}
        return point_depth_component(obs, self.prompts[slot], camera_id=camera)

    def set_point(self, slot: str, uv) -> None:
        self.prompts[slot] = [float(uv[0]), float(uv[1])]
        self.prompts.pop(f"{slot}_bbox", None)  # a new point supersedes an old box


def prompts_from_plan(plan, pick_id: str, place_id: str) -> Optional[Dict[str, list]]:
    byid = {o.object_id: o for o in plan.object_queries}
    pk, pl = byid.get(pick_id), byid.get(place_id)
    if not (pk and pl and pk.point_hint_px and pl.point_hint_px):
        return None
    out = {"pick": list(pk.point_hint_px), "place": list(pl.point_hint_px)}
    if pl.bbox_hint_px:
        out["place_bbox"] = list(pl.bbox_hint_px)
    return out
