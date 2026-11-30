"""grasp_fallback add-on: try the other grasp strategy before giving up on a pick.

Why: the planner chooses the grasp strategy (top_down_center or top_down_rim). When that strategy finds no
collision-free or reachable grasp (a bowl next to a plate or another bowl, a mug next to a caddy), SPAR ends the
episode as "unsupported" before the arm moves.

Change: when a grasp grounding with the requested strategy is UNSUPPORTED, the grounder tries the other strategy on
the same observation and uses it if it is feasible. Execution only reads the grounded pose (and the rim offset), so
nothing else changes. Depth only.
"""
from __future__ import annotations

from spar import addons


def install():
    from spar.perception.grounding import GeometricGrounder
    from spar.types import GeometryType, GroundingStatus
    prev = GeometricGrounder.ground

    def ground(self, req, obs):
        res = prev(self, req, obs)
        if req.geometry_type != GeometryType.GRASP_POSE or res.status != GroundingStatus.UNSUPPORTED:
            return res
        extra = req.skill_requirements.extra
        s0 = extra.get("grasp_strategy", "top_down_center")
        alt = "top_down_center" if s0 == "top_down_rim" else "top_down_rim"
        extra["grasp_strategy"] = alt
        try:
            res2 = prev(self, req, obs)
        finally:
            extra["grasp_strategy"] = s0
        tag = f"{s0}->{alt}"
        if res2.status == GroundingStatus.OK:
            res2.evidence_refs["grasp_fallback"] = tag
            res2.quality_features["grasp_fallback"] = 1.0
            return res2
        res.evidence_refs["grasp_fallback"] = tag + " failed: " + str(res2.message)[:200]
        return res

    addons.patch(GeometricGrounder, "ground", ground)
