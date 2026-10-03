"""Method-side verification from sensor observations only (the evaluator decides official success)."""
from __future__ import annotations

from robot_agent.schemas import ExecutionResult, ExecutionStatus, GroundingStatus, VerificationResult


def verify_pick_place(grounder, pick_req, place_region, obs_after, result: ExecutionResult) -> VerificationResult:
    checks = {"execution_status": result.status.value, "error": result.terminal_error_code.value}
    if result.status != ExecutionStatus.SUCCEEDED:
        return VerificationResult(False, checks, "execution did not succeed")
    g = grounder.ground(pick_req, obs_after)
    checks["regrounding_status"] = g.status.value
    if g.status in (GroundingStatus.NOT_FOUND, GroundingStatus.OCCLUDED, GroundingStatus.INSUFFICIENT_DEPTH) \
            or g.region is None:
        # not visible after placement (e.g. hidden by the container wall): inconclusive, not a failure
        return VerificationResult(None, checks, "object not visible after placement; unverified")
    s = g.region["points_base_summary"]
    cx = (s["min"][0] + s["max"][0]) / 2
    cy = (s["min"][1] + s["max"][1]) / 2
    (x0, y0), (x1, y1) = place_region["aabb_xy_m"]
    inside = x0 <= cx <= x1 and y0 <= cy <= y1
    checks.update({"object_center_xy_m": [cx, cy], "inside_container_aabb": inside})
    return VerificationResult(inside, checks, "object centre inside container footprint" if inside else
                              "object centre outside container footprint")
