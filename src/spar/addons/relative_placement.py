"""relative_placement add-on: "put X to the left of / to the right of / in front of / behind Y".

Why: SPAR's pick_place places only 'inside' a container or 'on_top' of a support, so for an instruction that puts
an object next to another the planner has no valid answer and tends to invent a place id such as "left_of_plate";
the plan is then rejected ("skill call references unknown object_id").

Change:
  * plan schema and prompt: placement may also be 'left_of', 'right_of', 'in_front_of' or 'behind' the place
    object (as seen in the image); the place object is then the REFERENCE and the held object is set down on the
    table beside it;
  * a skill call whose place id is unknown but names a relation (from the id, else from the instruction) and an
    existing object is normalised before validation: place = that object (or the plan's reference / place target),
    placement = the relation;
  * grounding: for those placements the place target becomes a table spot next to the reference: reference centre
    + direction x (reference half extent + object half extent + 3 cm), and the first FREE spot near it: candidates
    step outward (+2 cm, up to +6 cm) and sideways (0, +-3, +-6 cm) and the first whose disc (object half extent
    + 1.5 cm) holds fewer than 5 observed points above the table (the held object's own points excluded) is used;
    if none is free, the least blocked one.
Directions follow LIBERO's own region convention (e.g. its bddl "left region" of a plate lies at -y): left = -y,
right = +y, front = +x, behind = -x in the world (= table) frame, rotated into the robot base frame. No simulator
state is read: the reference and object extents come from the depth grounding.
"""
from __future__ import annotations

import numpy as np

from spar import addons

REL = {"left_of": (0.0, -1.0), "right_of": (0.0, 1.0), "in_front_of": (1.0, 0.0), "behind": (-1.0, 0.0)}
PROMPT_ANCHOR = "Give placement: 'inside' a container or 'on_top' of a "
PROMPT_NEW = (
    "Give placement: 'inside' a container, 'on_top' of a support, or - when the instruction puts the object NEXT TO "
    "something ('to the left of', 'to the right of', 'in front of', 'behind') - 'left_of', 'right_of', 'in_front_of' "
    "or 'behind': then place is that reference object and the object is set down on the table beside it (left / right "
    "as seen in the image; in front = nearer the camera). Otherwise 'on_top' of a ")


def _half_extent(region, d_xy):
    """half extent of a grounding region along unit direction d (base frame), from its aabb or point summary"""
    lo = hi = None
    if region:
        if "aabb_xy_m" in region:
            lo, hi = np.asarray(region["aabb_xy_m"][0], float), np.asarray(region["aabb_xy_m"][1], float)
        elif "points_base_summary" in region:
            s = region["points_base_summary"]
            lo, hi = np.asarray(s["min"][:2], float), np.asarray(s["max"][:2], float)
    if lo is None:
        return None
    half = (hi - lo) / 2.0
    return float(abs(d_xy[0]) * half[0] + abs(d_xy[1]) * half[1])


def _free_spot(obs, gq, gp, ref_c, d, base, r_obj, table_z):
    """first free table spot beside the reference (see the module docstring); returns (spot, info)"""
    from spar.geometry import apply_T, backproject
    cam = obs.cameras.get(gq.camera_id) if gq.camera_id else None
    if cam is None or cam.depth_m is None:
        return ref_c + d * base, {"free_check": "no depth"}
    valid = cam.validity_mask if cam.validity_mask is not None else np.isfinite(cam.depth_m)
    pts_c, _ = backproject(cam.depth_m, cam.depth_intrinsics, valid)
    pts = apply_T(cam.T_base_camera, pts_c)
    occ = pts[pts[:, 2] > table_z + 0.012][:, :2]
    s = (gp.region or {}).get("points_base_summary") if gp is not None else None
    if s:  # the held object leaves its place: its own points do not block
        lo, hi = np.asarray(s["min"][:2]) - 0.01, np.asarray(s["max"][:2]) + 0.01
        occ = occ[~np.all((occ >= lo) & (occ <= hi), axis=1)]
    perp = np.array([-d[1], d[0]])
    rad = r_obj + 0.015
    best = None
    for k in range(4):
        for l in (0.0, 0.03, -0.03, 0.06, -0.06):
            c = ref_c + d * (base + 0.02 * k) + perp * l
            n = int((np.linalg.norm(occ - c, axis=1) < rad).sum())
            if best is None or n < best[1]:
                best = (c, n, k, l)
            if n < 5:
                return c, {"free_check": "ok", "step_out_m": 0.02 * k, "side_m": l, "blocking_pts": n}
    return best[0], {"free_check": "none free, least blocked", "step_out_m": 0.02 * best[2], "side_m": best[3],
                     "blocking_pts": best[1]}


def _rel_of(text):
    t = text.lower().replace("_", " ").replace("-", " ")
    if "left" in t:
        return "left_of"
    if "right" in t:
        return "right_of"
    if "front" in t:
        return "in_front_of"
    if "behind" in t or "back of" in t:
        return "behind"
    return None


def install():
    import spar.agent.core as C
    import spar.planning.vlm as V
    from spar.perception.scene import table_place_grounding
    from spar.types import GroundingStatus

    enum = addons.keep(V.PLAN_SCHEMA["properties"]["skill_calls"]["items"]["properties"]["placement"]["enum"])
    for k in REL:
        if k not in enum:
            enum.append(k)
    if PROMPT_ANCHOR not in V.SYSTEM:
        raise RuntimeError("relative_placement: the planner prompt no longer has the placement sentence")
    addons.patch(V, "SYSTEM", V.SYSTEM.replace(PROMPT_ANCHOR, PROMPT_NEW))

    # The prompt alone does not stop a small planner from writing place ids like "right_of_plate": normalise such
    # calls before validation.
    prev_pfj = V.plan_from_json

    def plan_from_json(task_id, instruction, data, width, height, agent_id, model, usage):
        try:
            objs = data.get("objects", []) or []
            ids = [o["object_id"] for o in objs]
            for c in data.get("skill_calls", []) or []:
                pl = str(c.get("place", ""))
                if pl in ids:
                    continue
                rel = _rel_of(pl) or _rel_of(instruction)
                low = pl.lower().replace("_", " ")
                ref = next((i for i in sorted(ids, key=len, reverse=True)
                            if i != c.get("pick") and (i.lower() in pl.lower() or i.lower().replace("_", " ") in low)),
                           None)
                if ref is None:
                    ref = next((o["object_id"] for o in objs if o.get("role") in ("reference", "place_target")
                                and o["object_id"] != c.get("pick")), None)
                if rel and ref:
                    c["place_as_written"] = pl
                    c["place"], c["placement"] = ref, rel
        except Exception:
            pass
        return prev_pfj(task_id, instruction, data, width, height, agent_id, model, usage)

    addons.patch(V, "plan_from_json", plan_from_json)

    prev_call, prev_relocate = C.SparAgent._run_call, C.SparAgent._maybe_relocate

    def _run_call(self, call, *a, **k):
        self._addon_relation = call.placement if call.placement in REL else None
        return prev_call(self, call, *a, **k)

    def _maybe_relocate(self, g, grounder, locator, reqs, obs, att, tr):
        g, obs = prev_relocate(self, g, grounder, locator, reqs, obs, att, tr)
        rel = getattr(self, "_addon_relation", None)
        gp, gq = g.get("pick"), g.get("place")
        if rel is None or gq is None or gq.status != GroundingStatus.OK or not gq.region or "center_xy_m" not in gq.region:
            return g, obs
        Tbw = np.asarray(self.robot.T_base_world(), float)  # world -> base
        d_world = np.array([REL[rel][0], REL[rel][1], 0.0])
        d = (Tbw[:3, :3] @ d_world)[:2]
        d = d / (np.linalg.norm(d) + 1e-9)
        ref_c = np.asarray(gq.region["center_xy_m"], float)
        r_ref = _half_extent(gq.region, d) or 0.06
        r_obj = _half_extent(gp.region if gp is not None else None, d) or 0.04
        table_z = gp.quality_features.get("table_z_m", 0.0) if gp is not None else gq.region.get("rim_z_m", 0.0)
        spot, free = _free_spot(obs, gq, gp, ref_c, d, r_ref + r_obj + 0.03, r_obj, table_z)
        g["place"] = table_place_grounding(spot, table_z, obs)
        att["relative_placement"] = {"placement": rel, "reference_xy": ref_c.tolist(), "spot_xy": spot.tolist(),
                                     "r_ref": r_ref, "r_obj": r_obj, "free": free}
        return g, obs

    addons.patch(C.SparAgent, "_run_call", _run_call)
    addons.patch(C.SparAgent, "_maybe_relocate", _maybe_relocate)
