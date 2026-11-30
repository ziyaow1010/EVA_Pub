"""Tier 2 add-ons that extend pick-and-place: container centres, compartments, objects standing on other objects,
the reference of a relative placement, drawers (place into, close), the wrist look, the grasp descent and tall
supports.

Every feature uses only the observation (RGB-D + calibration), the instruction and the planner's plan. Directions
follow LIBERO's own region convention, as relative_placement: left = -y, right = +y, front = +x, back = -x in the
world (= table) frame, rotated into the robot base frame.
"""
from __future__ import annotations

import re

import numpy as np

from spar import addons

WORLD_DIR = {"left": (0.0, -1.0), "right": (0.0, 1.0), "front": (1.0, 0.0), "back": (-1.0, 0.0), "rear": (-1.0, 0.0)}
REL = ("left_of", "right_of", "in_front_of", "behind")
_CTX = {"instruction": "", "placement": None}  # the call being executed (set by the _run_call context wrapper)


def _dir_base(robot, word):
    """unit direction (base frame, xy) of a world-frame direction word"""
    Tbw = np.asarray(robot.T_base_world(), float)
    d = (Tbw[:3, :3] @ np.array([WORLD_DIR[word][0], WORLD_DIR[word][1], 0.0]))[:2]
    return d / (np.linalg.norm(d) + 1e-9)


def _half_extent(region, d):
    lo, hi = np.asarray(region["aabb_xy_m"][0], float), np.asarray(region["aabb_xy_m"][1], float)
    half = (hi - lo) / 2.0
    return float(abs(d[0]) * half[0] + abs(d[1]) * half[1])


def _call_context():
    """Remember the call being executed (and its instruction / placement) for the features below. Installed once,
    before the first of them, around SparAgent._run_call."""
    if not addons.once("more_skills.call_context"):
        return
    import spar.agent.core as C
    prev_run = C.SparAgent._run_call

    def _run_call(self, call, *a, **k):
        self._addon_call = call
        _CTX["placement"] = call.placement
        # SparAgent._run_call(call, k, q, plan, obs, prompts, task_id, instruction, tr): instruction is a[6]
        _CTX["instruction"] = str(a[6]) if len(a) > 6 and isinstance(a[6], str) else str(k.get("instruction", ""))
        return prev_run(self, call, *a, **k)

    addons.patch(C.SparAgent, "_run_call", _run_call)


# ------------------------------------------------------------------------------------------------ container_center
def install_container_center():
    """container_center -- the drop point in a bowl seen from the side.
    Why: the middle of a container's visible points is biased toward the far inner wall of a bowl seen from the side
    camera, so a small object can land on the rim, a few cm off.
    Change: when the top band of the container's points is a clean ring of bowl size (radius 3-8 cm, fit residual
    < 1 cm), its fitted circle centre is the drop point (as SPAR's rim grasp fits the rim); otherwise the middle of
    the visible points as before. Depth only."""
    from spar.perception.grounding import GeometricGrounder, fit_circle_xy
    from spar.types import Pose
    prev = GeometricGrounder._support_region

    def _support_region(self, res, pts, table_z):
        res = prev(self, res, pts, table_z)
        rim_z, inner_floor_z = res.region["rim_z_m"], res.region["inner_floor_z_est_m"]
        band = pts[pts[:, 2] > rim_z - max(0.008, 0.2 * (rim_z - inner_floor_z))]
        if len(band) >= 20:
            c2, r2 = fit_circle_xy(band[:, :2])
            fit_res = float(np.median(np.abs(np.linalg.norm(band[:, :2] - c2, axis=1) - r2)))
            res.region.update({"rim_circle_r_m": r2, "rim_circle_residual_m": fit_res})
            if 0.03 <= r2 <= 0.08 and fit_res < 0.01:
                res.region["center_xy_m"] = np.asarray(c2).tolist()
                res.region["center_source"] = "rim_circle"
                res.pose = Pose(position_m=[float(c2[0]), float(c2[1]), rim_z], quaternion_xyzw=[0, 0, 0, 1.0])
        return res

    addons.patch(GeometricGrounder, "_support_region", _support_region)


# ------------------------------------------------------------------------------------------------ compartments
COMP_RE = re.compile(r"\b(front|back|rear|left|right)\s+(?:compartment|section|slot|bin|pocket)")


def install_compartments():
    """compartments -- "place it in the <front|back|left|right> compartment of the caddy".
    Why: SPAR's 'inside' placement drops the object at the centre of the container's visible footprint; for a desk
    caddy that is the divider between its compartments.
    Change: when the instruction names a compartment by direction and the placement is not a relative one, the
    place point moves from the container's centre along that direction by max(h - 5 cm, h / 2), h = the
    container's measured half extent along the direction (the end compartment of a long organiser; half-way to the
    wall of a short one). The place region's box shrinks to +-4 cm around the new point (verification). Two more
    parts: the held object is turned so that its long side runs along the container's long axis (slot alignment),
    and it is lowered into the compartment before release (see _compartment_release). Depth + instruction only."""
    _call_context()
    import spar.agent.core as C
    from spar.types import GroundingStatus
    prev_reloc = C.SparAgent._maybe_relocate

    def _maybe_relocate(self, g, grounder, locator, reqs, obs, att, tr):
        g, obs = prev_reloc(self, g, grounder, locator, reqs, obs, att, tr)
        try:
            m = COMP_RE.search(str(tr.get("instruction", "")).lower())
            call = getattr(self, "_addon_call", None)
            gq = g.get("place")
            if not m or call is None or call.placement in REL or gq is None or gq.status != GroundingStatus.OK \
                    or not gq.region or "aabb_xy_m" not in gq.region or "center_xy_m" not in gq.region:
                return g, obs
            d = _dir_base(self.robot, m.group(1))
            c = np.asarray(gq.region["center_xy_m"], float)
            h = _half_extent(gq.region, d)
            off = max(h - 0.05, h / 2.0)  # 5 cm from the end leaves room for a book in an end compartment
            new = c + d * off
            lo, hi = np.asarray(gq.region["aabb_xy_m"][0], float), np.asarray(gq.region["aabb_xy_m"][1], float)
            major = np.array([1.0, 0.0]) if (hi - lo)[0] >= (hi - lo)[1] else np.array([0.0, 1.0])
            gq.region["align_axis_xy"] = major.tolist()  # read by the compile patch below
            gq.region["container_center_xy_m"] = c.tolist()
            gq.region["center_xy_m"] = new.tolist()
            gq.region["aabb_xy_m"] = [(new - 0.04).tolist(), (new + 0.04).tolist()]
            if gq.pose is not None:
                gq.pose.position_m = [float(new[0]), float(new[1]), float(gq.pose.position_m[2])]
            att["compartment"] = {"word": m.group(1), "dir": d.round(3).tolist(), "half_extent_m": round(h, 4),
                                  "offset_m": round(off, 4), "center_xy": new.round(4).tolist()}
            att["compartment"]["release"] = _compartment_release(self, g, locator, obs, new, major)
        except Exception as e:  # never break the episode on an add-on error
            att["compartment_error"] = repr(e)
        return g, obs

    addons.patch(C.SparAgent, "_maybe_relocate", _maybe_relocate)
    _install_slot_align()


def _compartment_release(agent, g, locator, obs, center, major):
    """Lower the held object into the compartment before letting go. SPAR releases with the object's bottom just
    above the container's highest rim (a caddy's tall back wall), so a book falls into a low front compartment and
    tips over. Now the TCP goes down until the object's bottom is 1 cm above the highest container point under the
    object's footprint at the target (its long side along the container's long axis), but not so low that the
    opening fingers (+-5.5 cm along the closing axis) would hit a wall: fingers 2.5 cm above the highest point
    there. Stored as place.region['release_tcp_z']; the compile patch applies it. Depth only."""
    from spar.geometry import apply_T, quat_xyzw_to_R
    from spar.perception.scene import backproject_mask
    gp, gq = g["pick"], g["place"]
    below = float((gp.region or {}).get("object_bottom_below_tcp_m", 0.0))
    qf = gp.quality_features or {}
    mask = locator.locate("place", agent.queries["place"], obs)[0]
    if mask is None or gp.pose is None:
        return {"skipped": "no mask / pick pose"}
    cam = obs.cameras["side"]
    pts = apply_T(cam.T_base_camera, backproject_mask(cam, mask))
    major = np.asarray(major, float)
    long_ax = major  # aligned by the compile patch (long side along the major axis)
    if not qf.get("major_extent_m", 0.0) >= 1.5 * max(qf.get("minor_extent_m", 1.0), 1e-3):
        R = quat_xyzw_to_R(gp.pose.quaternion_xyzw)
        c_ = R[:2, 1] / (np.linalg.norm(R[:2, 1]) + 1e-9)
        long_ax = np.array([-c_[1], c_[0]])
    close_ax = np.array([-long_ax[1], long_ax[0]])
    rel = pts[:, :2] - np.asarray(center, float)
    a, b = rel @ long_ax, rel @ close_ax
    half_l = max(0.5 * qf.get("major_extent_m", 0.0), 0.04) + 0.01
    half_c = max(0.5 * qf.get("minor_extent_m", 0.0), 0.01) + 0.01
    foot = (np.abs(a) <= half_l) & (np.abs(b) <= half_c)
    fing = (np.abs(b) <= 0.055) & (np.abs(a) <= 0.015)
    z_foot = float(np.percentile(pts[foot, 2], 98)) if foot.sum() >= 5 else \
        float(gq.region.get("inner_floor_z_est_m", gq.region["rim_z_m"]))
    z_fing = float(np.percentile(pts[fing, 2], 98)) if fing.sum() >= 5 else z_foot
    tcp = max(z_foot + 0.01 + below, z_fing + 0.025)
    gq.region["release_tcp_z"] = tcp
    return {"z_under_object": round(z_foot, 4), "z_under_fingers": round(z_fing, 4), "release_tcp_z": round(tcp, 4),
            "bottom_below_tcp": round(below, 4)}


def _install_slot_align():
    """Part of compartments: apply the lower release height, and turn an elongated held object (major / minor extent
    > 1.5, centre grasp) about the vertical so that the gripper's closing axis (= the object's narrow side) is
    perpendicular to the container's long axis (from its measured footprint); rotation <= 90 deg, during transport.
    SPAR otherwise releases with the grasp orientation, so a book carried across a narrow compartment lands across
    its divider."""
    from scipy.spatial.transform import Rotation
    from spar.geometry import R_to_quat_xyzw, quat_xyzw_to_R
    from spar.skills.pick_place import PickPlaceSkill
    prev = PickPlaceSkill.compile

    def compile(self, groundings, params, workspace):
        cmd = prev(self, groundings, params, workspace)
        try:
            place, pick = groundings["place"], groundings["pick"]
            zr = (place.region or {}).get("release_tcp_z")  # the deeper release (_compartment_release)
            if zr is not None and cmd.key_poses["place"].position_m[2] > zr:
                p_ = cmd.key_poses["place"].position_m
                z_pick = float(cmd.key_poses["pick"].position_m[2])
                t_old = max(z_pick, float(p_[2])) + float(cmd.parameters["transport_clearance_m"])
                cmd.parameters["release_z_was_m"] = round(float(p_[2]), 4)
                cmd.key_poses["place"].position_m = [float(p_[0]), float(p_[1]), float(zr)]
                cmd.parameters["transport_clearance_m"] = t_old - max(z_pick, float(zr))  # same carry height
            ax = (place.region or {}).get("align_axis_xy")
            qf = pick.quality_features or {}
            if ax is None or (pick.region or {}).get("grasp_offset_xy_m") is not None:
                return cmd
            if qf.get("major_extent_m", 0.0) < 1.5 * max(qf.get("minor_extent_m", 1.0), 1e-3):
                return cmd
            pose = cmd.key_poses["place"]
            R = quat_xyzw_to_R(pose.quaternion_xyzw)
            close = R[:2, 1] / (np.linalg.norm(R[:2, 1]) + 1e-9)
            long_side = np.array([-close[1], close[0]])
            ax = np.asarray(ax, float)
            th = float(np.arctan2(long_side[0] * ax[1] - long_side[1] * ax[0], long_side @ ax))
            if th > np.pi / 2:
                th -= np.pi
            elif th < -np.pi / 2:
                th += np.pi
            Rz = Rotation.from_euler("z", th).as_matrix()
            pose.quaternion_xyzw = R_to_quat_xyzw(Rz @ R).tolist()
            cmd.parameters["release_yaw_deg"] = round(float(np.rad2deg(th)), 1)
        except Exception as e:
            cmd.parameters["align_error"] = repr(e)
        return cmd

    addons.patch(PickPlaceSkill, "compile", compile)


# ------------------------------------------------------------------------------------------------ elevated objects
def install_elevated_regrow():
    """elevated_object_grasp -- an object standing on another object (a bowl on top of a microwave).
    Why: SPAR segments the pick object as the depth region above the TABLE containing the planner's point, cut along
    depth discontinuities. On top of another object that region can be only the far inner wall of a bowl; the near
    wall and rim become 'obstacles', so every centre and rim grasp candidate collides.
    Change: when a grasp grounding is UNSUPPORTED and the object's local support (the ring height SPAR measures
    around the mask) is > 3 cm above the table, the mask is regrown as every pixel above that LOCAL support (+6 mm)
    connected to the original mask, within 12 cm of it, and the grasp is grounded again. Depth only."""
    _call_context()
    from scipy import ndimage
    from spar.geometry import resample_mask
    from spar.perception.grounding import GeometricGrounder
    from spar.perception.scene import _base_points_image, estimate_table_z
    from spar.types import GeometryType, GroundingStatus
    prev = GeometricGrounder.ground

    def ground(self, req, obs):
        res = prev(self, req, obs)
        if req.geometry_type != GeometryType.GRASP_POSE or res.status != GroundingStatus.UNSUPPORTED:
            return res
        try:
            lz = res.quality_features.get("table_z_m")
            cam = obs.cameras.get(res.camera_id) if res.camera_id else None
            if lz is None or cam is None or "side" not in obs.cameras:
                return res
            gz = estimate_table_z(obs)
            if lz < gz + 0.03:
                return res
            mask_rgb, info = self.segment(req, res.camera_id, obs)
            if mask_rgb is None or mask_rgb.shape != cam.depth_m.shape:
                return res
            mask_d = resample_mask(mask_rgb, cam.rgb_intrinsics, cam.depth_intrinsics)
            pb = _base_points_image(cam)
            z = np.nan_to_num(pb[..., 2], nan=-1.0)
            above = z > lz + 0.006
            lab = ndimage.label(above)[0]
            ids = np.unique(lab[mask_d & (lab > 0)])
            if len(ids) == 0:
                return res
            c0 = np.nanmedian(pb[mask_d][:, :2], axis=0)
            dxy = np.linalg.norm(np.nan_to_num(pb[..., :2], nan=1e3) - c0, axis=-1)
            new = np.isin(lab, ids) & above & (dxy < 0.12)
            if new.sum() < 1.15 * mask_d.sum():
                res.evidence_refs["elevated_regrow"] = f"nothing to add ({int(new.sum())} vs {int(mask_d.sum())} px)"
                return res
            old = self.segment
            self.segment = lambda r, c, o: (new, dict(info, regrow_px=int(new.sum())))
            try:
                res2 = prev(self, req, obs)
            finally:
                self.segment = old
            tag = f"local support {lz:.3f} m vs table {gz:.3f} m: mask {int(mask_d.sum())} -> {int(new.sum())} px"
            if res2.status == GroundingStatus.OK:
                res2.evidence_refs["elevated_regrow"] = tag
                res2.quality_features["elevated_regrow"] = 1.0
                return res2
            res.evidence_refs["elevated_regrow"] = tag + " failed: " + str(res2.message)[:200]
        except Exception as e:
            res.evidence_refs["elevated_regrow_error"] = repr(e)
        return res

    addons.patch(GeometricGrounder, "ground", ground)


# ------------------------------------------------------------------------------------------------ relation reference
REL_PHRASE = re.compile(r"\b(?:to the (left|right) of|in (front) of|(behind)|at the (back) of)\s+(?:the\s+)?([a-z][a-z ]*)")
STOP = {"and", "on", "in", "into", "onto", "then", "with", "at", "from", "to", "of"}


def _ref_head(instruction):
    m = REL_PHRASE.search(instruction.lower())
    if not m:
        return None, None
    word = next(w for w in m.groups()[:4] if w)
    words = []
    for w in m.group(5).split():
        if w in STOP:
            break
        words.append(w)
    rel = {"left": "left_of", "right": "right_of", "front": "in_front_of", "behind": "behind", "back": "behind"}[word]
    return rel, (words[-1] if words else None)


def install_relation_reference():
    """relation_reference -- the reference of a relative placement is the object the instruction names.
    Why: for "put the white bowl to the right of the plate" with the bowl standing on a microwave, a small planner
    can give place = the microwave (placement right_of), so even a good grasp puts the bowl next to the microwave.
    Change: when the instruction says 'to the left / right of X', 'in front of X', 'behind X' and the call's place
    object does not name X's head noun (by object_id, else description) while another object (not the pick) does,
    the place becomes that object and the placement the instruction's relation. With compartments on, a call that
    was turned into a relative placement although the instruction names a compartment and no relation (a place id
    like "right_compartment") goes back to 'inside'. Runs on the finished plan (after relative_placement's id
    normalisation). Instruction + plan text only."""
    _call_context()
    import spar.planning.vlm as V
    prev = V.plan_from_json

    def plan_from_json(task_id, instruction, data, width, height, agent_id, model, usage):
        plan = prev(task_id, instruction, data, width, height, agent_id, model, usage)
        try:
            rel, head = _ref_head(instruction)
            if not (rel and head):
                if addons.enabled("compartments") and COMP_RE.search(instruction.lower()):
                    for c in plan.ordered_skill_calls:
                        if c.placement in REL:
                            c.relation_constraints = list(c.relation_constraints) + [
                                f"addon:compartment: {c.placement} -> inside"]
                            c.placement = "inside"
                return plan
            objs = plan.object_queries

            def names(o, desc=False):
                t = o.object_id.lower().replace("_", " ")
                if desc:
                    t += " " + " ".join(str(o.description).lower().split()[:6])
                return head in t
            byid = {o.object_id: o for o in objs}
            for c in plan.ordered_skill_calls:
                pk, pl = c.semantic_targets.get("pick"), c.semantic_targets.get("place")
                if pl not in byid:
                    continue
                cur = byid[pl]
                if names(cur) or (names(cur, True) and not any(names(o) for o in objs if o.object_id != pk)):
                    if c.placement not in REL:
                        c.placement = rel
                    continue
                alt = [o for o in objs if o.object_id != pk and names(o)] or \
                      [o for o in objs if o.object_id != pk and names(o, True)]
                if alt:
                    c.relation_constraints = list(c.relation_constraints) + [
                        f"addon:relation_reference: place {pl} -> {alt[0].object_id}"]
                    c.semantic_targets["place"], c.placement = alt[0].object_id, rel
        except Exception:
            pass
        return plan

    addons.patch(V, "plan_from_json", plan_from_json)


# ------------------------------------------------------------------------------------------------ drawers
def drawer_cavity_mask(obs, box, max_wall_m=0.10, extra=None):
    """Mask of an open drawer's interior (floor + walls) inside a box prompt, from depth only: the lowest horizontal
    level (> 3 cm above the table, >= 10 % of the box's above-table points) that has something higher in the box; the
    floor is its largest connected patch; the walls are the box pixels up to max_wall_m above the floor within 2.5 cm of
    the floor's footprint. Returns (mask, info)."""
    from scipy import ndimage
    from spar.perception.scene import _base_points_image, estimate_table_z
    cam = obs.cameras["side"]
    table_z = estimate_table_z(obs)
    pb = _base_points_image(cam)
    z = pb[..., 2]
    valid = np.isfinite(z)
    zz = np.nan_to_num(z, nan=-1.0)
    H, W = z.shape
    u0, v0, u1, v1 = [int(round(x)) for x in box]
    inbox = np.zeros((H, W), bool)
    inbox[max(v0, 0):min(v1 + 1, H), max(u0, 0):min(u1 + 1, W)] = True
    cand = inbox & valid & (zz > table_z + 0.03)
    info = {"table_z_m": table_z, "box_above_px": int(cand.sum())}
    if cand.sum() < 50:
        return None, dict(info, error="too few above-table points in the box")
    zs = zz[cand]
    edges = np.arange(table_z + 0.03, zs.max() + 0.011, 0.01)
    hist, edges = np.histogram(zs, edges)
    thr = max(40, 0.10 * cand.sum())
    for i in range(len(hist)):
        if hist[i] < thr:
            continue
        sel = (zs >= edges[i]) & (zs < edges[i + 1])
        lev = float(np.median(zs[sel]))
        if (zs > lev + 0.03).sum() < 0.05 * cand.sum():
            continue  # nothing above this level: a top surface, not a cavity floor
        floor = cand & (np.abs(zz - lev) < 0.012)
        lab, n = ndimage.label(floor)
        if n == 0:
            continue
        sizes = ndimage.sum(floor, lab, range(1, n + 1))
        fl = lab == (1 + int(np.argmax(sizes)))
        if fl.sum() < 30:
            continue
        fxy = pb[fl][:, :2]
        lo, hi = np.percentile(fxy, 2, 0) - 0.025, np.percentile(fxy, 98, 0) + 0.025
        xy = np.nan_to_num(pb[..., :2], nan=1e3)
        walls = inbox & valid & (zz >= lev - 0.012) & (zz <= lev + max_wall_m) & \
            np.all((xy >= lo) & (xy <= hi), axis=-1)
        mask = fl | walls
        if extra is not None:
            extra.update(floor=fl, pb=pb, inbox=inbox, valid=valid, level=lev)
        info.update(floor_z_m=lev, floor_px=int(fl.sum()), mask_px=int(mask.sum()),
                    floor_xy_lo=np.percentile(fxy, 2, 0).round(3).tolist(),
                    floor_xy_hi=np.percentile(fxy, 98, 0).round(3).tolist())
        return mask, info
    return None, dict(info, error="no cavity floor level in the box", hist=hist.tolist())


def install_drawer_place():
    """drawer_place -- place INTO an open drawer.
    Why: the place target is located as the union of above-table depth components lying >= 70 % inside the
    planner's box. An open drawer is one depth component with the whole cabinet, which extends far outside the box,
    so the place target is not found (segmentation_error), or the object is released above the cabinet's centre.
    Change: when the instruction mentions a drawer, the placement is 'inside' and the place object's id or
    description says 'drawer' and it has a box, the mask is the drawer's cavity found in the box from depth
    (drawer_cavity_mask: the lowest horizontal level with something higher around it = the drawer floor, plus its
    walls), so the support region's centre is the drawer interior and its rim the wall tops. Falls back to SPAR's
    own mask when no cavity is found. Depth + the planner's box only."""
    _call_context()
    from spar.agent.targets import PromptLocator
    prev = PromptLocator.locate

    def locate(self, slot, query, obs, camera="side"):
        res = prev(self, slot, query, obs, camera)
        try:
            if slot != "place" or camera != "side" or not self.prompts.get("place_bbox"):
                return res
            txt = (str(getattr(query, "object_id", "")) + " " + str(getattr(query, "description", ""))).lower()
            if "drawer" not in txt:
                return res
            if "drawer" not in _CTX["instruction"].lower() or _CTX["placement"] not in (None, "inside"):
                return res  # e.g. "on top of the cabinet" with a cabinet described as "... with an open drawer"
            m, info = drawer_cavity_mask(obs, self.prompts["place_bbox"])
            if m is None:
                return res
            return m, dict(info, component_px=int(m.sum()), drawer_cavity=1)
        except Exception:
            return res

    addons.patch(PromptLocator, "locate", locate)


CLOSE_DOC = {"slots": {"pick": "the open drawer to close: an object entry whose bbox_px tightly covers the open box of "
                                "the drawer that sticks out of the cabinet",
                       "place": "the cabinet the drawer belongs to (an object entry; use the drawer's own id if the "
                                "cabinet is not listed)"},
             "use_when": "the instruction asks to close, shut or push in a drawer: the robot pushes the open drawer "
                         "back into its cabinet with the closed gripper. For 'put X in the drawer and close it' give "
                         "two calls in order: pick_place (X into the drawer), then close_drawer. grasp_strategy, "
                         "approach and placement are ignored for close_drawer."}
CLOSE_WORDS = re.compile(r"\b(close|shut|push in|push back)\b")
CLOSE_AFTER = re.compile(r"\band (close|shut) (it|the drawer|that drawer)\b")


def drawer_geometry(obs, box):
    """Open drawer from depth: its cavity (drawer_cavity_mask), the push direction (towards the side of the floor where a
    wide flat top surface continues -- the cabinet body; the drawer's own front panel / handle and its walls are thin),
    the floor's outer / inner edges along that direction and the push height. Returns (geo dict or None, info)."""
    from spar.perception.grounding import min_area_rect_axes
    extra = {}
    m, info = drawer_cavity_mask(obs, box, extra=extra)
    if m is None:
        return None, info
    fl, pb, lev = extra["floor"], extra["pb"], extra["level"]
    fxy = pb[fl][:, :2]
    axes = min_area_rect_axes(fxy) or (np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    c = (np.percentile(fxy, 2, 0) + np.percentile(fxy, 98, 0)) / 2
    P = pb.reshape(-1, 3)
    P = P[np.isfinite(P).all(1)]
    scores, best = {}, None
    for a in axes:
        for sgn in (1.0, -1.0):
            d = sgn * np.asarray(a, float)
            d = d / (np.linalg.norm(d) + 1e-9)
            perp = np.array([-d[1], d[0]])
            pf, qf = (fxy - c) @ d, (fxy - c) @ perp
            edge = float(np.percentile(pf, 98))
            half_w = float(np.percentile(qf, 98) - np.percentile(qf, 2)) / 2
            pp, qp = (P[:, :2] - c) @ d, (P[:, :2] - c) @ perp
            strip = (pp > edge + 0.03) & (pp < edge + 0.12) & (np.abs(qp) < 0.6 * half_w) & (P[:, 2] > lev + 0.03)
            n_top = 0
            if strip.any():
                zt = float(P[strip, 2].max())
                n_top = int((strip & (np.abs(P[:, 2] - zt) < 0.01)).sum())
            scores[f"{d[0]:+.2f},{d[1]:+.2f}"] = n_top
            if best is None or n_top > best[0]:
                best = (n_top, d, perp, float(np.percentile(pf, 2)), edge, half_w)
    n_top, d, perp, outer, inner, half_w = best
    rim = float(np.nanpercentile(pb[m][:, 2], 95))
    geo = {"center_xy": c, "dir": d, "perp": perp, "outer": outer, "inner": inner, "half_w": half_w, "floor_z": lev,
           "rim_z": rim, "n_top": n_top, "scores": scores, "floor_px": int(fl.sum())}
    return geo, info


def run_close_drawer(agent, call, q, obs, tr):
    """Push the open drawer closed: closed gripper, come down 10 cm outside the drawer's outer floor edge (clear of the
    front panel and handle) with the fingertips 3 cm above the drawer floor, push along the drawer axis until the
    fingertips reach the cabinet face (contact stops the arm earlier when the drawer closes), lift, go home, check from
    depth that the drawer's floor is no longer visible. One more push if it still is."""
    from spar.geometry import grasp_frame, quat_xyzw_to_R, tilted_approach
    from spar.perception.grounding import reach_margin
    robot = agent.robot
    rec = {"skill": "close_drawer", "pick": call.semantic_targets.get("pick"), "place": call.semantic_targets.get("place")}
    tr.setdefault("close_drawer", []).append(rec)
    ids = [call.semantic_targets.get("pick"), call.semantic_targets.get("place")]
    boxes = [q[i].bbox_hint_px for i in dict.fromkeys(ids) if i in q and q[i].bbox_hint_px]
    if not boxes:
        rec["error"] = "no box for the drawer"
        return False, "segmentation_error"
    geo = box = None
    for b in boxes:
        geo, info = drawer_geometry(obs, b)
        rec.setdefault("cavity", []).append({k: v for k, v in info.items() if k != "hist"})
        if geo is not None and geo["n_top"] >= 30:
            box = b
            break
        geo = None
    if geo is None:
        rec["error"] = "no open drawer (cavity + cabinet side) found in the boxes"
        return False, "segmentation_error"
    reach = dict(agent.cfg.robot.reach) or None
    R_nom = quat_xyzw_to_R(agent.cfg.robot.nominal_tool_quat_xyzw)
    floor_px0 = geo["floor_px"]
    for push in range(2):
        c, d, perp = geo["center_xy"], geo["dir"], geo["perp"]
        start = c + d * (geo["outer"] - 0.10)
        end = c + d * (geo["inner"] + 0.005)
        z_push = geo["floor_z"] + 0.05  # TCP; the fingertips ~2 cm lower, 3 cm above the floor
        z_high = max(geo["rim_z"] + 0.08, z_push + 0.10)
        R = None
        for tilt in (0, 15, 30):
            a = tilted_approach(start, np.deg2rad(tilt))
            way = [[start[0], start[1], z_high], [start[0], start[1], z_push], [end[0], end[1], z_push]]
            if min(reach_margin(w, a, reach) for w in way) > 0.01:
                R = grasp_frame(a, perp, R_nom)
                rec["tilt_deg"] = tilt
                break
        g = {k: (np.round(v, 3).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v))
             for k, v in geo.items()}
        rec.setdefault("pushes", []).append({"geometry": g, "start_xy": start.round(3).tolist(),
                                             "end_xy": end.round(3).tolist(), "z_push": round(z_push, 3),
                                             "z_high": round(z_high, 3)})
        pr = rec["pushes"][-1]
        if R is None:
            pr["error"] = "push path out of reach for every tilt"
            return False, "unsupported"

        def T(p, z):
            M = np.eye(4)
            M[:3, :3] = R
            M[:3, 3] = [p[0], p[1], z]
            return M
        used = {"close": robot.actuate_gripper(close=True, steps=6)}
        ok, used["above"] = robot.servo_to(T(start, z_high), 0.03, 0.3, 100, True)
        ok, used["down"] = robot.servo_to(T(start, z_push), 0.015, 0.3, 60, True)
        pr["down_err_m"] = round(float(np.linalg.norm(robot.tcp_T_base()[:3, 3] - [start[0], start[1], z_push])), 3)
        n_seg = max(1, int(np.ceil(np.linalg.norm(end - start) / 0.04)))
        used["push"], prog = 0, []
        for i in range(1, n_seg + 1):
            p = start + (end - start) * i / n_seg
            ok, k = robot.servo_to(T(p, z_push), 0.012, 0.3, 25, True)
            used["push"] += k
            prog.append(round(float((robot.tcp_T_base()[:2, 3] - c) @ d), 3))
            if robot.budget_exhausted():
                pr.update(progress_along_dir=prog, steps=used, error="budget used up while pushing")
                return False, "timeout"
            if len(prog) >= 3 and prog[-1] - prog[-3] < 0.006 and prog[-1] > geo["outer"]:
                break  # stalled against the closed drawer / cabinet
        tcp = robot.tcp_T_base()[:3, 3]
        ok, used["lift"] = robot.servo_to(T(tcp[:2], z_high), 0.03, 0.3, 40, True)
        pr.update(progress_along_dir=prog, steps=used)
        agent._go_home()
        obs2 = robot.observe()
        geo2, info2 = drawer_geometry(obs2, box)
        pr["after"] = {k: v for k, v in info2.items() if k != "hist"}
        if geo2 is None or geo2["floor_px"] < 0.3 * floor_px0:
            rec["closed"] = True
            return True, None
        if robot.budget_exhausted():
            return False, "timeout"
        geo = geo2
    rec["closed"] = False
    return False, "manipulation_pose_error"


def install_close_drawer():
    """close_drawer -- a close_drawer skill: "close the top drawer of the cabinet", "put X in the drawer and close it".
    Why: SPAR's skill library has only pick_place; the planner answers status=unsupported or invents a pick_place
    with the drawer as both pick and place.
    Change: (1) skill library and plan schema get 'close_drawer' (pick = the open drawer, place = its cabinet);
    (2) a plan whose instruction says close / shut a drawer and whose pick_place picks the drawer is turned into
    close_drawer, and 'and close it' with no close call gets one appended; a close_drawer the instruction did not
    ask for is dropped; (3) run_close_drawer executes it from depth only (drawer_geometry + a straight push);
    (4) a plan with a close call after another call runs every call for that episode, and numbered_selection is
    skipped for close calls (and for the episode when the plan starts with one). No simulator state."""
    _call_context()
    import spar.agent.core as C
    import spar.planning.vlm as V
    from spar.addons import numbered_marks as NM
    from spar.types import SkillCall
    addons.keep(V.SKILLS_DOC)["close_drawer"] = CLOSE_DOC
    enum = addons.keep(V.PLAN_SCHEMA["properties"]["skill_calls"]["items"]["properties"]["skill_name"]["enum"])
    if "close_drawer" not in enum:
        enum.append("close_drawer")
    prev_pfj = V.plan_from_json

    def _is_drawer(o):
        return o is not None and "drawer" in (o.object_id + " " + o.description).lower()

    def plan_from_json(task_id, instruction, data, width, height, agent_id, model, usage):
        try:  # a close call may name a cabinet that is not listed
            ids = {o.get("object_id") for o in data.get("objects", []) or []}
            for cc in data.get("skill_calls", []) or []:
                if cc.get("skill_name") == "close_drawer":
                    if cc.get("place") not in ids and cc.get("pick") in ids:
                        cc["place"] = cc["pick"]
                    elif cc.get("pick") not in ids and cc.get("place") in ids:
                        cc["pick"] = cc["place"]
        except Exception:
            pass
        plan = prev_pfj(task_id, instruction, data, width, height, agent_id, model, usage)
        try:
            ins = instruction.lower()
            byid = {o.object_id: o for o in plan.object_queries}
            for c in plan.ordered_skill_calls:
                pk = byid.get(c.semantic_targets.get("pick"))
                if c.skill_name == "close_drawer" or (c.skill_name == "pick_place" and CLOSE_WORDS.search(ins)
                                                      and "drawer" in ins and _is_drawer(pk)):
                    c.relation_constraints = list(c.relation_constraints) + ["addon:close_drawer"]
                    c.skill_name = "pick_place"  # SparAgent.run only lets pick_place through; marked below
                    c.addon_close = True
            if CLOSE_AFTER.search(ins) and "drawer" in ins and plan.ordered_skill_calls \
                    and not any(getattr(c, "addon_close", False) for c in plan.ordered_skill_calls):
                dr = next((o for o in plan.object_queries if _is_drawer(o)), None)
                if dr is not None:
                    nc = SkillCall("pick_place", {"pick": dr.object_id, "place": dr.object_id},
                                   ["addon:close_drawer_appended"])
                    nc.addon_close = True
                    plan.ordered_skill_calls.append(nc)
            if not CLOSE_WORDS.search(ins) and \
                    any(not getattr(c, "addon_close", False) for c in plan.ordered_skill_calls):
                # an unrequested close_drawer after "put the bowl in the drawer": drop it
                plan.ordered_skill_calls[:] = [c for c in plan.ordered_skill_calls
                                               if not getattr(c, "addon_close", False)]
            calls = plan.ordered_skill_calls
            if plan.status != "ok" and any(getattr(c, "addon_close", False) for c in calls) and CLOSE_WORDS.search(ins):
                plan.status = "ok"  # the planner said 'unsupported' but planned the close anyway
            if len(calls) > 1 and any(getattr(c, "addon_close", False) for c in calls[1:]):
                addons.override("multi_step", True)  # this episode only
            if calls and getattr(calls[0], "addon_close", False):
                addons.override("numbered_selection", False)
        except Exception:
            pass
        return plan

    addons.patch(V, "plan_from_json", plan_from_json)
    prev_choose = NM.choose_pick

    def choose_pick(planner, obs, instruction, call, q, tr, hint=None, key="numbered_selection"):
        if getattr(call, "addon_close", False):
            tr[key] = {"status": "skipped for close_drawer"}
            return None
        return prev_choose(planner, obs, instruction, call, q, tr, hint=hint, key=key)

    addons.patch(NM, "choose_pick", choose_pick)
    prev_run, prev_call = C.SparAgent.run, C.SparAgent._run_call

    def run(self, *a, **k):
        with addons.episode_scope():
            return prev_run(self, *a, **k)

    def _run_call(self, call, k, q, plan, obs, prompts, task_id, instruction, tr):
        if getattr(call, "addon_close", False):
            try:
                return run_close_drawer(self, call, q, obs, tr)
            except Exception as e:
                tr["close_drawer_error"] = repr(e)
                return False, "manipulation_pose_error"
        return prev_call(self, call, k, q, plan, obs, prompts, task_id, instruction, tr)

    addons.patch(C.SparAgent, "run", run)
    addons.patch(C.SparAgent, "_run_call", _run_call)


# ------------------------------------------------------------------------------------------------ wrist look
def install_look_fix():
    """look_fix -- two problems after the wrist look (SparAgent._maybe_look).
    (a) A stale pick grounding: when the wrist look gives no usable grasp, SPAR keeps the side-view pick grounding
    from before the look while the place is grounded again after it; the look takes sim time, so the command's
    observation can be older than max_observation_age_s and the executor rejects it ('stale_observation', episode
    over without moving). Change: when, after the look, the kept pick grounding is older than 80 % of the allowed
    age, the pick is grounded again in the current side view; if that fails or moves > 3 cm the arm goes home and
    both targets are grounded again from a fresh observation.
    (b) A wrong support height in the wrist view: the ring of pixels around an upright object seen from above can be
    the container next to it, so the object's bottom is taken to be far too high and it is lowered into a wall.
    Change: if the wrist grounding's support height is > 2 cm above the side view's, the side view's support height
    is used for the object's bottom (release height) and height, and the TCP height is recomputed with SPAR's own
    rule from it."""
    _call_context()
    _install_look_wrapper()


def install_wrist_reject():
    """wrist_reject -- ignore a wrist grounding that saw only a sliver of the object.
    Why: the wrist look can segment only a thin sliver of a mug; the centre grasp then goes to that sliver, off the
    mug's centre, and the mug is set down half off its target.
    Change: a wrist grounding whose footprint is < 50 % of the side grounding's is ignored (the side grasp is kept;
    look_fix re-grounds it if it got too old). Part of the same wrapper as look_fix."""
    _call_context()
    _install_look_wrapper()


def _install_look_wrapper():
    if not addons.once("more_skills.look"):
        return
    import spar.agent.core as C
    from spar.types import GroundingStatus
    prev = C.SparAgent._maybe_look

    def _maybe_look(self, g, grounder, masks, obs, reqs, att, tr, tag):
        gp_side = g.get("pick")
        self._addon_obs_before_look = obs
        g, obs2 = prev(self, g, grounder, masks, obs, reqs, att, tr, tag)
        try:  # wrist_reject: the wrist mask is a sliver of the object
            gp = g.get("pick")
            if addons.enabled("wrist_reject") and gp is not None and gp is not gp_side \
                    and gp_side is not None and gp_side.status == GroundingStatus.OK and gp.region and gp_side.region:
                sw, ss = gp.region.get("points_base_summary"), gp_side.region.get("points_base_summary")
                if sw and ss:
                    ew = max(sw["max"][i] - sw["min"][i] for i in range(2))
                    es = max(ss["max"][i] - ss["min"][i] for i in range(2))
                    if ew < 0.5 * es:
                        g["pick"] = gp_side
                        att["wrist_reject"] = {"wrist_extent_m": round(ew, 4), "side_extent_m": round(es, 4)}
        except Exception as e:
            att["wrist_reject_error"] = repr(e)
        if not addons.enabled("look_fix"):
            return g, obs2
        try:  # (b) wrist grounding with a wrong support height
            gp = g.get("pick")
            if gp is not None and gp is not gp_side and gp_side is not None and gp.status == GroundingStatus.OK \
                    and gp_side.status == GroundingStatus.OK and gp.pose is not None and gp.region:
                tz_s, tz_w = gp_side.quality_features.get("table_z_m"), gp.quality_features.get("table_z_m")
                if tz_s is not None and tz_w is not None and tz_w - tz_s > 0.02:
                    old = gp.region.get("object_bottom_below_tcp_m")
                    z_was = float(gp.pose.position_m[2])
                    if "top_z_m" in gp.quality_features:
                        from spar.perception.grounding import tcp_z_nominal
                        top = float(gp.quality_features["top_z_m"])
                        z_new = tcp_z_nominal(top, float(tz_s), top - float(tz_s), grounder.p)
                        if z_new < z_was:
                            gp.pose.position_m = [float(gp.pose.position_m[0]), float(gp.pose.position_m[1]),
                                                  float(z_new)]
                    gp.region["object_bottom_below_tcp_m"] = float(gp.pose.position_m[2] - tz_s)
                    gp.quality_features["table_z_m"] = float(tz_s)
                    if "top_z_m" in gp.quality_features:
                        gp.quality_features["height_m"] = float(gp.quality_features["top_z_m"] - tz_s)
                    att["wrist_support_fix"] = {"wrist_support_z": round(tz_w, 4), "side_support_z": round(tz_s, 4),
                                                "tcp_z_was": round(z_was, 4),
                                                "tcp_z": round(float(gp.pose.position_m[2]), 4),
                                                "bottom_below_tcp_was": old,
                                                "bottom_below_tcp": round(gp.region["object_bottom_below_tcp_m"], 4)}
        except Exception as e:
            att["wrist_support_fix_error"] = repr(e)
        try:  # (a) stale pick grounding
            gp = g.get("pick")
            if not att.get("active_perception") or gp is None or gp.status != GroundingStatus.OK or gp.timestamp is None:
                return g, obs2
            age = self.robot.now() - gp.timestamp
            if age <= 0.8 * self.cfg.perception.max_observation_age_s:
                return g, obs2
            g2 = grounder.ground(reqs["pick"], obs2)
            if g2.status == GroundingStatus.OK and g2.pose is not None and gp.pose is not None and \
                    np.linalg.norm(np.asarray(g2.pose.position_m) - np.asarray(gp.pose.position_m)) < 0.03:
                g["pick"] = g2
                att["look_fix"] = {"age_s": round(age, 2), "action": "pick grounded again in the side view"}
                return g, obs2
            self._go_home()
            obs3 = self.robot.observe()
            g = {k: grounder.ground(r, obs3) for k, r in reqs.items()}
            att["look_fix"] = {"age_s": round(age, 2), "action": "home + both grounded again"}
            return g, obs3
        except Exception as e:
            att["look_fix_error"] = repr(e)
        return g, obs2

    addons.patch(C.SparAgent, "_maybe_look", _maybe_look)


# ------------------------------------------------------------------------------------------------ descent, tall supports
def install_descend_tolerance():
    """descend_tolerance -- a grasp descent that stops just short counts as reached.
    Why: when the fingers touch the table or a low neighbour, the TCP can stop about 1 cm above the grasp pose
    (position tolerance 8 mm); SPAR then calls the grasp 'unreachable', goes home and retries until the budget is
    gone. Change: a 'descend' segment that ends within 2 cm of its target counts as reached and the gripper closes
    there."""
    _call_context()
    from spar.skills.base import Execution
    prev = Execution.move

    def move(self, phase, T, gripper_closed):
        ok = prev(self, phase, T, gripper_closed)
        if ok or phase != "descend":
            return ok
        err = float(np.linalg.norm(self.robot.tcp_T_base()[:3, 3] - T[:3, 3]))
        if err < 0.02:
            self.event(phase, "descend_tolerance", pos_err_m=err)
            return True
        return ok

    addons.patch(Execution, "move", move)


def top_surface(pts, rim_z, tol=0.002):
    """The dominant horizontal level among the highest points of a support (2 mm histogram mode within 2 cm of its
    95th-percentile height) and its points. Returns (level, points) or (None, None)."""
    hi = pts[pts[:, 2] > rim_z - 0.02]
    if len(hi) < 30:
        return None, None
    edges = np.arange(hi[:, 2].min(), hi[:, 2].max() + 0.0021, 0.002)
    if len(edges) < 2:
        return float(np.median(hi[:, 2])), hi
    h, edges = np.histogram(hi[:, 2], edges)
    k = int(np.argmax(h))
    lev = float(np.median(hi[(hi[:, 2] >= edges[k]) & (hi[:, 2] <= edges[k + 1]), 2]))
    return lev, pts[np.abs(pts[:, 2] - lev) < tol]


def install_high_place():
    """high_place -- 'on top of' a tall support = on its top surface.
    Why: the planner's box for a cabinet can also cover its open top drawer, so the support region's centre (middle
    of the visible footprint) lies at the drawer / cabinet boundary and the object falls off the top.
    Change: for an 'on_top' placement whose support is tall (95th-percentile height > 10 cm above the table) the
    place point becomes the centre of the support's dominant top level (2 mm height-histogram mode of its highest
    points, +-2 mm; drawer panel tops a few mm lower stay out) when that level is at least 6 cm across. Low supports
    (plates, stoves, trays) are untouched. If the view after a wrist look gives no such level (the arm can hide the
    top), the observation from before the look is used. Depth only."""
    _call_context()
    import spar.agent.core as C
    from spar.geometry import apply_T
    from spar.perception.scene import backproject_mask, estimate_table_z
    from spar.types import GroundingStatus
    prev = C.SparAgent._maybe_relocate

    def _maybe_relocate(self, g, grounder, locator, reqs, obs, att, tr):
        g, obs = prev(self, g, grounder, locator, reqs, obs, att, tr)
        try:
            call = getattr(self, "_addon_call", None)
            gq = g.get("place")
            if call is None or call.placement != "on_top" or gq is None or gq.status != GroundingStatus.OK \
                    or not gq.region or gq.region.get("type") != "container_opening":
                return g, obs
            rim = float(gq.region["rim_z_m"])
            tz = gq.region.get("table_z_m")
            tz = estimate_table_z(obs) if tz is None else float(tz)
            if rim - tz < 0.10:
                return g, obs
            views = [obs]
            if getattr(self, "_addon_obs_before_look", None) is not None:
                views.append(self._addon_obs_before_look)  # after a wrist look the arm can hide the top
            found = None
            for ob in views:
                cam = ob.cameras["side"]
                mask = locator.locate("place", self.queries["place"], ob)[0]
                if mask is None:
                    continue
                pts = apply_T(cam.T_base_camera, backproject_mask(cam, mask))
                lev, top = top_surface(pts, rim)
                if top is None or len(top) < 30:
                    continue
                lo, hi = np.percentile(top[:, :2], 5, 0), np.percentile(top[:, :2], 95, 0)
                if min(hi - lo) >= 0.06:
                    found = (lev, top, lo, hi, ob is not obs)
                    break
            if found is None:
                att["high_place"] = {"skipped": "no top level >= 6 cm across"}
                return g, obs
            lev, top, lo, hi, pre = found
            c_old = list(gq.region["center_xy_m"])
            c = (lo + hi) / 2
            gq.region.update(center_xy_m=c.tolist(), aabb_xy_m=[lo.tolist(), hi.tolist()], rim_z_m=max(rim, lev),
                             top_level_z_m=lev)
            if gq.pose is not None:
                gq.pose.position_m = [float(c[0]), float(c[1]), float(max(rim, lev))]
            att["high_place"] = {"top_level_z": round(lev, 4), "n_top": int(len(top)), "pre_look_view": pre,
                                 "center_was": [round(x, 4) for x in c_old],
                                 "center": c.round(4).tolist(), "extent": (hi - lo).round(3).tolist()}
        except Exception as e:
            att["high_place_error"] = repr(e)
        return g, obs

    addons.patch(C.SparAgent, "_maybe_relocate", _maybe_relocate)
