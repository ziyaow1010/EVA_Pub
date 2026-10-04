"""SparAgent: the SPAR episode controller.

    plan (1 model call) -> locate targets (2D prompt -> depth mask) -> [self-check (1 model call)]
    -> attempt loop:
         ground (side RGB-D) -> [look closer with the wrist camera] -> [relocate a blocking object]
         -> compile the sparse skill contract -> execute -> sensor self-check
         -> on a recoverable failure: go home, re-observe, re-seed the target, retry

The agent only uses legal inputs (RGB-D, calibration, robot state, the instruction). Success as judged by a
benchmark is never visible here; `run()` returns the method's own claim.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from spar.agent.targets import PromptLocator, TargetLocator, prompts_from_plan
from spar.backends.base import RobotBackend
from spar.config import SparConfig
from spar.geometry import T_to_pose, apply_T, invert_T, project, quat_xyzw_to_R
from spar.perception.active import needs_closer_look, wrist_seed_pixel
from spar.perception.grounding import GeometricGrounder
from spar.perception.scene import (backproject_mask, blocking_object_mask, estimate_table_z, free_table_spot,
                                   point_depth_component, table_place_grounding)
from spar.planning import Planner, make_planner, supports_verify
from spar.skills import ContractError, get_skill
from spar.skills.motion import LookSkill, _cmd as motion_cmd
from spar.trace import NullRecorder
from spar.types import (GeometryType, GroundingRequest, GroundingResult, GroundingStatus, Observation,
                        SkillRequirements, to_jsonable)
from spar.verification import verify_pick_place

log = logging.getLogger("spar.agent")

# method-side failure categories (project plan, section 13)
FAILURE_FROM_GROUNDING = {
    GroundingStatus.NOT_FOUND: "segmentation_error", GroundingStatus.AMBIGUOUS: "semantic_selection_error",
    GroundingStatus.INSUFFICIENT_DEPTH: "depth_or_transform_error", GroundingStatus.OCCLUDED: "segmentation_error",
    GroundingStatus.STALE: "infrastructure_failure", GroundingStatus.UNSUPPORTED: "unsupported",
}
FAILURE_FROM_EXEC = {"empty_grasp": "grasp_failure", "object_dropped": "grasp_failure",
                     "unreachable": "unreachable_or_collision", "out_of_workspace": "manipulation_pose_error",
                     "stale_observation": "infrastructure_failure", "invalid_command": "manipulation_pose_error",
                     "timeout": "timeout"}
RETRYABLE_EXEC = ("empty_grasp", "object_dropped", "unreachable")


def _px(cam, p_base) -> List[float]:
    pc = apply_T(invert_T(cam.T_base_camera), np.asarray(p_base)[None])
    return project(pc, cam.rgb_intrinsics)[0].tolist()


class SparAgent:
    """Sparse-planning robot agent.

    Args:
        config: validated SparConfig.
        robot: method-facing backend (LIBERO or a real robot implementing RobotBackend).
        planner: optional planner instance (default: built from config.agent.planner).
        locator: optional target locator override (benchmarks inject oracle locators for ablations).
        recorder: optional episode recorder (default: NullRecorder).
    """

    def __init__(self, config: SparConfig, robot: RobotBackend, planner: Optional[Planner] = None,
                 locator: Optional[TargetLocator] = None, recorder=None):
        self.cfg = config
        self.robot = robot
        self.planner = planner or make_planner(config.agent.planner)
        if hasattr(self.planner, "plan") and not getattr(self.planner, "gripper_description", None):
            w_cm = 100 * config.robot.gripper_max_width_m
            d_cm = 100 * min(config.perception.grasp_depth_m, config.robot.gripper_occupancy.hand_bottom_above_tcp_m)
            try:
                if config.robot.reach:
                    self.planner.reach_cm = int(round(100 * config.robot.reach["max_wrist_distance_m"]))
                self.planner.gripper_description = (
                    f"a parallel-jaw gripper that approaches from above; maximum opening {w_cm:.0f} cm; the "
                    f"fingers reach about {d_cm:.0f} cm below the grasp point")
            except AttributeError:
                pass
        self._locator_override = locator
        self.rec = recorder or NullRecorder()
        self.pick_place = get_skill("pick_place")
        self.look = get_skill("look")
        self.go_home = get_skill("go_home")

    # ------------------------------------------------------------------------------------------------ public
    def run(self, instruction: str, task_id: str = "", prompts: Optional[Dict[str, list]] = None) -> Dict[str, Any]:
        """Execute one instruction. `prompts` (2D target prompts) is used when agent.targeting.source=annotations.

        Returns a trace dict with: plan, usage, attempts, claimed_success (True / False / None = unverified),
        failure_category (method-side, None when success is claimed or unverified), timing_s.
        """
        t_start = time.monotonic()
        tr: Dict[str, Any] = {"instruction": instruction, "task_id": task_id, "usage": {}, "timing_s": {},
                              "observations": {}, "attempts": [], "claimed_success": False, "failure_category": None}
        obs = self._observe_for_planner()
        self.T_home = self.robot.tcp_T_base()
        # diagnostic: how far the tool axis is from pointing straight down at the start
        tr["home_tilt_deg"] = float(np.degrees(np.arccos(np.clip(-self.T_home[2, 2], -1.0, 1.0))))
        tr["home_tcp_xyz"] = self.T_home[:3, 3].round(4).tolist()
        tr["observations"]["initial"] = self.rec.save_observation(obs, "initial")

        t = time.monotonic()
        plan = self.planner.plan(task_id, instruction, obs)
        tr["timing_s"]["plan"] = time.monotonic() - t
        tr["plan"] = to_jsonable(plan)
        tr["model_versions"] = {"agent": plan.agent_id, "agent_model": plan.model_version}
        self._add_usage(tr, plan.usage or {"agent_calls": 1})
        if plan.status != "ok" or not plan.ordered_skill_calls:
            return self._done(tr, t_start, False,
                              "unsupported" if plan.status == "unsupported" else "relation_or_planning_error")
        call = plan.ordered_skill_calls[0]
        if call.skill_name != "pick_place":
            return self._done(tr, t_start, False, "unsupported", f"skill {call.skill_name} not executable yet")
        q = {o.object_id: o for o in plan.object_queries}
        pick_id, place_id = call.semantic_targets["pick"], call.semantic_targets["place"]
        if pick_id not in q or place_id not in q:
            return self._done(tr, t_start, False, "relation_or_planning_error", "skill call references unknown ids")

        locator = self._make_locator(plan, pick_id, place_id, prompts, tr)
        if locator is None:
            return self._done(tr, t_start, False, "segmentation_error", "no target prompts")
        self.slot_of = {pick_id: "pick", place_id: "place"}
        self.queries = {"pick": q[pick_id], "place": q[place_id]}
        grounder = self._grounder(lambda req, cam_id, o: locator.locate(self.slot_of[req.object_id],
                                                                         q[req.object_id], o, cam_id),
                                  locator.source)
        p = self.cfg.perception
        req_of = lambda oid, gt: GroundingRequest(  # noqa: E731
            q[oid].description, gt, SkillRequirements(gripper_max_width_m=self.cfg.robot.gripper_max_width_m),
            object_id=oid, view_preference=list(p.view_preference), max_observation_age_s=p.max_observation_age_s)
        reqs = {"pick": req_of(pick_id, GeometryType.GRASP_POSE), "place": req_of(place_id, GeometryType.SUPPORT_REGION)}
        # the planner's grasp decision travels with the grounding request; geometry is still measured from depth
        reqs["pick"].skill_requirements.extra = {"grasp_strategy": call.grasp_strategy,
                                                 "grasp_point_px": call.grasp_point_px, "approach": call.approach}
        tr["grasp_decision"] = {"strategy": call.grasp_strategy, "grasp_point_px": call.grasp_point_px,
                                "reason": call.grasp_reason, "placement": call.placement,
                                "approach": call.approach, "approach_reason": call.approach_reason}

        if self.cfg.agent.self_check and supports_verify(self.planner) and isinstance(locator, PromptLocator):
            self._self_check(plan, locator, reqs, obs, tr)

        failure, last_pick_xyz, claimed = "verification_error_or_unknown", None, False
        for attempt in range(self.cfg.agent.closed_loop.max_attempts):
            att: Dict[str, Any] = {"attempt": attempt}
            tr["attempts"].append(att)
            if attempt > 0:
                if self.robot.budget_exhausted():
                    att["outcome"] = "budget_exhausted"
                    failure = "timeout"
                    break
                self._go_home()
                obs = self._observe_for_planner()
                att["observation"] = self.rec.save_observation(obs, f"retry{attempt}")
                if not self._reseed(obs, plan, task_id, instruction, locator, tr, att, last_pick_xyz):
                    att["outcome"] = "could_not_relocate_target"
                    failure = "grasp_failure"
                    break
            outcome, failure, claimed = self._attempt(grounder, locator, reqs, obs, att, tr, attempt)
            last_pick_xyz = att.get("pick_xyz", last_pick_xyz)
            if outcome != "retry":
                break
        if self.robot.budget_exhausted() and claimed is False:
            failure = "timeout"
        return self._done(tr, t_start, claimed, None if claimed is not False else failure)

    # ----------------------------------------------------------------------------------------------- helpers
    def _observe_for_planner(self) -> Observation:
        """Observation plus, when the backend offers it, a high-resolution side RGB for the planner."""
        obs = self.robot.observe()
        px = int(getattr(self.cfg.agent.planner, "view_px", 0) or 0)
        if px > 0 and self.cfg.agent.planner.kind != "rule":
            try:
                obs.cameras["side"].rgb_hires = self.robot.capture_highres("side", px)
            except Exception as e:
                log.warning("high-resolution capture failed, using the upscaled view: %r", e)
        return obs

    def _done(self, tr, t_start, claimed, failure, detail: str = ""):
        tr["claimed_success"] = claimed
        tr["failure_category"] = failure
        if detail:
            tr["failure_detail"] = detail
        tr["n_attempts"] = len(tr["attempts"])
        for k in ("grounding", "command", "execution", "trajectory", "verification", "active_perception",
                  "recovery"):
            if tr["attempts"] and k in tr["attempts"][-1]:
                tr[k] = tr["attempts"][-1][k]
        if "command" in tr:
            tr["agent_pose_count"] = len(tr["command"]["key_poses"])
        tr["timing_s"]["agent_total"] = time.monotonic() - t_start
        tr["sim_time_s"] = self.robot.now()
        return tr

    @staticmethod
    def _add_usage(tr, u):
        tot = tr.setdefault("usage", {})
        for k in ("agent_calls", "latency_s", "tokens_in", "tokens_out", "cost_usd"):
            if isinstance(u.get(k), (int, float)):
                tot[k] = (tot.get(k) or 0) + u[k]
        tot.setdefault("calls", []).append({k: v for k, v in u.items() if k != "io_dir"})

    def _make_locator(self, plan, pick_id, place_id, prompts, tr) -> Optional[TargetLocator]:
        if self._locator_override is not None:
            return self._locator_override
        src = self.cfg.agent.targeting.source
        pr = prompts if src == "annotations" else prompts_from_plan(plan, pick_id, place_id)
        tr["target_prompts"] = pr
        return PromptLocator(pr) if pr else None

    def _grounder(self, seg_fn, source, **overrides) -> GeometricGrounder:
        params = dict(self.cfg.grounding_params(), **overrides)
        return GeometricGrounder(seg_fn, source, params, self.robot.now)

    def _execute(self, skill_name, cmd):
        return get_skill(skill_name).execute(cmd, self.robot, self.cfg.perception.max_observation_age_s)

    def _go_home(self):
        cmd = motion_cmd("go_home", T_to_pose(self.T_home), {"max_steps_per_segment": 150}, self.robot.now())
        return self.go_home.execute(cmd, self.robot, np.inf)

    # --------------------------------------------------------------------------------------------- self-check
    def _self_check(self, plan, locator: PromptLocator, reqs, obs, tr):
        t = time.monotonic()
        objs = [self.queries["pick"], self.queries["place"]]
        masks = [locator.locate("pick", objs[0], obs)[0], locator.locate("place", objs[1], obs)[0]]
        try:
            chk = self.planner.verify(obs, objs, masks, plan.object_queries)
        except Exception as e:  # advisory: never converts an error into success
            log.warning("self-check failed: %r", e)
            chk = {"targets": [], "error": repr(e)}
        tr["timing_s"]["self_check"] = time.monotonic() - t
        tr["agent_self_check"] = {k: v for k, v in chk.items() if k != "usage"}
        self._add_usage(tr, chk.get("usage", {"agent_calls": 1}))
        decisions = []
        byid = {o.object_id: o for o in plan.object_queries}
        for tgt in chk.get("targets", []):
            slot = self.slot_of.get(tgt.get("object_id"))
            if not slot:
                continue
            chosen = tgt.get("chosen_object_id")
            if chosen and chosen != tgt["object_id"] and chosen in byid and byid[chosen].point_hint_px:
                # the model re-chose a different plan object for this role: switch to it (its point and box)
                new = byid[chosen]
                locator.set_point(slot, new.point_hint_px)
                if slot == "place" and new.bbox_hint_px:
                    locator.prompts["place_bbox"] = list(new.bbox_hint_px)
                self.queries[slot] = new
                self.slot_of = {k: v for k, v in self.slot_of.items() if v != slot}
                self.slot_of[chosen] = slot
                reqs[slot].object_id, reqs[slot].target_query = chosen, new.description
                decisions.append({"object_id": tgt["object_id"], "switched_to": chosen})
            elif tgt.get("corrected_point_px"):  # free-form correction (older verify format)
                cp = np.array(tgt["corrected_point_px"], float)
                clash = [o.object_id for o in plan.object_queries if o.object_id != tgt["object_id"]
                         and o.point_hint_px and np.linalg.norm(cp - np.array(o.point_hint_px, float)) < 10.0]
                if clash:
                    decisions.append({"object_id": tgt["object_id"], "accepted": False, "clashes_with": clash})
                else:
                    locator.set_point(slot, cp)
                    decisions.append({"object_id": tgt["object_id"], "accepted": True})
            elif tgt.get("mask_ok") is False:
                decisions.append({"object_id": tgt["object_id"], "mask_flagged": True})
        tr["agent_self_check"]["decisions"] = decisions

    # ------------------------------------------------------------------------------------------------ retries
    def _reseed(self, obs, plan, task_id, instruction, locator, tr, att, last_pick_xyz) -> bool:
        """Re-locate the pick target for a retry: model planners look again; otherwise project the last 3D
        estimate (and the drop location) into the new image and check the height."""
        if not isinstance(locator, PromptLocator):
            return True  # non-prompt locators recompute masks from the new observation
        if supports_verify(self.planner):
            p2 = self.planner.plan(task_id, instruction, obs)
            self._add_usage(tr, p2.usage or {"agent_calls": 1})
            byid = {o.object_id: o for o in p2.object_queries}
            c0 = p2.ordered_skill_calls[0].semantic_targets if p2.ordered_skill_calls else {}
            pk = byid.get(c0.get("pick"))
            if pk is not None and pk.point_hint_px:
                locator.set_point("pick", pk.point_hint_px)
                att["reseed"] = {"source": "agent_replan", "pick_px": pk.point_hint_px}
                return True
        cam = obs.cameras["side"]
        table_z = estimate_table_z(obs)
        prev = tr["attempts"][-2] if len(tr["attempts"]) >= 2 else {}
        height = prev.get("pick_height_m")
        cands = []
        if last_pick_xyz is not None:
            cands.append(("last_estimate", np.array(last_pick_xyz)))
        if prev.get("drop_xy") is not None:
            cands.append(("drop_location", np.array([prev["drop_xy"][0], prev["drop_xy"][1], table_z + 0.02])))
        for name, xyz in cands:
            uv = _px(cam, xyz)
            mask, _ = point_depth_component(obs, uv, table_z=table_z)
            if mask is None:
                continue
            pts = apply_T(cam.T_base_camera, backproject_mask(cam, mask))
            h = float(np.percentile(pts[:, 2], 95) - table_z) if len(pts) else 0.0
            if height is None or 0.6 * height <= h <= 1.5 * height:
                locator.set_point("pick", uv)
                att["reseed"] = {"source": name, "pick_px": [float(uv[0]), float(uv[1])], "height_m": h}
                return True
        att["reseed"] = {"source": None, "candidates": [c[0] for c in cands]}
        return False

    # ----------------------------------------------------------------------------------------------- attempt
    def _attempt(self, grounder, locator, reqs, obs, att, tr, attempt) -> Tuple[str, Optional[str], Optional[bool]]:
        """One perceive -> look -> relocate -> compile -> execute -> self-check cycle.
        Returns (outcome in {success_claimed, retry, final}, failure_category, claimed_success)."""
        tag = f"a{attempt}"
        timing = tr["timing_s"]
        t = time.monotonic()
        g = {k: grounder.ground(r, obs) for k, r in reqs.items()}
        timing[f"grounding_{tag}"] = time.monotonic() - t
        att["grounding_side"] = {k: to_jsonable(v) for k, v in g.items()}
        cam = obs.cameras["side"]
        masks = {k: locator.locate(k, self.queries[k], obs)[0] for k in reqs}
        att["overlay_side"] = self.rec.save_overlay(
            cam.rgb, masks, {k: _px(cam, v.pose.position_m) for k, v in g.items() if v.pose is not None},
            f"grounding_{tag}")

        g, obs = self._maybe_look(g, grounder, masks, obs, reqs, att, tr, tag)
        g, obs = self._maybe_relocate(g, grounder, locator, reqs, obs, att, tr)

        att["grounding"] = {k: to_jsonable(v) for k, v in g.items()}
        gp = g["pick"]
        if gp.pose is not None:
            att["pick_xyz"] = list(gp.pose.position_m[:2]) + [gp.quality_features.get("top_z_m", gp.pose.position_m[2])]
            att["pick_height_m"] = gp.quality_features.get("height_m")
        for k, v in g.items():
            if v.status != GroundingStatus.OK:
                att["outcome"] = f"{k}_grounding_{v.status.value}"
                att["failure_detail"] = tr["failure_detail"] = f"{k}: {v.status.value} {v.message}"
                return "final", FAILURE_FROM_GROUNDING.get(v.status, "segmentation_error"), False

        try:
            cmd = self.pick_place.compile(g, self.cfg.skills["pick_place"], self.cfg.robot.workspace_bounds_m)
        except ContractError as e:
            att["outcome"], att["failure_detail"] = "contract_rejected", str(e)
            return "final", FAILURE_FROM_EXEC.get(e.code.value, "manipulation_pose_error"), False
        att["command"] = to_jsonable(cmd)
        result, traj = self._execute("pick_place", cmd)
        timing[f"execution_wall_{tag}"] = result.measured_duration_s
        att["execution"] = to_jsonable(result)
        att["execution"]["events"] = self.rec.write_events(result.events, tag)
        att["trajectory"] = traj
        if result.terminal_error_code.value == "object_dropped" and result.achieved_tcp_pose is not None:
            att["drop_xy"] = list(result.achieved_tcp_pose.position_m[:2])

        obs_after = self.robot.observe()
        att["observation_after"] = self.rec.save_observation(obs_after, f"after_{tag}")
        v = verify_pick_place(obs, obs_after, att["pick_xyz"], att.get("pick_height_m"),
                              gp.quality_features.get("table_z_m", 0.0), g["place"].region, result)
        att["verification"] = to_jsonable(v)
        att["overlay_after"] = self.rec.save_overlay(obs_after.cameras["side"].rgb, {}, {}, f"after_{tag}")
        code = result.terminal_error_code.value
        if result.status.value == "succeeded" and v.success_claimed is not False:
            att["outcome"] = "success_claimed"
            return "success_claimed", None, v.success_claimed  # True, or None = unverified
        retryable = code in RETRYABLE_EXEC or (result.status.value == "succeeded" and v.success_claimed is False)
        att["outcome"] = "retry" if retryable else "final"
        failure = FAILURE_FROM_EXEC.get(code, "manipulation_pose_error") if result.status.value != "succeeded" \
            else "manipulation_pose_error"
        return ("retry" if retryable else "final"), failure, False

    def _maybe_look(self, g, grounder, masks, obs, reqs, att, tr, tag):
        """Active perception: look from above with the wrist camera when the side view is unreliable."""
        apc = self.cfg.agent.active_perception
        gp = g["pick"]
        reasons = needs_closer_look(gp, masks.get("pick"), obs, {"mode": apc.mode, "tall_object_m": apc.tall_object_m,
                                    "occluded_boundary_frac": apc.occluded_boundary_frac}) if gp.region else []
        if not reasons or g["place"].status != GroundingStatus.OK:
            return g, obs
        t = time.monotonic()
        s_ = gp.region["points_base_summary"]
        top = gp.quality_features.get("top_z_m", s_["max"][2])
        side_table_z = gp.quality_features.get("table_z_m", 0.0)
        cxy = np.array(gp.pose.position_m[:2]) if gp.pose is not None else \
            (np.array(s_["min"][:2]) + np.array(s_["max"][:2])) / 2
        target = np.array([cxy[0], cxy[1], top])
        look_pose = LookSkill.observation_pose(target, quat_xyzw_to_R(self.cfg.robot.nominal_tool_quat_xyzw),
                                               apc.height_above_top_m)
        res, _ = self.look.execute(motion_cmd("look", look_pose, {}, self.robot.now()), self.robot, np.inf)
        obs_w = self.robot.observe()
        seed = wrist_seed_pixel(obs_w, target)
        ap: Dict[str, Any] = {"reasons": reasons, "look_reached": res.status.value == "succeeded",
                              "seed_px": seed, "side_estimate_xyz": target.round(4).tolist()}
        att["active_perception"] = ap
        tr["usage"]["active_looks"] = tr["usage"].get("active_looks", 0) + 1
        ap["observation"] = self.rec.save_observation(obs_w, f"look_{tag}", camera="wrist")
        if seed is not None:
            wmask, winfo = point_depth_component(obs_w, seed, table_z=side_table_z, camera_id="wrist")
            ap["wrist_mask"] = winfo
            if wmask is not None:
                wg = self._grounder(lambda req, c, o: (wmask, {}), "wrist_prompt_depth_component",
                                    center_sigma_view_m=apc.center_sigma_m, center_sigma_lateral_m=apc.center_sigma_m)
                r = reqs["pick"]
                g_w = wg.ground(GroundingRequest(r.target_query, GeometryType.GRASP_POSE, r.skill_requirements,
                                                 object_id=r.object_id, view_preference=["wrist"],
                                                 max_observation_age_s=r.max_observation_age_s), obs_w)
                ap["wrist_grounding"] = to_jsonable(g_w)
                wc = obs_w.cameras["wrist"]
                ap["overlay"] = self.rec.save_overlay(wc.rgb, {"pick": wmask},
                                                      {"pick": _px(wc, g_w.pose.position_m)} if g_w.pose else {},
                                                      f"wrist_{tag}")
                if g_w.pose is not None and gp.pose is not None:
                    ap["shift_vs_side_m"] = (np.array(g_w.pose.position_m) - np.array(gp.pose.position_m)).round(4).tolist()
                if g_w.status == GroundingStatus.OK or gp.status != GroundingStatus.OK:
                    g["pick"] = g_w
        # re-ground the place target from the fresh side view so both poses are current
        g["place"] = grounder.ground(reqs["place"], obs_w)
        tr["timing_s"][f"active_perception_{tag}"] = time.monotonic() - t
        return g, obs_w

    def _maybe_relocate(self, g, grounder, locator, reqs, obs, att, tr):
        """Recovery: every grasp candidate is blocked -> move the blocking object to a free table spot."""
        gp = g["pick"]
        if not (self.cfg.agent.recovery.relocate_obstacle and gp.status == GroundingStatus.UNSUPPORTED and gp.region
                and gp.region.get("blocking_obstacles") and g["place"].status == GroundingStatus.OK):
            return g, obs
        self._add_usage(tr, {"agent_calls": 1, "kind": "recovery_decision"})
        rr: Dict[str, Any] = {"trigger": gp.message, "decision": "relocate_blocking_object"}
        att["recovery"] = rr
        table_z = gp.quality_features.get("table_z_m", 0.0)
        blocking = min(gp.region["blocking_obstacles"].values(), key=lambda d: d["n"])
        obs_s = self.robot.observe() if "active_perception" in att else obs
        omask, info = blocking_object_mask(obs_s, blocking, table_z,
                                           locator.locate("pick", self.queries["pick"], obs_s)[0])
        rr["obstacle_mask"] = info
        if omask is not None:
            og = self._grounder(lambda req, c, o: (omask, {}), "depth_connected_component")
            g_obs = og.ground(GroundingRequest("blocking object", GeometryType.GRASP_POSE,
                                               SkillRequirements(gripper_max_width_m=self.cfg.robot.gripper_max_width_m),
                                               view_preference=["side"],
                                               max_observation_age_s=self.cfg.perception.max_observation_age_s), obs_s)
            rr["obstacle_grounding"] = to_jsonable(g_obs)
            s_ = gp.region["points_base_summary"]
            tgt_xy = np.mean([s_["min"][:2], s_["max"][:2]], 0)
            spot = free_table_spot(obs_s, table_z, [tgt_xy, g["place"].region["center_xy_m"]],
                                   self.cfg.robot.workspace_bounds_m, prefer_xy=blocking["centroid_m"][:2])
            rr["spot_xy"] = None if spot is None else spot.tolist()
            if g_obs.status == GroundingStatus.OK and spot is not None:
                try:
                    rcmd = self.pick_place.compile({"pick": g_obs, "place": table_place_grounding(spot, table_z, obs_s)},
                                                   self.cfg.skills["pick_place"], self.cfg.robot.workspace_bounds_m)
                    rres, rtraj = self._execute("pick_place", rcmd)
                    rr["execution"] = {"status": rres.status.value, "error": rres.terminal_error_code.value,
                                       "segments": rres.skill_segment_count, "sim_time_s": rres.backend_motion_time_s}
                    rr["trajectory"] = rtraj
                except ContractError as e:
                    rr["execution"] = {"status": "rejected", "error": str(e)}
        home, _ = self._go_home()
        rr["return_home"] = {"reached": home.status.value == "succeeded"}
        obs = self.robot.observe()
        g = {k: grounder.ground(r, obs) for k, r in reqs.items()}
        rr["grounding_after"] = {k: to_jsonable(v) for k, v in g.items()}
        return g, obs
