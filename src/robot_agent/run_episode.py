"""Run one episode.

python -m robot_agent.run_episode --config configs/experiments/libero_object_pick_place.yaml \
    --task-id 0 --init-state 0 --seed 0 --out outputs/runs/dev

This harness is the only place that holds both the method-facing backend and the evaluator port.
"""
from __future__ import annotations

import argparse
import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict

import numpy as np

from robot_agent.config import load_experiment
from robot_agent.geometry import apply_T, invert_T, project
from robot_agent.schemas import (GeometryType, GroundingRequest, GroundingStatus, SkillRequirements, to_jsonable)

FAILURE_FROM_GROUNDING = {
    GroundingStatus.NOT_FOUND: "segmentation_error", GroundingStatus.AMBIGUOUS: "semantic_selection_error",
    GroundingStatus.INSUFFICIENT_DEPTH: "depth_or_transform_error", GroundingStatus.OCCLUDED: "segmentation_error",
    GroundingStatus.STALE: "infrastructure_failure", GroundingStatus.UNSUPPORTED: "unsupported",
}
FAILURE_FROM_EXEC = {"empty_grasp": "grasp_failure", "object_dropped": "grasp_failure",
                     "unreachable": "unreachable_or_collision", "out_of_workspace": "manipulation_pose_error",
                     "stale_observation": "infrastructure_failure", "invalid_command": "manipulation_pose_error",
                     "timeout": "timeout"}


def _px(cam, p_base):
    pc = apply_T(invert_T(cam.T_base_camera), np.asarray(p_base)[None])
    return project(pc, cam.rgb_intrinsics)[0].tolist()


def run_episode(cfg: Dict[str, Any], task_id: int, init_state: int, seed: int, out_root: str,
                env_cache: Dict[str, Any] = None) -> Dict[str, Any]:
    from robot_agent.agent import RuleBasedAgent
    from robot_agent.backends.libero_backend import LiberoTaskSpec, make_libero_environment
    from robot_agent.grounding import GeometricGrounder
    from robot_agent.logging import EpisodeLogger, code_version
    from robot_agent.skills.pick_place import ContractError, compile_contract, execute_pick_place
    from robot_agent.verification import verify_pick_place
    from robot_eval import evaluate_libero

    t_episode = time.monotonic()
    lc = cfg["libero"]
    spec = LiberoTaskSpec(suite=lc["suite"], task_id=task_id, init_state_id=init_state, camera=lc["camera"],
                          image_size=lc["image_size"], settle_steps=lc["settle_steps"])
    key = f"{spec.suite}:{task_id}"
    t_setup = time.monotonic()
    if env_cache is not None and key in env_cache:
        shared, robot, evaluator, oracle = env_cache[key]
        shared.spec = spec
    else:
        shared, robot, evaluator, oracle = make_libero_environment(spec, with_oracle_segmentation=True)
        if env_cache is not None:
            env_cache[key] = (shared, robot, evaluator, oracle)
    shared.reset(seed)
    setup_s = time.monotonic() - t_setup

    ep_id = f"{spec.suite}_t{task_id:02d}_i{init_state:03d}_s{seed}"
    log = EpisodeLogger(os.path.join(out_root, ep_id))
    rec: Dict[str, Any] = {"episode_id": ep_id, "method_id": cfg["method_id"], "task_id": key,
                           "task_name": shared.task_name, "instruction": shared.instruction, "split": cfg.get("split", "dev"),
                           "seed": seed, "init_state_id": init_state, "config_hash": cfg["_hash"],
                           "code": code_version(), "grounding_source": cfg["grounding"]["segmenter"],
                           "oracle_components": ["segmentation"] if cfg["grounding"]["segmenter"].startswith("oracle")
                           else [], "pointing_source": cfg["grounding"].get("pointing_source"), "timing_s": {"env_setup_excluded": setup_s}, "failure_category": None}
    timing = rec["timing_s"]

    # ---- method: plan
    if cfg.get("agent") == "claude_vlm":
        from robot_agent.agent.vlm import ClaudeVLMAgent
        mc = cfg.get("models", {}).get("agent", {})
        agent = ClaudeVLMAgent(model=mc.get("model", "claude-opus-5"), effort=mc.get("effort", "medium"))
    else:
        agent = RuleBasedAgent()
    obs = robot.observe()
    T_home = robot.tcp_T_base()  # initial pose; the arm returns here after recovery so it leaves the camera view
    rec["observations"] = {"initial": log.save_observation(obs, "initial")}
    t = time.monotonic()
    plan = agent.plan(key, shared.instruction, obs)
    timing["agent"] = time.monotonic() - t
    rec["plan"] = to_jsonable(plan)
    rec["model_versions"] = {"agent": plan.agent_id, "agent_model": plan.model_version}
    rec["usage"] = plan.usage

    def finish(failure=None):
        ev = evaluate_libero(evaluator)  # evaluator runs after the method is done
        rec["evaluation"] = ev
        rec["success"] = ev["success"]
        if ev["success"]:
            rec["failure_category"] = None  # categories describe evaluator failures only
        elif rec["failure_category"] is None:
            rec["failure_category"] = failure or "verification_error_or_unknown"
        claimed = rec.get("verification", {}).get("success_claimed")
        rec["verifier_vs_evaluator"] = None if claimed is None else (
            "agree" if claimed == ev["success"] else ("false_positive" if claimed else "false_negative"))
        timing["episode_total"] = time.monotonic() - t_episode
        rec["sim_time_s"] = robot.now()
        rec["sim_steps"] = shared.steps
        log.finish(rec)
        return rec

    if plan.status != "ok":
        rec["failure_category"] = "unsupported" if plan.status == "unsupported" else "relation_or_planning_error"
        return finish()

    # ---- method: ground
    gcfg = cfg["grounding"]
    if gcfg["segmenter"] == "agent_point_depth_component":
        import json as _json
        from robot_agent.config import REPO_ROOT
        from robot_agent.recovery import point_depth_component
        if gcfg.get("points_file"):  # offline pilot: points recorded from a Claude session
            pts_file = Path(gcfg["points_file"])
            pts_file = pts_file if pts_file.is_absolute() else REPO_ROOT / pts_file
            agent_pts = _json.loads(pts_file.read_text()).get(f"{key}:{init_state}")
        else:  # online: point hints returned by the agent's plan (e.g. ClaudeVLMAgent)
            byid = {o.object_id: o for o in plan.object_queries}
            c0 = plan.ordered_skill_calls[0].semantic_targets
            pk, pl = byid.get(c0["pick"]), byid.get(c0["place"])
            agent_pts = None
            if pk and pl and pk.point_hint_px and pl.point_hint_px:
                agent_pts = {"pick": pk.point_hint_px, "place": pl.point_hint_px}
                if pl.bbox_hint_px:
                    agent_pts["place_bbox"] = pl.bbox_hint_px
        if agent_pts is None:
            rec["failure_category"] = "infrastructure_failure"
            rec["failure_detail"] = f"no agent points for {key}:{init_state}"
            return finish()
        rec["agent_points_px"] = agent_pts
        slot_of = {}

        from robot_agent.recovery import box_depth_components

        def seg_fn(req, cam_id, o):
            slot = slot_of[req.object_id]
            if agent_pts.get(f"{slot}_bbox"):  # containers / support regions: box prompt
                return box_depth_components(o, agent_pts[f"{slot}_bbox"])
            return point_depth_component(o, agent_pts[slot])
        seg_source = "agent_point_depth_component"
    else:
        seg_fn = lambda req, cam_id, o: oracle.segment(req.target_query, cam_id)
        seg_source = oracle.source
    gparams = dict(gcfg, gripper_occupancy=cfg["robot"].get("gripper_occupancy"))
    grounder = GeometricGrounder(seg_fn, seg_source, gparams, robot.now, robot.gripper_closing_axis_base,
                                 lambda: robot.tcp_T_base()[:3, :3])
    gripper_w = cfg["robot"]["gripper"]["max_width_m"]
    q = {o.object_id: o for o in plan.object_queries}
    call = plan.ordered_skill_calls[0]
    reqs = {
        "pick": GroundingRequest(q[call.semantic_targets["pick"]].description, GeometryType.GRASP_POSE,
                                 SkillRequirements(gripper_max_width_m=gripper_w), object_id=call.semantic_targets["pick"],
                                 view_preference=gcfg["view_preference"],
                                 max_observation_age_s=gcfg["max_observation_age_s"]),
        "place": GroundingRequest(q[call.semantic_targets["place"]].description, GeometryType.SUPPORT_REGION,
                                  SkillRequirements(gripper_max_width_m=gripper_w), object_id=call.semantic_targets["place"],
                                  view_preference=gcfg["view_preference"],
                                  max_observation_age_s=gcfg["max_observation_age_s"]),
    }
    if seg_source == "agent_point_depth_component":
        slot_of.update({call.semantic_targets["pick"]: "pick", call.semantic_targets["place"]: "place"})
    t = time.monotonic()
    g = {k: grounder.ground(r, obs) for k, r in reqs.items()}
    timing["grounding"] = time.monotonic() - t
    rec["grounding"] = {k: to_jsonable(v) for k, v in g.items()}
    cam = obs.cameras["side"]
    masks = {k: seg_fn(r, "side", obs)[0] for k, r in reqs.items()}
    pts = {k: _px(cam, v.pose.position_m) for k, v in g.items() if v.pose is not None}
    rec["evidence"] = {"overlay_initial": log.save_overlay(cam.rgb, masks, pts, "grounding")}
    # ---- active perception (G2/G3): if the side view is unreliable for this grasp, look from above with the
    # wrist camera and re-estimate the grasp there; re-ground the place target from the fresh side view.
    apcfg = cfg.get("active_perception", {"mode": "off"})
    from robot_agent.active_perception import needs_closer_look, observation_pose, wrist_seed_pixel
    gp = g["pick"]
    reasons = needs_closer_look(gp, masks.get("pick"), obs, apcfg) if gp.region else []
    if reasons and g["place"].status == GroundingStatus.OK:
        from robot_agent.recovery import point_depth_component
        s_ = gp.region["points_base_summary"]
        top = gp.quality_features.get("top_z_m", s_["max"][2])
        side_table_z = gp.quality_features.get("table_z_m", 0.0)
        cxy = np.array(gp.pose.position_m[:2]) if gp.pose is not None else \
            (np.array(s_["min"][:2]) + np.array(s_["max"][:2])) / 2
        target = np.array([cxy[0], cxy[1], top])
        T_look = observation_pose(target, robot.tcp_T_base(), apcfg.get("height_above_top_m", 0.20))
        t = time.monotonic()
        ok_look, look_steps = robot.servo_to(T_look, 0.01, 0.1, 200, False)
        obs_w = robot.observe()
        seed = wrist_seed_pixel(obs_w, target)
        ap: Dict[str, Any] = {"reasons": reasons, "look_reached": ok_look, "look_steps": look_steps,
                              "seed_px": seed, "side_estimate_xyz": target.round(4).tolist()}
        rec["active_perception"] = ap
        rec["usage"]["active_looks"] = rec["usage"].get("active_looks", 0) + 1
        rec["observations"]["wrist_look"] = log.save_observation(obs_w, "look", camera="wrist")
        if seed is not None:
            wmask, winfo = point_depth_component(obs_w, seed, table_z=side_table_z, camera_id="wrist")
            ap["wrist_mask"] = winfo
            if wmask is not None:
                sig = apcfg.get("center_sigma_m", 0.004)
                wparams = dict(gparams, center_sigma_view_m=sig, center_sigma_lateral_m=sig)
                wg = GeometricGrounder(lambda req, c, o: (wmask, {}), "wrist_point_depth_component", wparams,
                                       robot.now, robot.gripper_closing_axis_base, lambda: robot.tcp_T_base()[:3, :3])
                wreq = GroundingRequest(reqs["pick"].target_query, GeometryType.GRASP_POSE,
                                        reqs["pick"].skill_requirements, object_id=reqs["pick"].object_id,
                                        view_preference=["wrist"], max_observation_age_s=gcfg["max_observation_age_s"])
                g_w = wg.ground(wreq, obs_w)
                ap["wrist_grounding"] = to_jsonable(g_w)
                wc = obs_w.cameras["wrist"]
                ap["overlay"] = log.save_overlay(
                    wc.rgb, {"pick": wmask}, {"pick": _px(wc, g_w.pose.position_m)} if g_w.pose else {}, "wrist_look")
                if g_w.pose is not None and gp.pose is not None:
                    ap["shift_vs_side_m"] = (np.array(g_w.pose.position_m) - np.array(gp.pose.position_m)).round(4).tolist()
                if g_w.status == GroundingStatus.OK or gp.status != GroundingStatus.OK:
                    g["pick"] = g_w
        g["place"] = grounder.ground(reqs["place"], obs_w)
        obs = obs_w
        timing["active_perception"] = time.monotonic() - t
        rec["grounding_after_look"] = {k: to_jsonable(v) for k, v in g.items()}

    # ---- agent-level recovery: target blocked -> relocate the blocking object (class-agnostic), re-ground
    rcfg = cfg.get("recovery", {})
    gp = g["pick"]
    if (rcfg.get("relocate_obstacle") and gp.status == GroundingStatus.UNSUPPORTED and gp.region
            and gp.region.get("blocking_obstacles") and g["place"].status == GroundingStatus.OK):
        from robot_agent.recovery import blocking_object_mask, free_table_spot, table_place_grounding
        rec["usage"]["agent_calls"] = rec["usage"].get("agent_calls", 0) + 1  # recovery decision
        rr: Dict[str, Any] = {"trigger": gp.message, "decision": "relocate_blocking_object"}
        rec["recovery"] = rr
        table_z = gp.quality_features.get("table_z_m", 0.0)
        blocking = min(gp.region["blocking_obstacles"].values(), key=lambda d: d["n"])
        omask, info = blocking_object_mask(obs, blocking, table_z, masks["pick"])
        rr["obstacle_mask"] = info
        if omask is not None:
            og = GeometricGrounder(lambda req, c, o: (omask, {}), "depth_connected_component", gparams, robot.now,
                                   robot.gripper_closing_axis_base, lambda: robot.tcp_T_base()[:3, :3])
            g_obs = og.ground(GroundingRequest("blocking object", GeometryType.GRASP_POSE,
                                               SkillRequirements(gripper_max_width_m=gripper_w),
                                               view_preference=gcfg["view_preference"],
                                               max_observation_age_s=gcfg["max_observation_age_s"]), obs)
            rr["obstacle_grounding"] = to_jsonable(g_obs)
            tgt_xy = np.mean([gp.region["points_base_summary"]["min"][:2], gp.region["points_base_summary"]["max"][:2]], 0)
            spot = free_table_spot(obs, table_z, [tgt_xy, g["place"].region["center_xy_m"]],
                                   cfg["robot"]["workspace_bounds_m"], prefer_xy=blocking["centroid_m"][:2])
            rr["spot_xy"] = None if spot is None else spot.tolist()
            if g_obs.status == GroundingStatus.OK and spot is not None:
                try:
                    rcmd = compile_contract(g_obs, table_place_grounding(spot, table_z, obs), cfg["skills"]["pick_place"],
                                            cfg["robot"]["workspace_bounds_m"], robot.now())
                    rres, rtraj = execute_pick_place(rcmd, robot, gcfg["max_observation_age_s"])
                    rr["execution"] = {"status": rres.status.value, "error": rres.terminal_error_code.value,
                                       "segments": rres.skill_segment_count, "sim_time_s": rres.backend_motion_time_s}
                    rr["trajectory"] = rtraj
                    ok_home, home_steps = robot.servo_to(T_home, 0.01, 0.1, 150, False)
                    rr["return_home"] = {"reached": ok_home, "steps": home_steps}
                except ContractError as e:
                    rr["execution"] = {"status": "rejected", "error": str(e)}
        # re-observe and re-ground the original targets after the recovery attempt
        obs = robot.observe()
        rec["observations"]["after_recovery"] = log.save_observation(obs, "after_recovery")
        g = {k: grounder.ground(r, obs) for k, r in reqs.items()}
        rec["grounding_after_recovery"] = {k: to_jsonable(v) for k, v in g.items()}
        cam = obs.cameras["side"]
        rec["evidence"]["overlay_after_recovery"] = log.save_overlay(
            cam.rgb, {k: seg_fn(r, "side", obs)[0] for k, r in reqs.items()},
            {k: _px(cam, v.pose.position_m) for k, v in g.items() if v.pose is not None}, "after_recovery")
    for k, v in g.items():
        if v.status != GroundingStatus.OK:
            rec["failure_category"] = FAILURE_FROM_GROUNDING.get(v.status, "segmentation_error")
            rec["failure_detail"] = f"{k}: {v.status.value} {v.message}"
            return finish()

    # ---- method: compile sparse contract
    t = time.monotonic()
    try:
        cmd = compile_contract(g["pick"], g["place"], cfg["skills"]["pick_place"], cfg["robot"]["workspace_bounds_m"],
                               robot.now())
    except ContractError as e:
        rec["failure_category"] = FAILURE_FROM_EXEC.get(e.code.value, "manipulation_pose_error")
        rec["failure_detail"] = str(e)
        return finish()
    timing["compile"] = time.monotonic() - t
    rec["command"] = to_jsonable(cmd)
    rec["agent_pose_count"] = cmd.pose_count

    # ---- method: execute
    result, traj = execute_pick_place(cmd, robot, gcfg["max_observation_age_s"])
    timing["execution_wall"] = result.measured_duration_s
    rec["execution"] = to_jsonable(result)
    rec["execution"]["events"] = log.write_events(result.events)
    rec["trajectory"] = traj

    # ---- method: verify from sensors
    obs_after = robot.observe()
    rec["observations"]["final"] = log.save_observation(obs_after, "final")
    t = time.monotonic()
    v = verify_pick_place(grounder, reqs["pick"], g["place"].region, obs_after, result)
    timing["verification"] = time.monotonic() - t
    rec["verification"] = to_jsonable(v)
    cam2 = obs_after.cameras["side"]
    rec["evidence"]["overlay_final"] = log.save_overlay(
        cam2.rgb, {k: seg_fn(r, "side", obs_after)[0] for k, r in reqs.items()}, {}, "final")
    failure = None if result.status.value == "succeeded" else FAILURE_FROM_EXEC.get(
        result.terminal_error_code.value, "manipulation_pose_error")
    if failure is None and v.success_claimed is False:
        failure = "manipulation_pose_error"
    rec["failure_category"] = failure
    return finish(failure)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments/libero_object_pick_place.yaml")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--init-state", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/runs/dev")
    a = ap.parse_args()
    cfg = load_experiment(a.config)
    try:
        rec = run_episode(cfg, a.task_id, a.init_state, a.seed, a.out)
    except Exception:
        traceback.print_exc()
        raise
    print(f"{rec['episode_id']}: success={rec['success']} failure={rec['failure_category']} "
          f"sim_time={rec['sim_time_s']:.1f}s wall={rec['timing_s']['episode_total']:.1f}s")


if __name__ == "__main__":
    main()
