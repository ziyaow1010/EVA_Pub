"""One pass on the real cell: plan once, ground every move in the same image, execute the whole program in one go.

The stepwise agent (`spar.agent.SparAgent`) stops the arm at every segment, re-observes and re-grounds before
each move, verifies after each move and replans on a failure. Here:

    observe once -> plan once -> ground every pick/place in that observation -> compile them all
    -> one waypoint program: [above, pre-grasp, grasp] close [lift, carry, release pose] open [retreat ...] ... home
       (home is a joint move to the start joints: a straight line can end there with the wrist turned over)
    -> one observation at the end, every move verified against the first one

Waypoints between two gripper actions are queued on the controller and blended (`blend_radius_m`), so the arm
only comes to rest where the gripper acts. After closing, the finger gap says whether something is held: if not,
that object is skipped and the program goes on. No re-observation, no replanning, no retries.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from spar.agent import SparAgent
from spar.agent.core import _px
from spar.backends.xarm import T_to_pose_mm
from spar.geometry import invert_T, pose_to_T
from spar.perception.scene import estimate_table_z
from spar.skills import ContractError
from spar.types import (ErrorCode, ExecutionResult, ExecutionStatus, GeometryType, GroundingRequest,
                        GroundingStatus, SkillRequirements, to_jsonable)
from spar.verification import verify_pick_place
from spar_real.approval import describe_moves, has_gate, request_approval

BLEND_RADIUS_M = 0.02
SETTLE_TIMEOUT_S = 5.0
# 45 deg/s at 450 deg/s^2 preceded a joint 1 'voltage insufficient' fault (servo code 40, 2026-10-30)
HOME_JOINT_SPEED_RAD_S = np.radians(120)  # 2026-11-06: 180 -> 60 -> 120 (the joint maximum is 180)
HOME_JOINT_ACC_RAD_S2 = np.radians(100)


def _at_z(T: np.ndarray, z: float) -> np.ndarray:
    out = T.copy()
    out[2, 3] = z
    return out


def build_program(moves: List[Dict[str, Any]], T_home: np.ndarray) -> List[Tuple]:
    """Waypoint program for compiled pick_place commands, in order, starting and ending at T_home.

    moves: [{"pick": 4x4, "place": 4x4, "approach_clearance_m", "transport_clearance_m"}]
    Returns [("move", name, k, T, stop) | ("grip", name, k, close)]; `stop` = come to rest there (a gripper action
    follows), otherwise the waypoint is blended into the next one.
    """
    prog: List[Tuple] = []
    z_prev = T_home[2, 3]
    for k, m in enumerate(moves):
        Tp, Tq = m["pick"], m["place"]
        pre = Tp.copy()
        pre[:3, 3] = Tp[:3, 3] - Tp[:3, 2] * m["approach_clearance_m"]  # back off along the approach axis
        z_carry = max(Tp[2, 3], Tq[2, 3]) + m["transport_clearance_m"]
        prog += [("move", "above", k, _at_z(pre, max(pre[2, 3], z_prev)), False),
                 ("move", "pre_grasp", k, pre, False),
                 ("move", "grasp", k, Tp, True),
                 ("grip", "close", k, True),
                 ("move", "lift", k, _at_z(Tp, z_carry), False),
                 ("move", "carry", k, _at_z(Tq, z_carry), False),
                 ("move", "lower", k, Tq, True),
                 ("grip", "release", k, False),
                 ("move", "retreat", k, _at_z(Tq, z_carry), False)]
        z_prev = z_carry
    prog.append(("move", "home", len(moves), T_home, True))
    return prog


def settle(b, T: np.ndarray) -> float:
    """Position error once the arm is at rest. `set_position(wait=True)` has returned early on this cell
    (2026-10-30: 2.4 cm short of a pre-grasp, no controller error); wait until it really stops."""
    deadline = time.monotonic() + SETTLE_TIMEOUT_S
    err = float(np.linalg.norm(b.tcp_T_base()[:3, 3] - T[:3, 3]))
    while err > 0.003 and time.monotonic() < deadline:
        moving = b.arm.get_is_moving()
        time.sleep(0.02)
        err = float(np.linalg.norm(b.tcp_T_base()[:3, 3] - T[:3, 3]))
        if not moving and err > 0.003:
            break
    return err


def grip(b, close: bool, settle_s: float = 0.15, timeout_s: float = 3.0) -> float:
    """Close (stops on the object) or open; opening an already open gripper is skipped. Returns the gap once the
    fingers have stopped: `set_gripper_position(wait=True)` has returned before they moved (2026-10-30: a close
    read 84.8 mm), so the gap is read until it holds still for settle_s."""
    P = b.P
    open_w = (P.gripper_open_pulse - P.gripper_closed_pulse) * P.gripper_m_per_pulse
    if not close and b.gripper_width_m() > 0.95 * open_w:
        return b.gripper_width_m()
    if not b._allowed("close gripper" if close else "open gripper", None):
        return b.gripper_width_m()
    before = b.gripper_width_m()
    code = b.arm.set_gripper_position(P.gripper_closed_pulse if close else P.gripper_open_pulse, wait=True,
                                      speed=P.gripper_speed, timeout=P.gripper_timeout_s)
    if code != 0 and int(b.arm.error_code or 0) != 0:
        b._after_failed_command("gripper", code)
        return b.gripper_width_m()
    t0 = time.monotonic()
    w, still_since = b.gripper_width_m(), time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        time.sleep(0.05)
        w2 = b.gripper_width_m()
        moved_yet = abs(w2 - before) > 0.002 or (close and w2 < 0.9 * open_w) or (not close and w2 > 0.9 * open_w)
        if abs(w2 - w) > 0.0002 or not moved_yet:
            still_since = time.monotonic()
        w = w2
        if moved_yet and time.monotonic() - still_since >= settle_s:
            break
    b._moved_at = time.monotonic()
    return w


def joint_home(b, q_home, speed_rad_s: float, acc_rad_s2: float) -> int:
    """Joint move to the start joints (a straight line can arrive with the wrist turned over). Returns the code;
    -1 when motion is not allowed (not enabled, a fault, or refused by the operator)."""
    if not b._allowed("move home", None):
        return -1
    code = b.arm.set_servo_angle(angle=list(q_home), speed=speed_rad_s, mvacc=acc_rad_s2, is_radian=True,
                                 wait=True, timeout=60.0)
    b._moved_at = time.monotonic()
    if code != 0:
        b._after_failed_command("home", code)
    return code


class OnePassAgent(SparAgent):
    # before each grasp the wrist camera (when the cell has one) looks from above the planned grasp point, which is
    # moved to the middle of the object along the fingers' closing axis (the side camera's error, 2026-11-25)
    look_height_m = 0.22            # TCP height above the table for that look
    max_look_correction_m = 0.15    # a larger shift means another object was seen: keep the plan
    look_grasp_depth_m: Optional[float] = None  # set: the grasp's depth below the top seen there; None: as planned

    """`run()` as described in the module docstring; everything else (planner set-up, grounding) as SparAgent."""

    blend_radius_m = BLEND_RADIUS_M
    act_on_checks = True  # False: an empty grasp is only logged; the program runs on as written

    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        t0 = time.monotonic()
        tr: Dict[str, Any] = {"instruction": instruction, "task_id": task_id, "agent": "one_pass", "usage": {},
                              "timing_s": {}, "observations": {}, "attempts": [], "steps": [],
                              "claimed_success": False, "failure_category": None}
        obs = self._observe_for_planner()
        self.T_home = self.robot.tcp_T_base()
        self.q_home = list(self.robot.arm.get_servo_angle(is_radian=True)[1][:6])
        tr["home_tcp_xyz"] = self.T_home[:3, 3].round(4).tolist()
        tr["observations"]["initial"] = self.rec.save_observation(obs, "initial")
        tr["timing_s"]["observe_initial"] = time.monotonic() - t0

        t = time.monotonic()
        plan = self.planner.plan(task_id, instruction, obs)
        tr["timing_s"]["plan"] = time.monotonic() - t
        tr["plan"] = to_jsonable(plan)
        tr["model_versions"] = {"agent": plan.agent_id, "agent_model": plan.model_version}
        self._add_usage(tr, plan.usage or {"agent_calls": 1})
        calls = plan.ordered_skill_calls
        if plan.status != "ok" or not calls:
            return self._done(tr, t0, False,
                              "unsupported" if plan.status == "unsupported" else "relation_or_planning_error")
        q = {o.object_id: o for o in plan.object_queries}
        bad = [c.skill_name for c in calls if c.skill_name != "pick_place"]
        if bad:
            return self._done(tr, t0, False, "unsupported", f"skill {bad[0]} not executable yet")
        if any(c.semantic_targets["pick"] not in q or c.semantic_targets["place"] not in q for c in calls):
            return self._done(tr, t0, False, "relation_or_planning_error", "skill call references unknown ids")

        # ground and compile every move in the one observation
        t = time.monotonic()
        moves, steps = [], []
        for k, call in enumerate(calls):
            step, move = self._ground_and_compile(k, call, q, plan, obs, prompts, tr)
            steps.append(step)
            if move is not None:
                move["step"] = k
                moves.append(move)
        tr["timing_s"]["grounding"] = time.monotonic() - t
        tr["steps"] = steps
        if not moves:
            return self._done(tr, t0, False, steps[0].get("failure_category") or "manipulation_pose_error",
                              "no move could be compiled")

        # one program, executed in one go
        prog = build_program(moves, self.T_home)
        tr["program"] = [{"kind": p[0], "name": p[1], "step": moves[p[2]]["step"] if p[2] < len(moves) else None,
                          **({"xyz": p[3][:3, 3].round(4).tolist(), "stop": p[4]} if p[0] == "move" else
                             {"close": p[3]})} for p in prog]
        if has_gate(self.robot):
            request_approval(self.robot, describe_moves(
                self.robot, prog, "one_pass", targets=[f"{steps[m['step']]['pick']} -> {steps[m['step']]['place']}"
                                                       for m in moves]))
        t = time.monotonic()
        events, held, aborted = self._execute_looking(moves, estimate_table_z(obs), tr)
        tr["timing_s"]["execution"] = time.monotonic() - t
        tr["events"] = self.rec.write_events(events, "program")

        # one observation at the end; every move is verified against the first observation
        t = time.monotonic()
        obs_end = self.robot.observe()
        tr["observations"]["final"] = self.rec.save_observation(obs_end, "final")
        self.rec.save_overlay(obs_end.cameras["side"].rgb, {}, {}, "final")
        ok = ExecutionResult(ExecutionStatus.SUCCEEDED, ErrorCode.NONE, None, [], 0.0, 0.0, 0, 0)
        claims = []
        for m in moves:
            st = steps[m["step"]]
            if not held.get(m["step"]):
                st.update(claimed_success=False, failure_category=st.get("failure_category") or
                          ("grasp_failure" if m["step"] in held else "unreachable_or_collision"))
            else:
                v = verify_pick_place(obs, obs_end, m["pick_xyz"], m["pick_height_m"], m["table_z_m"],
                                      m["place_region"], ok)
                st["verification"] = to_jsonable(v)
                st["claimed_success"] = v.success_claimed
                st["failure_category"] = None if v.success_claimed is not False else "manipulation_pose_error"
        for st in steps:
            claims.append(st.get("claimed_success", False))
        tr["timing_s"]["verify"] = time.monotonic() - t
        if aborted:
            tr["failure_detail"] = aborted
        claimed = True if all(c is True for c in claims) else (False if any(c is False for c in claims) else None)
        failure = None if claimed is not False else next(
            (st["failure_category"] for st in steps if st.get("claimed_success") is False), "manipulation_pose_error")
        return self._done(tr, t0, claimed, failure)

    # ------------------------------------------------------------------------------------------------ grounding
    def _ground_and_compile(self, k, call, q, plan, obs, prompts, tr) -> Tuple[Dict[str, Any], Optional[Dict]]:
        pick_id, place_id = call.semantic_targets["pick"], call.semantic_targets["place"]
        step: Dict[str, Any] = {"step": k, "pick": pick_id, "place": place_id, "attempts": [],
                                "grasp_decision": {"strategy": call.grasp_strategy, "approach": call.approach,
                                                   "placement": call.placement, "grasp_point_px": call.grasp_point_px}}
        locator = self._make_locator(plan, pick_id, place_id, prompts, tr)
        if locator is None:
            step.update(claimed_success=False, failure_category="segmentation_error", detail="no target prompts")
            return step, None
        slot_of = {pick_id: "pick", place_id: "place"}
        queries = {"pick": q[pick_id], "place": q[place_id]}
        grounder = self._grounder(lambda req, cam_id, o: locator.locate(slot_of[req.object_id], q[req.object_id],
                                                                         o, cam_id), locator.source)
        p = self.cfg.perception

        def req(oid, gt):
            return GroundingRequest(q[oid].description, gt,
                                    SkillRequirements(gripper_max_width_m=self.cfg.robot.gripper_max_width_m),
                                    object_id=oid, view_preference=list(p.view_preference),
                                    max_observation_age_s=p.max_observation_age_s)

        reqs = {"pick": req(pick_id, GeometryType.GRASP_POSE), "place": req(place_id, GeometryType.SUPPORT_REGION)}
        reqs["pick"].skill_requirements.extra = {"grasp_strategy": call.grasp_strategy,
                                                 "grasp_point_px": call.grasp_point_px, "approach": call.approach}
        g = {s: grounder.ground(r, obs) for s, r in reqs.items()}
        step["grounding"] = {s: to_jsonable(v) for s, v in g.items()}
        cam = obs.cameras["side"]
        masks = {s: locator.locate(s, queries[s], obs)[0] for s in reqs}
        step["overlay"] = self.rec.save_overlay(
            cam.rgb, masks, {s: _px(cam, v.pose.position_m) for s, v in g.items() if v.pose is not None},
            f"grounding_s{k}")
        for s, v in g.items():
            if v.status != GroundingStatus.OK:
                step.update(claimed_success=False, failure_category="segmentation_error",
                            detail=f"{s}: {v.status.value} {v.message}")
                return step, None
        try:
            cmd = self.pick_place.compile(g, self.cfg.skills["pick_place"], self.cfg.robot.workspace_bounds_m)
        except ContractError as e:
            step.update(claimed_success=False, failure_category="manipulation_pose_error", detail=str(e))
            return step, None
        step["command"] = to_jsonable(cmd)
        gp = g["pick"]
        return step, {"pick": pose_to_T(cmd.key_poses["pick"]), "place": pose_to_T(cmd.key_poses["place"]),
                      "approach_clearance_m": cmd.parameters["approach_clearance_m"],
                      "transport_clearance_m": cmd.parameters["transport_clearance_m"],
                      "empty_grasp_width_m": cmd.parameters["empty_grasp_width_m"],
                      "pick_xyz": list(gp.pose.position_m[:2]) + [gp.quality_features.get("top_z_m",
                                                                                          gp.pose.position_m[2])],
                      "pick_height_m": gp.quality_features.get("height_m"),
                      "table_z_m": gp.quality_features.get("table_z_m", 0.0), "place_region": g["place"].region}

    # ------------------------------------------------------------------------------------------------ execution
    def _execute(self, prog, moves) -> Tuple[List[Dict], Dict[int, bool], Optional[str]]:
        """Run the program. Returns (events, {step: held after closing}, abort reason or None)."""
        b = self.robot
        arm, P = b.arm, b.P
        t0 = time.monotonic()
        events: List[Dict[str, Any]] = []
        held: Dict[int, bool] = {}
        skip: Optional[int] = None  # a step whose grasp came up empty: its remaining waypoints are left out
        grip(b, False)  # open before the first descent (skipped when already open)
        ev = lambda **kw: events.append({"t_s": round(time.monotonic() - t0, 3), **kw})  # noqa: E731

        for kind, name, k, *rest in prog:
            step = moves[k]["step"] if k < len(moves) else None
            if skip is not None and k == skip and name not in ("retreat",):
                continue
            if kind == "grip":
                close = rest[0]
                width = self._grip(close)
                ev(kind="grip", name=name, step=step, width_m=round(width, 4))
                if close:
                    held[step] = width > moves[k]["empty_grasp_width_m"]
                    if not held[step]:
                        ev(kind="check", name="empty_grasp", step=step)
                        if self.act_on_checks:
                            self._grip(False)
                            skip = k
                continue
            T, stop = rest
            if skip is not None and k == skip and name == "retreat":
                T = _at_z(moves[k]["pick"], T[2, 3])  # back up from the empty grasp instead
            if not b._in_workspace(T):
                ev(kind="error", name=name, step=step, reason="outside the workspace")
                return events, held, f"{name} of move {step} outside the workspace"
            if name == "home" and getattr(self, "q_home", None) is not None:
                code = joint_home(b, self.q_home, HOME_JOINT_SPEED_RAD_S, HOME_JOINT_ACC_RAD_S2)
                if code != 0:
                    return events, held, f"home: sdk code {code}, controller error {arm.error_code}"
                ev(kind="reached", name=name, step=step, pos_err_m=round(self._settle(T), 4))
                continue
            if not b._allowed("move", T):
                return events, held, b.fault or "motion not allowed"
            x, y, z, roll, pitch, yaw = T_to_pose_mm(T @ invert_T(b._T_ctrl_tcp))
            code = arm.set_position(x, y, z, roll, pitch, yaw, radius=None if stop else 1000 * self.blend_radius_m,
                                    speed=P.linear_speed_mm_s, mvacc=P.linear_acc_mm_s2, is_radian=True,
                                    wait=stop, timeout=60.0, motion_type=P.motion_type)
            if code != 0:
                b._moved_at = time.monotonic()
                b._after_failed_command(f"{name} of move {step}", code)
                ev(kind="error", name=name, step=step, code=code, controller_error=int(arm.error_code or 0))
                return events, held, f"{name} of move {step}: sdk code {code}, controller error {arm.error_code}"
            if stop:
                err = self._settle(T)
                b._moved_at = time.monotonic()
                ev(kind="reached", name=name, step=step, pos_err_m=round(err, 4))
            else:
                ev(kind="queued", name=name, step=step)
        return events, held, None

    def _settle(self, T: np.ndarray) -> float:
        return settle(self.robot, T)

    def _grip(self, close: bool) -> float:
        return grip(self.robot, close)

    # ------------------------------------------------------------------------------- wrist look before a grasp
    def _execute_looking(self, moves, table_z: float, tr) -> Tuple[List[Dict], Dict[int, bool], Optional[str]]:
        """Execute the moves one by one; before each grasp, look with the wrist camera and correct the grasp point
        (`_look_and_correct`). Unless the cell asks for it (`real.wrist_look`) and has a wrist camera: the whole
        program at once, as planned."""
        if not (self.cfg.real or {}).get("wrist_look") or "wrist" not in self.robot.mounts:
            return self._execute(build_program(moves, self.T_home), moves)
        events: List[Dict] = []
        held: Dict[int, bool] = {}
        for i, m in enumerate(moves):
            look = self._look_pose(m["pick"], table_z)
            ev, _, aborted = self._execute([("move", "look", 0, look, True)], [m])
            events += ev
            if aborted:
                return events, held, aborted
            corr = self._look_and_correct(m, table_z)
            tr["steps"][m["step"]]["wrist_look"] = corr
            events.append({"kind": "look", "name": "wrist", "step": m["step"], **corr})
            prog = build_program([m], self.T_home)
            if i < len(moves) - 1:
                prog = prog[:-1]  # home only after the last parcel
            prog = [x for x in prog if not (x[0] == "move" and x[1] == "above")]  # already above it
            ev, h, aborted = self._execute(prog, [m])
            events += ev
            held.update(h)
            if aborted:
                return events, held, aborted
        return events, held, None

    def _look_pose(self, T_pick: np.ndarray, table_z: float) -> np.ndarray:
        return wrist_look_pose(self.robot, T_pick, table_z + self.look_height_m)

    def _look_and_correct(self, m: Dict[str, Any], table_z: float) -> Dict[str, Any]:
        """Move m["pick"] as `wrist_correction` says; the carry height stays. Returns what was done."""
        T = m["pick"]
        Tn, rec = wrist_correction(self.robot, T, table_z, self.max_look_correction_m, self.look_grasp_depth_m,
                                   self.cfg.perception.finger_table_clearance_m)
        if Tn is not None:
            m["pick"] = Tn
            z_carry = max(T[2, 3], m["place"][2, 3]) + m["transport_clearance_m"]
            m["transport_clearance_m"] = z_carry - max(Tn[2, 3], m["place"][2, 3])
        return rec


# ------------------------------------------------------------------------------------ wrist look before a grasp
def wrist_look_pose(b, T_grasp: np.ndarray, z: float) -> np.ndarray:
    """The grasp's orientation at TCP height z, with the wrist camera's lens straight above the grasp point (or the
    TCP above it when that pose is outside the workspace)."""
    Xc = b.mounts["wrist"].T_parent_camera
    T = T_grasp.copy()
    off = T_grasp[:3, :3] @ (b.T_flange_tcp[:3, :3].T @ (Xc[:3, 3] - b.T_flange_tcp[:3, 3]))
    T[:2, 3] = T_grasp[:2, 3] - off[:2]
    T[2, 3] = z
    return T if b._in_workspace(T) else _at_z(T_grasp, z)


def wrist_correction(b, T: np.ndarray, table_z: Optional[float], max_shift_m: float,
                     grasp_depth_m: Optional[float] = None, finger_clearance_m: float = 0.015):
    """With the arm at rest above a grasp: the wrist camera's points of the object under the grasp point (connected
    within 1.2 cm, above the table), and the grasp moved to the object's middle along the fingers' closing axis;
    with grasp_depth_m also to that depth below the object's top seen there. Returns (corrected 4x4 or None, record)."""
    from scipy.spatial import cKDTree
    from spar.perception.scene import _base_points_image
    g = T[:3, 3].copy()
    c = T[:3, 1].copy()  # tool y: the fingers' closing axis
    c[2] = 0.0
    c /= np.linalg.norm(c) + 1e-12
    try:
        obs = b.observe()
        cam = obs.cameras["wrist"]
        if table_z is None:
            table_z = estimate_table_z(obs)
    except Exception as e:  # noqa: BLE001
        return None, {"corrected": False, "why": f"no wrist image: {e}"}
    pts = _base_points_image(cam).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(1)]
    pts = pts[(pts[:, 2] > table_z + 0.015) & (pts[:, 2] < table_z + 0.20)
              & (np.linalg.norm(pts[:, :2] - g[:2], axis=1) < 0.25)]
    if len(pts) < 50:
        return None, {"corrected": False, "why": f"{len(pts)} object points under the wrist camera"}
    pts = pts[:: max(1, len(pts) // 6000)]
    tree = cKDTree(pts[:, :2])
    seed = int(np.argmin(np.linalg.norm(pts[:, :2] - g[:2], axis=1)))
    if np.linalg.norm(pts[seed, :2] - g[:2]) > 0.06:
        return None, {"corrected": False, "why": "no object within 6 cm of the planned grasp point"}
    mask = np.zeros(len(pts), bool)
    mask[seed] = True
    front = [seed]
    while front:
        nb = {j for i in front for j in tree.query_ball_point(pts[i, :2], 0.012)}
        front = [j for j in nb if not mask[j]]
        mask[front] = True
    par = pts[mask]
    s = (par[:, :2] - g[:2]) @ c[:2]
    lo, hi = np.percentile(s, [2, 98])
    shift = 0.5 * (lo + hi)
    new = g.copy()
    new[:2] = g[:2] + shift * c[:2]
    near = par[np.abs((par[:, :2] - new[:2]) @ c[:2]) < 0.03]
    top = float(np.percentile(near[:, 2], 90)) if len(near) >= 20 else float(np.percentile(par[:, 2], 90))
    if grasp_depth_m is not None:
        new[2] = max(top - grasp_depth_m, table_z + finger_clearance_m)
    rec = {"planned_xyz": g.round(4).tolist(), "width_along_closing_m": round(float(hi - lo), 3),
           "shift_along_closing_m": round(float(shift), 3), "top_z": round(top, 4), "n_points": int(len(par))}
    if np.linalg.norm(new - g) > max_shift_m:
        return None, {"corrected": False, "why": f"correction {np.linalg.norm(new - g):.3f} m is too large", **rec}
    Tn = T.copy()
    Tn[:3, 3] = new
    if not b._in_workspace(Tn):
        return None, {"corrected": False, "why": "corrected grasp outside the workspace", **rec}
    return Tn, {"corrected": True, "corrected_xyz": new.round(4).tolist(), **rec}
