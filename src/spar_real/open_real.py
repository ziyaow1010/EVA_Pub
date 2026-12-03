"""The open agent (`spar.open.OpenAgent`, v9.1) on the real cell.

Perception, triage, knowledge, the step calls and the rounds are the open agent's own. What differs on this cell:

- Execution. The simulator runner servoes in 1-second windows and treats "no more progress" as contact. On the
  xArm each window would time out and stop the arm. Here every waypoint is one controller move: transit
  waypoints (`precision: coarse`, no gripper change) are queued and blended into the next one; the arm comes to
  rest only at `fine` waypoints, where the gripper acts, and at the end. The log has the open agent's format.
- Contact. There is no force sensing: no move is ended by resistance. `until_blocked` moves go to `position_m`
  and stop there; pressing into something trips the controller's collision protection, which latches a fault and
  ends the task. The system prompt says so.
- Robot. A 6-joint UFACTORY 850; the prompt's robot description is adjusted.
- Return to the start pose after each round is a joint move to the start joints (a straight line can arrive with
  the wrist turned over); the gripper keeps its state, as in simulation.
- Knowledge. The library is the open agent's plus the real cell's entries in `spar_real/knowledge/` (the same
  format: general manipulation know-how, never a task's recipe); triage picks from both.
- One pass (`open_agent.one_pass`): the model is told it gets one answer, plans the whole task in it, the
  program runs once as written (grip and blocking checks are logged, never acted on; only a controller fault
  stops it) and the episode ends without another model call (claim: not verified).
- Measurement. Every measured point also carries `ray_at_table_m` and, for thin parts, `nearest_surface_xyz_m`
  (`spar_real.measure`): glass and thin dark parts have no reliable depth of their own.
"""
from __future__ import annotations

import logging
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import spar.open.agent as open_agent
import spar.open.knowledge as open_knowledge
from spar.agent.core import _px
from spar.backends.xarm import T_to_pose_mm
from spar.geometry import invert_T, make_T
from spar.open import OpenAgent
from spar.open.program import EXEC_PARAMS, PRECISION, Waypoint
from spar.skills.base import Execution
from spar_real.approval import describe, has_gate, request_approval
from spar_real.measure import real_measure_point
from spar_real.onepass import BLEND_RADIUS_M, HOME_JOINT_ACC_RAD_S2, HOME_JOINT_SPEED_RAD_S, grip, joint_home, settle

log = logging.getLogger("spar_real.open")

REAL_LIB_DIR = Path(__file__).parent / "knowledge"
REAL_EMPTY_GRASP_WIDTH_M = 0.0005  # an empty gripper reads 0 or below; a squeezed cup rim read 1 mm
_OPEN_LIBRARY = open_knowledge.load_library  # kept before any swap: the run replaces the module's name


@lru_cache(maxsize=1)
def real_library() -> Dict[str, open_knowledge.Entry]:
    """The open agent's knowledge library plus the real cell's entries (same ids are not allowed)."""
    lib = dict(_OPEN_LIBRARY())
    for path in sorted(REAL_LIB_DIR.glob("*.md")):
        if path.stem in lib:
            raise ValueError(f"real knowledge entry {path.stem} would replace the open agent's own")
        lib[path.stem] = open_knowledge._parse(path)
    return lib

ROBOT_NOTE = (
    "THIS ROBOT\n"
    "A UFACTORY 850 (6 joints) with the xArm parallel-jaw gripper, on a real table. It cannot feel contact: no "
    "move is ever ended by resistance, so stopped_by_resistance is always false. An until_blocked move goes to "
    "position_m and stops there: give the expected stop as accurately as you can, and do not plan to press a part "
    "hard against its end stop. Pushing into something rigid trips the arm's collision protection, which stops "
    "the whole task. Transit waypoints with precision 'coarse' are blended into the next one (the arm does not "
    "stop there); the arm stops at 'fine' waypoints and wherever the gripper acts. The fingertips (the tool point) "
    "are 18.2 cm below the flange. Every measured point also carries ray_at_table_m (where the camera ray "
    "through it meets the table) and, on thin parts, nearest_surface_xyz_m: glass and thin dark parts have no "
    "reliable depth of their own."
)


STAGE_NOTE = (
    "ONE STAGE PER ROUND\n"
    "On this robot, write a program for the next stage of the task only, not for everything that remains: one "
    "part moved (a drawer or door opened or closed, a knob turned) or one object carried, ending with the gripper "
    "open and clear of what it handled. The arm then returns to its start pose, and in the next round you see and "
    "measure the result before planning the next stage. Set task_done only when the whole task is done."
)


ONE_PASS_NOTE = (
    "ONE PASS\n"
    "You get one answer and the robot runs it once; nothing is looked at or planned again afterwards. Write the "
    "complete program for the whole task now: every object and every step the instruction names, in order. Use "
    "the object table, the image and the knowledge; ask for measurements only if a number the program cannot do "
    "without is missing."
)


class RealOpenAgent(OpenAgent):
    blend_radius_m = BLEND_RADIUS_M

    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        self.q_home = list(self.robot.arm.get_servo_angle(is_radian=True)[1][:6])
        # OpenAgent.run reaches these through module-level names; on this cell, for the length of the run: this
        # class's runner, the measurement with its extras, and the library with the real cell's entries
        swaps = [(open_agent, "run_program", self.run_program), (open_agent, "measure_point", real_measure_point),
                 (open_agent, "load_library", real_library), (open_knowledge, "load_library", real_library)]
        saved = [(m, n, getattr(m, n)) for m, n, _ in swaps]
        for m, n, f in swaps:
            setattr(m, n, f)
        try:
            tr = super().run(instruction, task_id, prompts)
        finally:
            for m, n, f in saved:
                setattr(m, n, f)
        if tr.get("one_pass_ended"):  # it ran once and was not looked at again: no claim either way
            tr["claimed_success"], tr["failure_category"] = None, None
        return tr

    def _system(self, grid, steps_left) -> str:
        text = super()._system(grid, steps_left).replace("The robot is a 7-joint arm", "The robot is a 6-joint arm")
        text += "\n\n" + ROBOT_NOTE
        if self.opt.get("stage_by_stage"):  # observe and check after every stage instead of one program for all
            text += "\n\n" + STAGE_NOTE
        if self.opt.get("one_pass"):  # plan once, run once, end
            text += "\n\n" + ONE_PASS_NOTE
        return text

    def _plan_round(self, instruction, obs, view, prev, rnd, tr):
        """One pass: after the program has run, the episode ends without another model call (the round's
        observation is still recorded); the claim is then 'not verified'."""
        if self.opt.get("one_pass") and prev is not None:
            tr["one_pass_ended"] = True
            return {"task_done": True, "status": "ok", "assessment": "one pass: ran once, not checked",
                    "measure": [], "waypoints": []}, None
        step, program = super()._plan_round(instruction, obs, view, prev, rnd, tr)
        self._planned = (obs, step, rnd)  # what the approval of this program shows (spar_real.approval)
        return step, program

    # ----------------------------------------------------------------------------------------------- execution
    def run_program(self, robot, wps: List[Waypoint], start_closed: bool = False,
                    params: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], Execution, bool]:
        """`spar.open.program.run_program` for the xArm. Returns (log, execution, closed), same log entries."""
        # an empty xArm Gripper reads 0 or below; a pinched mug wall reads 2-3 mm, a squeezed cup rim 1 mm (the
        # simulator's 4 mm, and then 1.5 mm, called those empty, 2026-11-02/03)
        b, P = robot, dict(EXEC_PARAMS, empty_grasp_width_m=REAL_EMPTY_GRASP_WIDTH_M, **(params or {}))
        ex = Execution(b, P)
        closed, log, aborted = start_closed, [], ""
        holding = False
        looks = self._grasp_columns(wps, start_closed) if "wrist" in b.mounts else {}
        if has_gate(b):
            request_approval(b, self._plan_to_approve(b, wps, looks, start_closed))
        for i, w in enumerate(wps):
            if i in looks and not aborted and not b.fault and b._motion_enabled:
                entry = self._wrist_look(b, wps, *looks[i], ex)
                log.append(entry)
                if b.fault:
                    aborted = f"aborted: {b.fault}"
            if aborted or b.budget_exhausted():
                log.append({"name": w.name, "skipped": aborted or b.fault or "step budget exhausted"})
                continue
            T = make_T(w.R, w.position_m)
            want = w.gripper_after_arrival == "closed"
            last = i == len(wps) - 1
            stop = last or want != closed or w.precision == "fine" or w.until_blocked
            entry: Dict[str, Any] = {"name": w.name}
            if w.until_blocked:
                entry.update(until_blocked=True, stopped_by_resistance=False,
                             note="this robot cannot feel a stop: the move went to position_m")
            if not b._in_workspace(T) or not b._allowed("move", T):
                entry.update(reached=False, note="refused before moving (workspace or operator)")
                aborted = b.fault or f"aborted: {w.name} was refused"
                log.append(entry)
                continue
            x, y, z, roll, pitch, yaw = T_to_pose_mm(T @ invert_T(b._T_ctrl_tcp))
            ex.event(w.name, "phase_start", target=list(w.position_m), blended=not stop)
            t = time.monotonic()
            code = b.arm.set_position(x, y, z, roll, pitch, yaw, radius=None if stop else 1000 * self.blend_radius_m,
                                      speed=b.P.linear_speed_mm_s, mvacc=b.P.linear_acc_mm_s2, is_radian=True,
                                      wait=stop, timeout=60.0, motion_type=b.P.motion_type)
            if code != 0:
                b._moved_at = time.monotonic()
                b._after_failed_command(f"move to {w.name}", code)  # unreachable: cleared; anything else: fault
                ok = False
            elif stop:
                err = settle(b, T)
                b._moved_at = time.monotonic()
                ok = err <= PRECISION[w.precision][0]
            else:
                ok, err = True, None
            steps = int(np.ceil((time.monotonic() - t) / b.control_period_s))
            ex.event(w.name, "phase_end", reached=ok, steps=steps, blended=not stop)
            if stop or code != 0:
                cur = b.tcp_T_base()[:3, 3]
                entry.update(reached=bool(ok), steps=steps, tool_position_m=cur.round(3).tolist(),
                             position_error_m=round(float(np.linalg.norm(cur - T[:3, 3])), 3))
                if not w.until_blocked:
                    entry["stopped_by_resistance"] = False
            else:
                entry.update(reached=True, blended=True)
            entry["gripper_during_move"] = "closed" if closed else "open"
            # one pass runs the program as written: the checks below are logged, never acted on; only a
            # controller fault (or a refused, out-of-workspace pose, above) stops it
            checks = not getattr(self, "opt", {}).get("one_pass")
            if b.fault:
                aborted = f"aborted: {b.fault}"
            elif not ok and w.if_blocked == "abort" and checks:
                aborted = f"aborted: {w.name} was not reached"
            if closed and stop:
                gap = b.gripper_width_m()
                entry["finger_gap_on_arrival_m"] = round(float(gap), 3)
                if holding and gap <= P["empty_grasp_width_m"]:
                    entry["lost_grip"] = True
                    if checks:
                        aborted = f"aborted: the grip was lost during the move to {w.name} (fingers closed on nothing)"
            if want != closed and not aborted:
                width = grip(b, want)
                ex.event(w.name, "gripper", close=want, width_m=width)
                closed = want
                entry["gripper_now"] = "closed" if closed else "open"
                entry["finger_gap_after_m"] = round(float(width), 3)
                holding = False
                if closed:
                    entry["something_between_fingers"] = bool(width > P["empty_grasp_width_m"])
                    if w.must_hold and not entry["something_between_fingers"] and checks:
                        aborted = f"aborted: nothing between the fingers after closing at {w.name}"
                    holding = w.must_hold and entry["something_between_fingers"]
            log.append(entry)
        # back to the start joints (refused when motion is not enabled); the agent's own go_home then finds the arm
        # already there
        if not b.fault and b._motion_enabled:
            if b.arm.get_is_moving():
                settle(b, make_T(wps[-1].R, wps[-1].position_m))
            ex.event("home", "phase_end", reached=joint_home(b, self.q_home, HOME_JOINT_SPEED_RAD_S,
                                                            HOME_JOINT_ACC_RAD_S2) == 0)
        return log, ex, closed

    def _plan_to_approve(self, b, wps: List[Waypoint], looks, start_closed: bool) -> Dict[str, Any]:
        """The program as `spar_real.approval` shows it: the looks, the waypoints, the gripper changes, home."""
        from spar_real.onepass import wrist_look_pose
        items, closed = [], start_closed
        for i, w in enumerate(wps):
            T = make_T(w.R, w.position_m)
            if i in looks:
                g = wps[looks[i][0]]
                Tg = make_T(g.R, g.position_m)
                items.append((f"腕部相机看 {g.name}", wrist_look_pose(b, Tg, Tg[2, 3] + self.LOOK_ABOVE_GRASP_M), None))
            want = w.gripper_after_arrival == "closed"
            items.append((w.name, T, None if want == closed else "close" if want else "open"))
            closed = want
        items.append(("home（关节运动回起点）", getattr(self, "T_home", None), None))
        obs, step, rnd = getattr(self, "_planned", (None, None, None))
        extra: Dict[str, Any] = {}
        if step is not None:
            extra["says"] = step.get("strategy") or step.get("assessment")
        if obs is not None:
            cam = obs.cameras["side"]
            marks = {w.name: _px(cam, w.position_m) for w in wps}
            name = self.rec.save_overlay(cam.rgb, {}, marks, f"plan_r{rnd['round']}")
            extra["overlay"] = str(self.rec.dir / name) if name else None
        plan = describe(b, "open", items, **extra)
        if looks:
            plan["warnings"].append(f"抓取前腕部相机会再看一次，抓取点最多水平移动 "
                                    f"{100 * self.MAX_LOOK_CORRECTION_M:.0f} cm")
        return plan

    # ------------------------------------------------------------------------------- wrist look before a grasp
    LOOK_ABOVE_GRASP_M = 0.20    # TCP height of the look above the grasp waypoint
    MAX_LOOK_CORRECTION_M = 0.15

    @staticmethod
    def _grasp_columns(wps: List[Waypoint], start_closed: bool) -> Dict[int, Tuple[int, List[int]]]:
        """{index where the descent to a grasp starts: (index of the grasp, indices moved with it)}. The grasp is
        the waypoint that closes the gripper; moved with it are the waypoints straight above it (within 3 cm
        horizontally) just before it and after it, up to the next gripper change."""
        out, closed = {}, start_closed
        for g, w in enumerate(wps):
            want = w.gripper_after_arrival == "closed"
            if want and not closed:
                xy = np.asarray(w.position_m[:2])
                col, i = [g], g - 1
                while i >= 0 and np.linalg.norm(np.asarray(wps[i].position_m[:2]) - xy) < 0.03 \
                        and wps[i].gripper_after_arrival != "closed":
                    col.insert(0, i)
                    i -= 1
                j = g + 1
                while j < len(wps) and np.linalg.norm(np.asarray(wps[j].position_m[:2]) - xy) < 0.03 \
                        and wps[j].gripper_after_arrival == "closed":
                    col.append(j)
                    j += 1
                out[col[0]] = (g, col)
            closed = want
        return out

    def _wrist_look(self, b, wps: List[Waypoint], g: int, col: List[int], ex) -> Dict[str, Any]:
        """Look at the grasp of wps[g] with the wrist camera from above it and move the waypoints `col` by the
        correction (horizontally: the program's heights stay)."""
        from spar_real.onepass import wrist_correction, wrist_look_pose
        Tg = make_T(wps[g].R, wps[g].position_m)
        T = wrist_look_pose(b, Tg, Tg[2, 3] + self.LOOK_ABOVE_GRASP_M)
        entry: Dict[str, Any] = {"name": f"wrist look before {wps[g].name}"}
        if not b._in_workspace(T) or not b._allowed("move", T):
            entry.update(corrected=False, why="look pose refused (workspace)")
            return entry
        x, y, z, roll, pitch, yaw = T_to_pose_mm(T @ invert_T(b._T_ctrl_tcp))
        ex.event(entry["name"], "phase_start", target=T[:3, 3].tolist(), blended=False)
        code = b.arm.set_position(x, y, z, roll, pitch, yaw, speed=b.P.linear_speed_mm_s, mvacc=b.P.linear_acc_mm_s2,
                                  is_radian=True, wait=True, timeout=60.0, motion_type=b.P.motion_type)
        if code != 0:
            b._moved_at = time.monotonic()
            b._after_failed_command(entry["name"], code)
            entry.update(corrected=False, why=f"look pose not reached (code {code})")
            return entry
        settle(b, T)
        b._moved_at = time.monotonic()
        Tn, rec = wrist_correction(b, Tg, None, self.MAX_LOOK_CORRECTION_M)
        entry.update(rec)
        if Tn is not None:
            d = Tn[:3, 3] - Tg[:3, 3]
            d[2] = 0.0
            for i in col:
                wps[i].position_m = (np.asarray(wps[i].position_m, float) + d).tolist()
            entry["moved_waypoints"] = [wps[i].name for i in col]
        ex.event(entry["name"], "phase_end", reached=True, corrected=bool(Tn is not None))
        log.info("wrist look before %s: %s", wps[g].name, rec)
        return entry

