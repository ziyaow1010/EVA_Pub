"""The open agent (`spar.open.OpenAgent`, v9.1) on the real cell.

Perception, triage, knowledge, the step calls and the rounds are the open agent's own. What differs on this cell:

- Execution. The simulator runner servoes in 1-second windows and treats "no more progress" as contact. On the
  xArm each window would time out and stop the arm. Here every waypoint is one controller move: transit
  waypoints (`precision: coarse`, no gripper change) are queued and blended into the next one; the arm comes to
  rest only at `fine` waypoints, where the gripper acts, and at the end. The log has the open agent's format.
- Contact. There is no force sensing: no move is ended by resistance. `until_blocked` moves go to `position_m`
  and stop there; pressing into something trips the controller's collision protection, which latches a fault and
  ends the task. The system prompt says so.
- Robot. The prompt's robot description is the cell's: `real.robot_note` (the arm and gripper, in words), with
  the joint count, the tool point's distance from the flange and the fingers' opening from the config (the
  UFACTORY 850's when the cell does not say).
- Return to the start pose after each round is a joint move to the start joints (a straight line can arrive with
  the wrist turned over); the gripper keeps its state, as in simulation.
- Knowledge. The library is the open agent's plus the real cell's entries in `spar_real/knowledge/` and in the
  cell's `real.knowledge_dirs` (the same format: general manipulation know-how, object-relative, never a scene's
  coordinates); triage picks from all of them.
- One pass (`open_agent.one_pass`): the model is told it gets one answer, plans the whole task in it, the
  program runs once as written (grip and blocking checks are logged, never acted on; only a controller fault
  stops it) and the episode ends without another model call (claim: not verified).
- Look before grasp (`open_agent.look_before_grasp`): before each top-down grasp the arm stops above it and the
  grasp point is re-aimed with the wrist camera at where the object is now (`spar_real.look`): objects moved by
  an earlier grasp are still found. Measurement only; the program is otherwise run as written.
- Measurement. Every measured point also carries `ray_at_table_m` and, for thin parts, `nearest_surface_xyz_m`
  (`spar_real.measure`): glass and thin dark parts have no reliable depth of their own. On a thin part the
  nearest surface is the point's xyz_m; the plain value behind it is kept as background_xyz_m.
"""
from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import spar.open.agent as open_agent
import spar.open.knowledge as open_knowledge
import spar.open.measure as open_measure
from spar.perception.grounding import min_area_rect_axes
from spar.agent.core import _px
from spar.backends.xarm import T_to_pose_mm
from spar.config import resolve_path
from spar.geometry import invert_T, make_T
from spar.open import OpenAgent
from spar.open.program import EXEC_PARAMS, PRECISION, Waypoint
from spar.skills.base import Execution
from spar.perception.scene import estimate_table_z
from spar_real.approval import describe, has_gate, request_approval
from spar_real.look import MAX_SHIFT_M, centre_on_top, relocate_grasp
from spar_real.measure import real_measure_point
from spar_real.onepass import BLEND_RADIUS_M, HOME_JOINT_ACC_RAD_S2, HOME_JOINT_SPEED_RAD_S, grip, joint_home, settle

FLOOR_RAISE_MAX_M = 0.05   # a waypoint at most this far below the workspace floor is raised to it, not rejected


def _validate_raising_to_floor(raw, R_nominal, workspace, *args, **kwargs):
    """`spar.open.program.validate_program`, except that a waypoint below the workspace floor by at most
    FLOOR_RAISE_MAX_M is raised to the floor instead of rejected. The floor is the TCP's lowest safe height, so the
    raised waypoint is as safe as any other. A rejection costs a whole model call (13 s on 2026-12-09, a grasp at
    -0.193 under a -0.179 floor) for the same result."""
    lo = float(workspace["z"][0])
    for w in raw or []:
        try:
            z = float(w["position_m"][2])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if lo - FLOOR_RAISE_MAX_M <= z < lo:
            w["position_m"] = list(w["position_m"][:2]) + [lo]
            w["raised_to_floor_from_z"] = z
    wps, problems = _validate_program(raw, R_nominal, workspace, *args, **kwargs)
    return wps, problems + off_table_problems(raw)


# The table's outline in the base frame (xy, a margin inside its edges): every waypoint stays over it. The workspace
# box is axis-aligned, the Atlanta booth table's +y edge runs diagonally, and the box reached over the floor there:
# 2026-12-10 a corn parked at (0.30, 0.08) fell off that edge. Set per scene in configs/real (`table_xy_m`).
TABLE_XY: Optional[List[List[float]]] = None


def _inside(poly, x, y) -> bool:
    inside, n = False, len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def off_table_problems(raw) -> List[str]:
    if not TABLE_XY:
        return []
    out = []
    for i, w in enumerate(raw or []):
        try:
            x, y = float(w["position_m"][0]), float(w["position_m"][1])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if not _inside(TABLE_XY, x, y):
            out.append(f"waypoint {i} ({w.get('name', '')}): ({x:.3f}, {y:.3f}) is not over the table; the table's "
                       f"outline (base xy, with a margin) is {TABLE_XY}. Keep every waypoint, and any object set "
                       f"down, over it")
    return out


_validate_program = open_agent.validate_program
open_agent.validate_program = _validate_raising_to_floor

ROUND_MIN_DEPTH_OF_RADIUS = 0.5  # the visible part of a round thing is at least this deep (in radii) across its narrow side


def _round_axis_of_a_body(op, table_z):
    """`_round_axis`, refused when the visible part is a thin curved body rather than part of a round thing. One
    view of a can, cup or bowl shows at least its near half, whose narrow extent is about a radius; a curved
    eggplant (2.8 cm wide) fitted a 17 cm circle on 2026-12-10 and its centre was moved 7 cm off the eggplant."""
    rnd = _round_axis_orig(op, table_z)
    if rnd is None:
        return None
    pts = op[np.isfinite(op).all(1)]
    pts = pts[pts[:, 2] > table_z + 0.008][:, :2]
    rect = min_area_rect_axes(pts) if len(pts) >= 10 else None
    if rect is not None:
        pr = (pts - pts.mean(0)) @ rect[0]
        narrow = float(np.percentile(pr, 98) - np.percentile(pr, 2))
        if narrow < ROUND_MIN_DEPTH_OF_RADIUS * rnd["radius"]:
            return None
    return rnd


_round_axis_orig = open_measure._round_axis
open_measure._round_axis = _round_axis_of_a_body

REAL_LIB_DIR = Path(__file__).parent / "knowledge"
REAL_EMPTY_GRASP_WIDTH_M = 0.0005  # an empty gripper reads 0 or below; a squeezed cup rim read 1 mm
PLACE_LOOK_ABOVE_M = 0.15  # before a pick, the empty hand looks down from this far above the place it will put it
FOLLOW_PLACE_R_M = 0.02
CENTRE_TOL_M = 0.003       # looks repeat (moving over the middle each time) until the middle moves less than this
MAX_LOOKS = 3
SOLID_TOP_MAX_M = 0.12     # a solid top up to this long is a block: its grasp goes over its middle
PLACE_RELOOK_ABOVE_M = 0.10  # the repeated looks at a place come from this far above it
RELEASE_CLEAR_M = 0.006    # a placed object lets go this far above the top seen under it (when not felt)
FEEL_START_ABOVE_M = 0.015 # a felt release starts this far above where the held object should meet the top
PEN_TOUCH_ABOVE_M = 0.02   # a held pen's first touch starts this far above the model's pen-down height (5 cm: the torques drifted over the long descent and "felt" the board 1.4 cm above it, 2026-12-09)
PEN_TOUCH_RANGE_M = 0.05   # and comes down at most this far (that height is from the cameras: a cm or two off)
PEN_LIFT_M = 0.006         # a point this far above the lowest point near it lifts the pen
PEN_ESTIMATE_FILE = "outputs/draw/pen_contact_estimate.json"  # measured after the last grip: start from it
PEN_ESTIMATE_ABOVE_M = 0.025  # the pen's length from the image is good to about 6 mm
PEN_ESTIMATE_RANGE_M = 0.05
PEN_KNOWN_ABOVE_M = 0.015  # the same pen on a board touched before: start this far above the highest touch
PEN_KNOWN_RANGE_M = 0.03
PEN_REGRIP_ABOVE_M = 0.04  # the gripper opened or closed since (another pen, or regripped): its length changed
PEN_REGRIP_RANGE_M = 0.08
FEEL_RANGE_M = 0.03        # and comes down at most this far, at 2 mm/s, watching the joint torques  # was 0.05: a process killed mid-descent leaves the arm pushing to this floor (2026-12-05 stall)
MAX_RELEASE_CHANGE_M = 0.10   # waypoints this close (xy) to a looked-at place: its hover, its descent, its retreat
FOLLOW_GRASP_R_M = 0.015  # waypoints this close (xy) to a planned grasp are a lift from it: they follow its correction
_OPEN_LIBRARY = open_knowledge.load_library  # kept before any swap: the run replaces the module's name


@lru_cache(maxsize=8)
def real_library(extra_dirs: Tuple[str, ...] = ()) -> Dict[str, open_knowledge.Entry]:
    """The open agent's knowledge library plus the real cell's entries and those in extra_dirs (a cell's own, e.g.
    x5_cell/skills). Ids must not repeat."""
    lib = dict(_OPEN_LIBRARY())
    for d in (REAL_LIB_DIR, *[resolve_path(x) for x in extra_dirs]):
        for path in sorted(Path(d).glob("*.md")):
            if path.stem in lib:
                raise ValueError(f"knowledge entry {path} would replace another with the id {path.stem}")
            lib[path.stem] = open_knowledge._parse(path)
    return lib


def robot_note(cfg, b) -> str:
    """THIS ROBOT for the prompt: the cell's words for its arm and gripper (`real.robot_note`), and its numbers."""
    real = _real(cfg)
    words = real.get("robot_note") or "A UFACTORY 850 with the xArm parallel-jaw gripper."
    text = "THIS ROBOT\n" + words.strip() + f" {_joints(cfg)} joints."
    P, T = getattr(b, "P", None), getattr(b, "T_flange_tcp", None)
    if P is not None and T is not None:
        open_mm = 1000 * float(P.gripper_open_pulse - P.gripper_closed_pulse) * float(P.gripper_m_per_pulse)
        text += (f" The fingers open {open_mm:.0f} mm; the tool point (the closed fingertips) is "
                 f"{100 * float(T[2, 3]):.1f} cm below the flange.")
    return text + " " + ROBOT_NOTE


def _real(cfg) -> Dict[str, Any]:
    return (getattr(cfg, "real", None) or {}) if cfg is not None else {}


def _joints(cfg) -> int:
    return len((_real(cfg).get("home") or {}).get("joints_deg") or []) or 6

ROBOT_NOTE = (
    "It stands at a real table. It cannot feel contact: no "
    "move is ever ended by resistance, so stopped_by_resistance is always false. An until_blocked move goes to "
    "position_m and stops there: give the expected stop as accurately as you can, and do not plan to press a part "
    "hard against its end stop. Pushing into something rigid trips the arm's collision protection, which stops "
    "the whole task. Transit waypoints with precision 'coarse' are blended into the next one (the arm does not "
    "stop there); the arm stops at 'fine' waypoints and wherever the gripper acts. Every measured point also carries ray_at_table_m (where the camera ray "
    "through it meets the table) and, on thin parts, nearest_surface_xyz_m: glass and thin dark parts have no "
    "reliable depth of their own. When a nearer surface lies in front of the background, xyz_m already is that "
    "nearer surface and background_xyz_m is the value behind it."
)


STAGE_NOTE = (
    "ONE STAGE PER ROUND\n"
    "On this robot, write a program for the next stage of the task, ending with the gripper open and clear of what "
    "it handled. The arm then returns to its start pose, and in the next round you see and measure the result "
    "before planning the next stage. A stage is everything that can be planned from the image you have now: "
    "several objects carried one after another (each picked, carried and released) are one stage when none of "
    "them stands on, in or in the way of another's grasp or goal; put them all in one program, in an order where "
    "the arm never passes low over one still to be moved. A step that depends on the outcome of an earlier one (a "
    "drawer opened before something is put in it, a lid off before pouring, a stack built up) starts a new stage. "
    "In the next round, redo only what did not come out right. Set task_done only when the whole task is done."
)


ONE_PASS_NOTE = (
    "ONE PASS\n"
    "You get one answer and the robot runs it once; nothing is looked at or planned again afterwards. Write the "
    "complete program for the whole task now: every object and every step the instruction names, in order. Use "
    "the object table, the image and the knowledge; ask for measurements only if a number the program cannot do "
    "without is missing."
)


LOOK_NOTE = (
    "LOOK BEFORE EACH GRASP\n"
    "Before every grasp from straight above, the arm stops at the waypoint before it, the wrist camera looks down, "
    "and the grasp point is moved to where the object is now (at most 8 cm sideways; its height is kept 1-3 cm "
    "below the surface seen there). So give each top-down grasp a hover waypoint 8-20 cm straight above it, and "
    "objects that an earlier grasp has pushed are still found. Order, approach and closing axis stay as written."
)




def grip_after(surface_path) -> bool:
    """Whether the gripper was opened or closed (`spar_real.grip`) after the surface was touched."""
    from spar_real.grip import STAMP_FILE
    stamp = resolve_path(STAMP_FILE)
    return stamp.exists() and stamp.stat().st_mtime > Path(surface_path).stat().st_mtime


def pen_strokes(wps) -> List[np.ndarray]:
    """The pen-down polylines (xy, base frame) of a drawing program: runs of points at the bottom, a point at least
    PEN_LIFT_M above the lowest point within 6 cm of it lifting the pen."""
    P = np.array([[float(c) for c in w.position_m] for w in wps], float) if wps else np.zeros((0, 3))
    strokes, cur = [], []
    for p in P:
        near = P[np.linalg.norm(P[:, :2] - p[:2], axis=1) < 0.06]
        if p[2] <= near[:, 2].min() + PEN_LIFT_M:
            cur.append(p[:2])
        else:
            if len(cur) >= 2:
                strokes.append(np.array(cur))
            cur = []
    if len(cur) >= 2:
        strokes.append(np.array(cur))
    return strokes

GRIPPER_STATE = Path(__file__).resolve().parents[2] / "outputs" / "real" / "gripper_state.json"
GRIPPER_STATE_MAX_AGE_S = 3 * 3600


def _held_from_last_run() -> Optional[Dict[str, Any]]:
    """What the previous run left in the gripper: {"instruction", "time"} when it ended with the fingers closed."""
    import json
    try:
        s = json.loads(GRIPPER_STATE.read_text())
    except (OSError, ValueError):
        return None
    if not s.get("closed") or time.time() - float(s.get("time", 0)) > GRIPPER_STATE_MAX_AGE_S:
        return None
    return s


def _known_empty_from_last_run() -> bool:
    """The previous run (within GRIPPER_STATE_MAX_AGE_S) ended with the fingers open, so nothing is held now."""
    import json
    try:
        s = json.loads(GRIPPER_STATE.read_text())
    except (OSError, ValueError):
        return False
    return not s.get("closed") and time.time() - float(s.get("time", 0)) <= GRIPPER_STATE_MAX_AGE_S


def _record_gripper(closed: bool, instruction: str) -> None:
    import json
    try:
        GRIPPER_STATE.parent.mkdir(parents=True, exist_ok=True)
        GRIPPER_STATE.write_text(json.dumps({"closed": bool(closed), "instruction": instruction, "time": time.time()}))
    except OSError:
        pass


def held_note(held: Dict[str, Any]) -> str:
    """The gripper has no width feedback, so a model that only sees the table looks for an object that is in the
    fingers (2026-12-10: a pen picked up by the previous task was searched on the table three times and its empty
    case refused as out of reach)."""
    return ("THE GRIPPER IS CLOSED AT THE START. The previous task (\"" + str(held.get("instruction", "")) + "\") ended "
            "with the fingers closed, so the arm most likely holds what that task picked up: look at the fingers in "
            "the image. When this task is about that object, it is in the gripper, not on the table: do not search "
            "for it and do not grasp it again. Keep the gripper closed at the first waypoint (gripper_after_arrival "
            "'closed'), carry it to where it goes and open there. The side camera often cannot see a held object (small, "
            "dark, in the fingers' shadow: 2026-12-11 a held eggplant was taken for empty fingers, dropped at the "
            "start, and the cabbage was grasped instead): when the named object is not plainly lying on the table, "
            "it is the one in the gripper. Do not take a similar-looking object on the table for it. Open first only "
            "when the task is about something else.")


class RealOpenAgent(OpenAgent):
    blend_radius_m = BLEND_RADIUS_M

    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        self.q_home = list(self.robot.arm.get_servo_angle(is_radian=True)[1][:6])
        # OpenAgent.run reaches these through module-level names; on this cell, for the length of the run: this
        # class's runner, the measurement with its extras, and the library with the real cell's entries
        dirs = tuple(_real(getattr(self, "cfg", None)).get("knowledge_dirs") or ())
        library = lambda: real_library(dirs)  # noqa: E731
        self._held = _held_from_last_run()
        self._known_empty = _known_empty_from_last_run()
        global TABLE_XY
        TABLE_XY = _real(getattr(self, "cfg", None)).get("table_xy_m")

        def run_and_record(*a, **k):  # what the gripper holds at the end is told to the next task
            out = self.run_program(*a, **k)
            _record_gripper(out[2], instruction)
            return out
        swaps = [(open_agent, "run_program", run_and_record), (open_agent, "measure_point", real_measure_point),
                 (open_agent, "load_library", library), (open_knowledge, "load_library", library)]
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
        cfg = getattr(self, "cfg", None)
        text = super()._system(grid, steps_left).replace("The robot is a 7-joint arm",
                                                         f"The robot is a {_joints(cfg)}-joint arm")
        text += "\n\n" + robot_note(cfg, getattr(self, "robot", None))
        if getattr(self, "_held", None):
            text += "\n\n" + held_note(self._held)
        if self.opt.get("stage_by_stage"):  # observe and check after every stage instead of one program for all
            text += "\n\n" + STAGE_NOTE
        if self.opt.get("one_pass"):  # plan once, run once, end
            text += "\n\n" + ONE_PASS_NOTE
        if self.opt.get("look_before_grasp"):
            text += "\n\n" + LOOK_NOTE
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
    def _look_before_grasp(self, b, w: Waypoint, prev: Optional[Waypoint]) -> Optional[Dict[str, Any]]:
        """A top-down grasp whose previous waypoint is a hover above it: wait until the arm is at rest there, look
        with the wrist camera, move w.position_m (in place) to where the object is now (`spar_real.look`).
        None when it does not apply."""
        if w.R is None or float(w.R[:3, 2] @ np.array([0.0, 0.0, -1.0])) < 0.85 or "wrist" not in b.mounts:
            return None
        if not _real(getattr(self, "cfg", None)).get("wrist_look", True):
            return {"applied": False, "note": "the cell does not use its wrist camera for looks (real.wrist_look: false)"}
        hover = np.asarray(prev.position_m, float) if prev is not None else None
        if hover is None or not (0.04 <= hover[2] - w.position_m[2] <= 0.40
                                 and np.linalg.norm(hover[:2] - np.asarray(w.position_m[:2])) <= 0.08):
            return {"applied": False, "note": "no hover waypoint above the grasp: not looked"}
        # a blended hover move may not have started yet: wait for arrival, not for "not moving"
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and not b.fault:
            if np.linalg.norm(b.tcp_T_base()[:3, 3] - hover) <= 0.005 and not b.arm.get_is_moving():
                break
            time.sleep(0.02)
        else:
            return {"applied": False, "note": "the arm did not come to rest at the hover point: not looked"}
        b._moved_at = time.monotonic()
        if getattr(self, "_look_table_z", None) is None:  # once per run: the table from a full observation
            self._look_table_z = float(estimate_table_z(b.observe()))
        wait = b._moved_at + b.P.settle_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)  # the wrist camera on the arm comes to rest
        try:
            cam = b._camera_frame("wrist", b.flange_T_base())
        except Exception as e:  # a camera that fails: the grasp runs as planned
            return {"applied": False, "note": f"wrist camera unavailable ({e!r})"}
        K, z = cam.depth_intrinsics, np.where(cam.validity_mask, cam.depth_m, np.nan)
        vv, uu = np.mgrid[0:K.height, 0:K.width]
        pc = np.stack([(uu - K.cx) / K.fx * z, (vv - K.cy) / K.fy * z, z], -1).reshape(-1, 3)
        pb = pc @ cam.T_base_camera[:3, :3].T + cam.T_base_camera[:3, 3]
        P = b.P
        open_half = 0.5 * float(P.gripper_open_pulse - P.gripper_closed_pulse) * float(P.gripper_m_per_pulse)
        new, info = relocate_grasp(pb, w.position_m, self._look_table_z, closing_axis=getattr(w, "closing_axis", None),
                                   open_half_m=open_half)
        # a block: over the middle of its top, looked at again from there until it holds still (stacking needs
        # the block in the middle of the fingers; 2026-12-05 the fixed camera's middle was up to 3 cm off)
        _, top = centre_on_top(pb, new, self._look_table_z, below_z=hover[2] - 0.03)
        if top.get("found") and top.get("solid") and max(top["top_span_m"]) <= SOLID_TOP_MAX_M \
                and not info.get("centred_on_thin_top"):
            c, cinfo = self._centre_by_looks(b, w.R, new, hover[2], hover[2] - 0.03, pb=pb)
            if cinfo.get("found") or cinfo.get("looks"):
                info["centred_on_block"] = cinfo
                new = np.r_[c[:2], new[2]]
                prev.position_m = [float(c[0]), float(c[1]), float(hover[2])]  # the hover is now over it
        info.update(applied=True, planned_m=[round(float(v), 3) for v in w.position_m])
        w.position_m = [float(v) for v in new]
        return info

    @staticmethod
    def _wrist_points(b) -> np.ndarray:
        """The wrist camera's depth, now, as base-frame points (N x 3, NaN where invalid)."""
        cam = b._camera_frame("wrist", b.flange_T_base())
        K, zz = cam.depth_intrinsics, np.where(cam.validity_mask, cam.depth_m, np.nan)
        vv, uu = np.mgrid[0:K.height, 0:K.width]
        pc = np.stack([(uu - K.cx) / K.fx * zz, (vv - K.cy) / K.fy * zz, zz], -1).reshape(-1, 3)
        return pc @ cam.T_base_camera[:3, :3].T + cam.T_base_camera[:3, 3]

    @staticmethod
    def _move_and_settle(b, T: np.ndarray) -> bool:
        """A straight move to T (TCP), then at rest long enough for a wrist-camera look."""
        x, y, z, roll, pitch, yaw = T_to_pose_mm(T @ invert_T(b._T_ctrl_tcp))
        code = b.arm.set_position(x, y, z, roll, pitch, yaw, radius=None, speed=b.P.linear_speed_mm_s,
                                  mvacc=b.P.linear_acc_mm_s2, is_radian=True, wait=True, timeout=60.0,
                                  motion_type=b.P.motion_type)
        b._moved_at = time.monotonic()
        if code != 0:
            b._after_failed_command("move for a look", code)
            return False
        settle(b, T)
        wait = b._moved_at + b.P.settle_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        return True

    def _centre_by_looks(self, b, R, xyz, look_z: float, below_z: float, pb=None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Look down at the top under xyz (wrist camera, from TCP height look_z) and move over its middle, again
        and again until the middle moves less than CENTRE_TOL_M (at most MAX_LOOKS looks). The fine work of
        stacking (the operator, 2026-12-05: look several times, it needs precision). Returns (xyz, info)."""
        p = np.asarray(xyz, float).copy()
        tops, info = [], {"found": False}
        for n in range(MAX_LOOKS):
            if pb is None:
                if not self._move_and_settle(b, make_T(R, [p[0], p[1], look_z])):
                    break
                pb = self._wrist_points(b)
            new, info = centre_on_top(pb, p, self._look_table_z, below_z=below_z)
            pb = None
            if not info.get("found"):
                break
            tops.append(info["top_z_m"])
            step = float(np.linalg.norm(new[:2] - p[:2]))
            p[:2] = new[:2]
            if step < CENTRE_TOL_M:
                break
        info = dict(info, found=bool(tops), looks=len(tops), top_z_m=round(float(np.median(tops)), 4) if tops else None,
                    xy_m=[round(float(v), 4) for v in p[:2]])
        return p, info

    def _feel_down(self, b, w: Waypoint, z_meet: float) -> Dict[str, Any]:
        """Lower the held object at w's xy from FEEL_START_ABOVE_M above z_meet (the TCP height where it should
        rest) at 2 mm/s until the joint torques feel it land (`spar_real.draw`, X5 only); stays there."""
        try:
            from spar_real.draw import Pen, X5JointTorque, X5Line, x5_force_joints
            line = X5Line(b)
            line.wait_still()
            pen = Pen(b, X5JointTorque(b.arm), line=line, upright=True, say=lambda s: None)
            if w.R is not None:
                pen.R = np.asarray(w.R, float)[:3, :3]
            pen.joints = x5_force_joints(b, tip_below_tcp_m=0.03)
            res = pen.touch(float(w.position_m[0]), float(w.position_m[1]), z_meet + FEEL_START_ABOVE_M,
                            FEEL_RANGE_M, backoff_m=0.0005)
        except Exception as e:  # no feel: the release goes to the estimate
            return {"found": False, "note": f"could not feel ({e!r})"}
        out = {"found": bool(res["found"]), "stop_z_m": round(float(res["stop_z"]), 4)}
        if res["found"]:
            out.update(felt_z_m=round(float(res["detect_z"]), 4), change=res.get("change_at_stop"))
            out["stop_z_m"] = round(float(res["stop_z"]) + 0.0005, 4)
        return out

    def _look_at_place(self, b, wps: List[Waypoint], g: int) -> Optional[Dict[str, Any]]:
        """Before the grasp wps[g]: move the empty hand above the release that follows it, look down with the wrist
        camera, and move that release (with its hover and retreat) over the middle of the top under it
        (`spar_real.look.centre_on_top`). None when it does not apply (no top-down release onto something)."""
        k = next((j for j in range(g + 1, len(wps)) if wps[j].gripper_after_arrival == "open"), None)
        if k is None or "wrist" not in b.mounts or not _real(getattr(self, "cfg", None)).get("wrist_look", True):
            return None
        wk = wps[k]
        if wk.R is None or float(wk.R[:3, 2] @ np.array([0.0, 0.0, -1.0])) < 0.85:
            return None
        pk = np.asarray(wk.position_m, float)
        T = make_T(wk.R, [pk[0], pk[1], pk[2] + PLACE_LOOK_ABOVE_M])
        if not b._in_workspace(T) or not b._allowed("move", T):
            return {"applied": False, "note": "the look above the place is outside the workspace: not looked"}
        x, y, z, roll, pitch, yaw = T_to_pose_mm(T @ invert_T(b._T_ctrl_tcp))
        code = b.arm.set_position(x, y, z, roll, pitch, yaw, radius=None, speed=b.P.linear_speed_mm_s,
                                  mvacc=b.P.linear_acc_mm_s2, is_radian=True, wait=True, timeout=60.0,
                                  motion_type=b.P.motion_type)
        b._moved_at = time.monotonic()
        if code != 0:
            b._after_failed_command("look above the place", code)
            return {"applied": False, "note": f"could not get above the place (code {code}): not looked"}
        settle(b, T)
        if getattr(self, "_look_table_z", None) is None:
            self._look_table_z = float(estimate_table_z(b.observe()))
        wait = b._moved_at + b.P.settle_s - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            pb = self._wrist_points(b)
        except Exception as e:
            return {"applied": False, "note": f"wrist camera unavailable ({e!r})"}
        new, info = centre_on_top(pb, pk, self._look_table_z, below_z=pk[2] + 0.005)
        if info.get("found"):   # closer, again, until the middle holds still
            new, info = self._centre_by_looks(b, wk.R, new, max(info["top_z_m"] + PLACE_RELOOK_ABOVE_M, pk[2] + 0.03),
                                              pk[2] + 0.005)
            info["shift_m"] = (np.asarray(new[:2]) - pk[:2]).round(3).tolist()
        info.update(applied=bool(info.get("found")), planned_m=[round(float(v), 3) for v in pk], moved=[], release=k)
        if info["applied"]:
            info["moved"] = self._shift_near(wps, g + 1, pk[:2], new[:2] - pk[:2])
        return info

    @staticmethod
    def _shift_near(wps: List[Waypoint], start: int, xy, shift) -> List[str]:
        """Shift the waypoints from `start` that are within FOLLOW_PLACE_R_M (xy) of `xy`, up to the next grasp
        after a release. Returns their names."""
        moved, released = [], False
        for w in wps[start:]:
            if released and w.gripper_after_arrival == "closed":
                break
            released = released or w.gripper_after_arrival == "open"
            if np.linalg.norm(np.asarray(w.position_m[:2], float) - np.asarray(xy, float)) <= FOLLOW_PLACE_R_M:
                w.position_m = [float(w.position_m[0] + shift[0]), float(w.position_m[1] + shift[1]),
                                float(w.position_m[2])]
                moved.append(w.name)
        return moved

    @staticmethod
    def _carry_correction_to_place(wps: List[Waypoint], i: int, planned_xy, lifted: Sequence[str]) -> List[str]:
        """The carry and the place after grasp i, up to the next grasp, move by the grasp's correction too.

        The place's target was located by the same fixed camera, in the same part of the table, with the same error
        (2026-12-05, X5: the wrist look moved a brick's grasp 2.9 cm; the place on another brick, not moved, put it
        3 cm off and it fell over). Returns the names moved."""
        shift = np.asarray(wps[i].position_m[:2], float) - np.asarray(planned_xy, float)
        moved = []
        if np.linalg.norm(shift) < 1e-4:
            return moved
        for w in wps[i + 1:]:
            if w.name in lifted:
                continue
            if getattr(w, "gripper_after_arrival", None) == "closed" and w is not wps[i + 1] and \
                    any(getattr(v, "gripper_after_arrival", None) == "open" for v in wps[i + 1:wps.index(w)]):
                break                                   # the next grasp: its own look corrects it
            w.position_m = [float(w.position_m[0] + shift[0]), float(w.position_m[1] + shift[1]),
                            float(w.position_m[2])]
            moved.append(w.name)
        return moved

    @staticmethod
    def _follow_corrected_grasp(wps: List[Waypoint], i: int, planned_xy) -> List[str]:
        """The waypoints right after grasp i that were planned straight above it (a lift) follow its corrected xy,
        so that the object leaves vertically (2026-12-05: a grasp moved 4 cm by the look would have been lifted
        diagonally, dragging a bowl into its neighbour). Later waypoints (the carry, the place) are kept: they say
        where the object goes. Returns the names moved."""
        g = np.asarray(wps[i].position_m[:2], float)
        shift = g - np.asarray(planned_xy, float)
        moved = []
        if np.linalg.norm(shift) < 1e-4:
            return moved
        for w in wps[i + 1:]:
            if np.linalg.norm(np.asarray(w.position_m[:2], float) - planned_xy) > FOLLOW_GRASP_R_M:
                break
            w.position_m = [float(w.position_m[0] + shift[0]), float(w.position_m[1] + shift[1]),
                            float(w.position_m[2])]
            moved.append(w.name)
        return moved

    def run_program(self, robot, wps: List[Waypoint], start_closed: bool = False,
                    params: Optional[Dict[str, Any]] = None) -> Tuple[List[Dict[str, Any]], Execution, bool]:
        """`spar.open.program.run_program` for the xArm. Returns (log, execution, closed), same log entries."""
        # an empty xArm Gripper reads 0 or below; a pinched mug wall reads 2-3 mm, a squeezed cup rim 1 mm (the
        # simulator's 4 mm, and then 1.5 mm, called those empty, 2026-11-02/03)
        b, P = robot, dict(EXEC_PARAMS, empty_grasp_width_m=REAL_EMPTY_GRASP_WIDTH_M, **(params or {}))
        ex = Execution(b, P)
        # a program that closes the gripper at its very first point holds something already and keeps it (a pen to
        # draw with): no opening first, no empty-grasp check, no grasp look there (2026-12-09, a gripper without
        # width feedback reads 0 closed on a pen, and the pen would have dropped)
        # ... unless the previous run is known to have ended with open fingers: then a program closed at its first
        # point closes empty fingers, to push (2026-12-11: "push the items apart" went to the drawing tool and nothing
        # moved)
        holds_at_start = bool(wps) and wps[0].gripper_after_arrival == "closed" and not start_closed \
            and not getattr(self, "_known_empty", False)
        start_closed = start_closed or holds_at_start
        closed, log, aborted = start_closed, [], ""
        if start_closed and hasattr(b.arm, "_gripper_pulse"):
            # a gripper without width feedback starts each process believed open, so the first "open" was skipped
            # as already done: 2026-12-09 a held box was carried over the bowl and never let go
            b.arm._gripper_pulse = float(b.P.gripper_closed_pulse)
        # a drawing keeps the pen: a held-pen program that opens the gripper sets the pen down (and may go on to pick
        # something else), so it runs as an ordinary program (2026-12-11: "put the pen somewhere, then the eggplant in
        # the blue bowl" went to the drawing tool, which stopped on a missing board height before any motion)
        draws = holds_at_start and _real(getattr(self, "cfg", None)).get("draw") is not None and bool(pen_strokes(wps)) \
            and not any(w.gripper_after_arrival == "open" for w in wps)
        if has_gate(b):
            plan = self._plan_to_approve(b, wps, start_closed)
            plan["holding_at_start"] = holds_at_start
            if draws:
                plan.setdefault("warnings", []).append(
                    f"拿着笔：{len(pen_strokes(wps))} 笔交给画画工具（spar_real.draw）画：先在笔画上轻触 3 次探白板高度"
                    f"（2 mm/s，约 3 N 就停），再按探到的高度画，最后回 HOME；不按上面估的下笔高度")
            request_approval(b, plan)
        if draws and not b.fault:
            return self._draw_held(b, wps, ex, log)
        if not closed and wps and not b.fault:
            # the program assumes open fingers; a gripper left closed on nothing (an empty grasp, an interrupted
            # run: 2026-11-12 the fingers came down closed beside a cup) is opened before the first move
            w0 = b.gripper_width_m()
            if w0 <= REAL_EMPTY_GRASP_WIDTH_M:
                w1 = grip(b, False)
                ex.event("start", "gripper", close=False, width_m=w1)
                log.append({"name": "open gripper before the program", "note": f"it was closed on nothing "
                            f"({1000 * w0:.1f} mm); now {1000 * w1:.0f} mm open"})
        holding = False
        place_looked: List[str] = []
        place_top: Dict[int, float] = {}       # release index -> the top seen under it
        looked_for: set = set()                # grasps whose place was looked at
        grasp_z = None                         # TCP height of the last grasp: how far above its bottom it holds
        for i, w in enumerate(wps):
            nxt = wps[i + 1] if i + 1 < len(wps) else None
            if (not closed and nxt is not None and nxt.gripper_after_arrival == "closed" and not aborted
                    and i + 1 not in looked_for and getattr(self, "opt", {}).get("look_before_grasp") and not b.fault):
                # before going to pick: the empty hand looks at where the object will be put (nothing held hides it)
                looked_for.add(i + 1)
                seen = self._look_at_place(b, wps, i + 1)
                if seen is not None:
                    place_looked += seen.get("moved", [])
                    if seen.get("applied") and seen.get("release") is not None:
                        place_top[seen["release"]] = seen["top_z_m"]
                    log.append({"name": "look at the place first", **seen})
            if (closed and w.gripper_after_arrival == "open" and i in place_top and grasp_z is not None
                    and getattr(self, "_look_table_z", None) is not None and not aborted and not b.fault):
                # let go where the held object rests on the top seen there: its bottom is as far below the TCP as
                # it was when picked off the table. Lowered slowly until the joints feel it land, then let go
                # (2026-12-05: releases planned 3 cm a block, then 6 mm above the seen top, still dropped them)
                z = place_top[i] + (grasp_z - self._look_table_z)
                if abs(z - w.position_m[2]) <= MAX_RELEASE_CHANGE_M:
                    entry = {"name": f"{w.name}: release height", "planned_z_m": round(float(w.position_m[2]), 3),
                             "estimated_z_m": round(float(z), 3), "top_z_m": place_top[i]}
                    felt = self._feel_down(b, w, z) if getattr(b.arm, "S", None) is not None else None
                    if felt and felt.get("found"):
                        z = felt["stop_z_m"]
                        entry["felt"] = felt
                    else:
                        z += RELEASE_CLEAR_M
                        entry["felt"] = felt or {"found": False, "note": "no torque feel on this arm"}
                    entry["z_m"] = round(float(z), 4)
                    log.append(entry)
                    w.position_m = [float(w.position_m[0]), float(w.position_m[1]), float(z)]
            if aborted or b.budget_exhausted():
                log.append({"name": w.name, "skipped": aborted or b.fault or "step budget exhausted"})
                continue
            want = w.gripper_after_arrival == "closed"
            looked = None
            if want and not closed and getattr(self, "opt", {}).get("look_before_grasp") and not b.fault:
                planned_xy = np.asarray(w.position_m[:2], float)
                looked = self._look_before_grasp(b, w, wps[i - 1] if i else None)
                if looked and looked.get("applied"):
                    looked["lift_followed"] = self._follow_corrected_grasp(wps, i, planned_xy)
                    looked["place_followed"] = self._carry_correction_to_place(
                        wps, i, planned_xy, list(looked["lift_followed"]) + place_looked)
            if want and not closed:
                grasp_z = float(w.position_m[2])
            T = make_T(w.R, w.position_m)
            last = i == len(wps) - 1
            stop = last or want != closed or w.precision == "fine" or w.until_blocked
            if (nxt is not None and nxt.gripper_after_arrival == "closed" and not closed
                    and getattr(self, "opt", {}).get("look_before_grasp")):
                stop = True   # the hover before a looked-at grasp: at rest there (2026-12-05: blended, never looked)
            entry: Dict[str, Any] = {"name": w.name}
            if looked is not None:
                entry["looked_before_grasp"] = looked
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

    def _draw_held(self, b, wps: List[Waypoint], ex, log: List[Dict[str, Any]]):
        """A program that starts holding a pen draws through `spar_real.draw`: the model's strokes, in the stored
        drawing posture, at the height the pen feels on the board (gentle touches on the strokes first), then HOME.
        2026-12-09: the program's own pen-down height, from the cameras, pushed the felt tip into the pen."""
        from types import SimpleNamespace
        from spar_real import draw as D
        real = _real(getattr(self, "cfg", None))
        strokes = pen_strokes(wps)
        zdown = min(float(w.position_m[2]) for w in wps)
        from_z, rng = zdown + PEN_TOUCH_ABOVE_M, PEN_TOUCH_RANGE_M
        surf = resolve_path(D.SURFACE_FILE)
        known = D.load_surface(surf, say=lambda s: None) if surf.exists() else None
        if known and known.get("points"):
            # the board touched before here: start from it, never from the model's height (2026-12-09 the model put
            # the pen-down 7 cm below the board, the fingertips taken for the pen's tip, and the pen was rammed in)
            top = max(float(p[2]) for p in known["points"])
            regrip = grip_after(surf)
            from_z, rng = top + (PEN_REGRIP_ABOVE_M if regrip else PEN_KNOWN_ABOVE_M), \
                PEN_REGRIP_RANGE_M if regrip else PEN_KNOWN_RANGE_M
        est_path = resolve_path(PEN_ESTIMATE_FILE)
        if (est_path.exists() and not grip_after(est_path)
                and not (surf.exists() and surf.stat().st_mtime >= est_path.stat().st_mtime)):
            # the pen measured since it was gripped (its tip in the fixed camera's image, the board's top by depth)
            import json
            from_z, rng = float(json.loads(est_path.read_text())["tcp_z_m"]) + PEN_ESTIMATE_ABOVE_M, PEN_ESTIMATE_RANGE_M
        a = SimpleNamespace(fresh=True, press_mm=1000 * D.PRESS_M, from_z=from_z,
                            max_descent_mm=1000 * rng, stay=False)
        q_home = (real.get("home") or {}).get("joints_rad")
        mt = getattr(b.P, "motion_type", None)
        try:
            if mt is not None:
                b.P.motion_type = 0                     # straight lines, as `spar_real.draw` connects
            rc = D._session(b, a, real["draw"], strokes, [], resolve_path(D.SURFACE_FILE), q_home)
        except Exception as e:
            rc = 6
            log.append({"name": "draw", "error": repr(e)})
            if q_home:
                D.x5_home(b, q_home)                    # when in doubt, HOME
        finally:
            if mt is not None:
                b.P.motion_type = mt
        if rc not in (0, 6) and q_home:
            D.x5_home(b, q_home)                        # stopped (nothing felt, too tilted, unreachable): HOME
        log.append({"name": "draw (spar_real.draw)", "strokes": len(strokes), "rc": rc,
                    "touch_from_z_m": round(a.from_z, 4), "result": "drawn" if rc == 0 else "not drawn"})
        return log, ex, True

    def _plan_to_approve(self, b, wps: List[Waypoint], start_closed: bool) -> Dict[str, Any]:
        """The program as `spar_real.approval` shows it: the waypoints, the gripper changes, home."""
        items, closed = [], start_closed
        for w in wps:
            want = w.gripper_after_arrival == "closed"
            items.append((w.name, make_T(w.R, w.position_m), None if want == closed else "close" if want else "open"))
            closed = want
        items.append(("home（关节运动回起点）", getattr(self, "T_home", None), None))
        obs, step, rnd = getattr(self, "_planned", (None, None, None))
        extra: Dict[str, Any] = {}
        if step is not None:
            extra["says"] = step.get("strategy") or step.get("assessment")
        if obs is not None:
            cam = obs.cameras["side"]
            name = self.rec.save_overlay(cam.rgb, {}, {w.name: _px(cam, w.position_m) for w in wps},
                                         f"plan_r{rnd['round']}")
            extra["overlay"] = str(self.rec.dir / name) if name else None
        plan = describe(b, "open", items, **extra)
        if getattr(self, "opt", {}).get("look_before_grasp") and _real(getattr(self, "cfg", None)).get("wrist_look", True):
            plan["warnings"].append(f"从正上方抓之前，腕部相机会再看一次：抓取点最多水平移动 {100 * MAX_SHIFT_M:.0f} cm，"
                                    "高度按看到的表面调整")
        return plan
