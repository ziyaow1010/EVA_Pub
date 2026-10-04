"""OpenAgent: open-vocabulary manipulation where the agent decides how to do the task.

There is no task-specific skill. Each round has two model calls and one execution:

    look   : the agent reads the instruction and the image, decides what the task needs, and marks the pixels
             whose 3D geometry it wants measured (as many as it needs);
    measure: depth turns every marked pixel into base-frame geometry (position, normal, local shape, object);
    act    : the agent writes a waypoint program from those measurements: how many waypoints, where each one is,
             how the gripper is oriented and when it opens and closes;
    execute: the program runs with closed-loop servoing; the arm returns to its start pose;
    next round: the agent sees the new image and the execution log and either declares the task done or tries again.

The model never guesses metric values from pixels: it marks pixels, receives measured coordinates, and computes
with them. Benchmark success is never visible here; `run()` returns the agent's own claim.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from spar.backends.base import RobotBackend
from spar.config import SparConfig
from spar.geometry import T_to_pose, quat_xyzw_to_R
from spar.open.measure import measure_point, scene_summary
from spar.open.program import WAYPOINT_SCHEMA, run_program, validate_program
from spar.planning.vlm import VLMPlanner, _planner_view, encode_png_b64
from spar.skills import get_skill
from spar.skills.motion import motion_command
from spar.trace import NullRecorder

log = logging.getLogger("spar.open")

DEFAULTS = {"max_rounds": 3, "max_waypoints": 20, "max_keypoints": 16, "view_px": 1024}

LOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "task_done": {"type": "boolean"},
        "assessment": {"type": "string"},
        "task_understanding": {
            "type": "object",
            "properties": {
                "goal_state": {"type": "string"},
                "what_must_move_and_how": {"type": "string"},
                "strategy": {"type": "string"},
                "risks": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["goal_state", "what_must_move_and_how", "strategy", "risks"],
            "additionalProperties": False},
        "keypoints": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "what": {"type": "string"},
                "why_needed": {"type": "string"},
                "point": {"type": "array", "items": {"type": "number"}},
            },
            "required": ["id", "what", "why_needed", "point"],
            "additionalProperties": False}},
        "status": {"type": "string", "enum": ["ok", "impossible"]},
    },
    "required": ["task_done", "assessment", "task_understanding", "keypoints", "status"],
    "additionalProperties": False,
}

ACT_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "waypoints": {"type": "array", "items": WAYPOINT_SCHEMA},
        "expected_result": {"type": "string"},
    },
    "required": ["reasoning", "waypoints", "expected_result"],
    "additionalProperties": False,
}

ROBOT = (
    "The robot is a 7-joint arm with a parallel-jaw gripper, fixed at the far side of the table (top of the image). "
    "It moves its tool point in straight lines between waypoints that you choose. The gripper can only open and "
    "close. Everything else (which object, which part, from which side, how many motions) is your decision."
)

LOOK_SYSTEM = (
    "You control a robot arm and must work out how to do a manipulation task yourself. " + ROBOT + "\n\n"
    "You see one image from a fixed camera and the task instruction. You cannot judge distances from an image, so "
    "you do not give any 3D numbers now. Instead you mark image points whose 3D geometry you need; a depth sensor "
    "then measures each one (3D position, surface normal, local shape, and the size and pose of a free-standing "
    "object if the point is on one). In the next step you will compute the arm's waypoints from those numbers.\n\n"
    "First think the task through and record it in task_understanding:\n"
    "- goal_state: what the scene must look like when the task is done.\n"
    "- what_must_move_and_how: which object or part has to move, and along what path (lifted and carried, slid "
    "along the table, pulled or pushed along a rail, rotated about a hinge or an axis, pressed).\n"
    "- strategy: how the gripper will make it move: where it takes hold or makes contact, from which side, and "
    "the sequence of motions.\n"
    "- risks: what could go wrong (collisions on the way, the wrong part, slipping, something in the way).\n\n"
    "Then mark every point you need, each with a short id. Typical needs: the exact place to grip or push; a "
    "second point on the same part to get its direction (two points on a handle give its axis); a point on the "
    "surface a part is mounted on (its normal gives the direction a drawer or door moves); the place where "
    "something must end up; things that are in the way. Mark points on the visible surface of the thing itself, "
    "away from its edges. Give point as [u, v], u to the right and v downward from the top-left corner, on a grid "
    "{w} wide and {h} high that spans the whole image. Mark at most {max_keypoints} points.\n\n"
    "If this is not the first round you also get the image from before the last attempt, your last program and "
    "what happened when it ran. Compare the two images. Set task_done=true only if the goal state is now visibly "
    "reached (then keypoints may be empty). Otherwise explain in assessment what went wrong and mark the points "
    "for a better attempt; things may have moved, so mark them where they are now.\n"
    "Set status=impossible only if the task cannot be done with this robot at all."
)

ACT_SYSTEM = (
    "You control a robot arm and must write the motion that does the task. " + ROBOT + "\n\n"
    "You get the instruction, the image with your marked points drawn on it, your own task analysis, the measured "
    "3D geometry of every marked point, and facts about the robot and the coordinate frame. All coordinates are in "
    "the robot base frame in metres. Compute with the measured numbers; do not estimate positions from the image.\n\n"
    "Write a program: an ordered list of waypoints, as many as the task needs. For each waypoint give:\n"
    "- position_m [x, y, z]: where the tool point (midway between the fingertips) goes.\n"
    "- approach [x, y, z]: the direction in which the fingers point. [0, 0, -1] is straight down. You may lean it, "
    "or point it horizontally, when that suits the part better or keeps the wrist nearer the robot.\n"
    "- closing_axis [x, y, z]: the line along which the two fingers close. Whatever you grip must lie between the "
    "fingers along this line, so to grip a bar, handle or rim the closing axis goes across it, not along it. It "
    "must not be parallel to approach.\n"
    "- gripper_after_arrival: 'open' or 'closed'. The gripper keeps its current state while moving to the waypoint "
    "and switches to this state after arriving. It starts open.\n"
    "- purpose: one sentence.\n\n"
    "How the motion behaves:\n"
    "- The tool moves in a straight line from one waypoint to the next and turns smoothly to the new orientation. "
    "Add intermediate waypoints wherever a straight line would hit something, and approximate arcs (a door on a "
    "hinge) with several short segments.\n"
    "- Approach a grip from a clear side: first a waypoint a few centimetres back along the approach direction, "
    "then the grip position, then close.\n"
    "- A closed gripper holding a part drags it along: this is how parts on rails or hinges are moved. A closed "
    "or open gripper can also push things with the fingers.\n"
    "- A waypoint the arm cannot reach because a part hits its stop is fine: the arm stops as soon as it makes no "
    "more progress and continues with the next waypoint.\n"
    "- Carry objects high enough to clear what they pass over, and release just above where they must rest.\n"
    "- Mind the gripper's size (given below): the palm is wide along the closing axis and sits above the tool "
    "point, so it can hit tall neighbours and surfaces next to the grip.\n"
    "- Finish with the gripper open and the tool moved clear of what it handled, unless the task says otherwise. "
    "The arm then returns to its start pose by itself so that the camera can see the result.\n"
    "- Each control step moves the tool about 1 cm. You have {steps_left} control steps left for the whole task; "
    "opening or closing the gripper takes 15.\n\n"
    "In reasoning, show the calculation of each waypoint from the measurements. At most {max_waypoints} waypoints."
)


class OpenAgent:
    """Open-vocabulary agent. `model` is any spar.planning.VLMPlanner backend (only its transport is used)."""

    def __init__(self, config: SparConfig, robot: RobotBackend, model: VLMPlanner, recorder=None):
        if not isinstance(model, VLMPlanner):
            raise TypeError("OpenAgent needs a model-backed planner (claude_code, claude_api or openai_compat)")
        self.cfg, self.robot, self.model = config, robot, model
        self.opt = dict(DEFAULTS, **{k: v for k, v in config.open_agent.items() if k != "enabled"})
        self.rec = recorder or NullRecorder()
        self.R_nominal = quat_xyzw_to_R(config.robot.nominal_tool_quat_xyzw)

    # ------------------------------------------------------------------------------------------------ public
    def run(self, instruction: str, task_id: str = "", prompts=None) -> Dict[str, Any]:
        t0 = time.monotonic()
        tr: Dict[str, Any] = {"instruction": instruction, "task_id": task_id, "agent": "open", "usage": {},
                              "timing_s": {}, "rounds": [], "claimed_success": None, "failure_category": None,
                              "model_versions": {"agent": self.model.agent_id, "agent_model": self.model.model}}
        self.T_home = self.robot.tcp_T_base()
        prev: Optional[Dict[str, Any]] = None
        for n in range(self.opt["max_rounds"] + 1):  # the last iteration only reviews
            obs, view = self._observe()
            rnd: Dict[str, Any] = {"round": n, "observation": self.rec.save_observation(obs, f"round{n}")}
            tr["rounds"].append(rnd)
            look = self._look(instruction, view, prev, rnd, tr)
            if look is None:
                # no answer from the model (quota, timeout, transport): not a judgement about the task
                return self._done(tr, t0, None, "infrastructure_failure", "the look call failed")
            if look["task_done"]:
                return self._done(tr, t0, True, None)
            if look["status"] == "impossible":
                return self._done(tr, t0, False, "unsupported", look.get("assessment", ""))
            if n == self.opt["max_rounds"]:
                return self._done(tr, t0, False, "manipulation_pose_error", "not done after the last round")
            if self.robot.budget_exhausted():
                return self._done(tr, t0, False, "timeout", "step budget exhausted")
            measured = self._measure(obs, look, view, rnd)
            program = self._act(instruction, obs, view, look, measured, rnd, tr)
            if program is None:
                infra = rnd.get("program_problems") == "the act call failed"
                return self._done(tr, t0, None if infra else False,
                                  "infrastructure_failure" if infra else "relation_or_planning_error",
                                  rnd.get("program_problems", "no program"))
            exec_log, ex, closed = run_program(self.robot, program)
            rnd["execution"] = exec_log
            rnd["events"] = self.rec.write_events(ex.events, f"round{n}")
            rnd["control_steps"] = int(sum(e.get("steps", 0) for e in exec_log))
            home_cmd = motion_command("go_home", T_to_pose(self.T_home), {"max_steps_per_segment": 150}, self.robot.now())
            # keep holding whatever is held; the agent decides in the next round what to do about it
            home_cmd.parameters["gripper_closed"] = closed
            home, _ = get_skill("go_home").execute(home_cmd, self.robot, np.inf)
            rnd["returned_home"] = home.status.value == "succeeded"
            prev = {"view": view, "look": look, "program": rnd["program"], "execution": exec_log,
                    "gripper_still_closed": closed}
        return self._done(tr, t0, False, "manipulation_pose_error")

    # ----------------------------------------------------------------------------------------------- helpers
    def _observe(self):
        obs = self.robot.observe()
        try:
            obs.cameras["side"].rgb_hires = self.robot.capture_highres("side", int(self.opt["view_px"]))
        except Exception as e:  # the geometry image upscaled is used instead
            log.warning("high-resolution capture failed: %r", e)
        img, k = _planner_view(obs.cameras["side"], self.model.view_upscale)
        vh, vw = img.shape[:2]
        norm = self.model.coord_space == "norm1000"
        cam_h, cam_w = obs.cameras["side"].rgb.shape[:2]
        view = {"image": img, "grid": (1000, 1000) if norm else (vw, vh),
                "to_cam": (cam_w / 1000.0, cam_h / 1000.0) if norm else (1.0 / k, 1.0 / k),
                "to_view": (vw / 1000.0, vh / 1000.0) if norm else (1.0, 1.0)}
        return obs, view

    def _ask(self, system, images, text, schema, tr, key):
        t = time.monotonic()
        data, usage = self.model._ask(system, [encode_png_b64(i) for i in images], text, schema)
        tr["timing_s"][key] = time.monotonic() - t
        tot = tr["usage"]
        for k in ("agent_calls", "latency_s", "tokens_in", "tokens_out", "cost_usd"):
            if isinstance(usage.get(k), (int, float)):
                tot[k] = (tot.get(k) or 0) + usage[k]
        tot.setdefault("calls", []).append(dict({k: v for k, v in usage.items() if k != "io_dir"}, kind=key))
        return data

    def _look(self, instruction, view, prev, rnd, tr):
        system = LOOK_SYSTEM.format(w=view["grid"][0], h=view["grid"][1], max_keypoints=self.opt["max_keypoints"])
        if prev is None:
            images, text = [view["image"]], f"Instruction: {instruction}\n\nThis is the first round. Image 1 is the scene now."
        else:
            images = [prev["view"]["image"], view["image"]]
            text = (f"Instruction: {instruction}\n\nImage 1: the scene before your last attempt. Image 2: the scene "
                    f"now, after it.\n\nYour last analysis:\n{json.dumps(prev['look']['task_understanding'])}\n\n"
                    f"Your last program:\n{json.dumps(prev['program'])}\n\nWhat happened when it ran:\n"
                    f"{json.dumps(prev['execution'])}\n\nThe gripper is now "
                    f"{'closed' if prev['gripper_still_closed'] else 'open'} and the arm is back at its start pose.")
        look = self._ask(system, images, text, LOOK_SCHEMA, tr, f"look_r{rnd['round']}")
        rnd["look"] = look
        return look

    def _measure(self, obs, look, view, rnd) -> Dict[str, Any]:
        from spar.perception.scene import estimate_table_z
        table_z = estimate_table_z(obs)
        measured, pts = {}, {}
        for kp in look["keypoints"][: self.opt["max_keypoints"]]:
            p = kp.get("point") or []
            if len(p) != 2:
                measured[kp["id"]] = {"what": kp["what"], "error": "point must be [u, v]"}
                continue
            uv = (p[0] * view["to_cam"][0], p[1] * view["to_cam"][1])
            measured[kp["id"]] = dict({"what": kp["what"]}, **measure_point(obs, uv, table_z))
            pts[kp["id"]] = [float(uv[0]), float(uv[1])]
        rnd["measurements"] = measured
        rnd["keypoints_px"] = pts
        rnd["overlay"] = self.rec.save_overlay(obs.cameras["side"].rgb, {}, pts, f"keypoints_r{rnd['round']}")
        return measured

    def _marked_view(self, view, look):
        """The planner image with the marked points drawn and labelled, so the agent can check its own marks."""
        from PIL import Image, ImageDraw
        im = Image.fromarray(view["image"]).copy()
        d = ImageDraw.Draw(im)
        for kp in look["keypoints"]:
            p = kp.get("point") or []
            if len(p) != 2:
                continue
            u, v = p[0] * view["to_view"][0], p[1] * view["to_view"][1]
            d.ellipse([u - 6, v - 6, u + 6, v + 6], outline=(255, 40, 40), width=2)
            d.line([u - 10, v, u + 10, v], fill=(255, 40, 40), width=1)
            d.line([u, v - 10, u, v + 10], fill=(255, 40, 40), width=1)
            d.text((u + 9, v - 16), str(kp["id"]), fill=(255, 255, 0))
        return np.asarray(im)

    def _act(self, instruction, obs, view, look, measured, rnd, tr) -> Optional[List]:
        steps_left = self.robot.steps_left()
        system = ACT_SYSTEM.format(steps_left="an unlimited number of" if steps_left is None else steps_left,
                                   max_waypoints=self.opt["max_waypoints"])
        facts = scene_summary(obs, self.cfg.robot, self.T_home)
        text = (f"Instruction: {instruction}\n\nYour analysis:\n{json.dumps(look['task_understanding'])}\n\n"
                f"Robot and frame:\n{json.dumps(facts)}\n\nMeasured geometry of your marked points:\n"
                f"{json.dumps(measured)}")
        marked = self._marked_view(view, look)
        problems: List[str] = []
        for attempt in range(2):  # one repair if the program does not validate
            ask = text if not problems else (text + "\n\nYour previous program was rejected before execution:\n- "
                                             + "\n- ".join(problems) + "\nWrite a corrected program.")
            data = self._ask(system, [marked], ask, ACT_SCHEMA, tr, f"act_r{rnd['round']}_{attempt}")
            if data is None:
                rnd["program_problems"] = "the act call failed"
                return None
            rnd["program"] = {"reasoning": data.get("reasoning", ""), "waypoints": data.get("waypoints", []),
                              "expected_result": data.get("expected_result", "")}
            wps, problems = validate_program(data.get("waypoints", []), self.R_nominal,
                                             self.cfg.robot.workspace_bounds_m, self.cfg.robot.reach or None,
                                             self.opt["max_waypoints"])
            if not problems:
                return wps
            rnd.setdefault("rejected_programs", []).append({"waypoints": data.get("waypoints", []), "problems": problems})
        rnd["program_problems"] = "; ".join(problems)
        return None

    def _done(self, tr, t0, claimed, failure, detail: str = ""):
        tr["claimed_success"] = claimed
        tr["failure_category"] = failure
        if detail:
            tr["failure_detail"] = detail
        tr["n_attempts"] = sum(1 for r in tr["rounds"] if "execution" in r)
        tr["attempts"] = tr["rounds"]
        tr["timing_s"]["agent_total"] = time.monotonic() - t0
        tr["sim_time_s"] = self.robot.now()
        return tr
