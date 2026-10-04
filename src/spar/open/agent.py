"""OpenAgent: open-vocabulary manipulation where the agent decides how to do the task.

There is no task-specific skill. The framework gives the agent three things and leaves the rest to its reasoning:

    perception it gets for free : the image with every free-standing object numbered, and a table of their measured
                                  3D geometry (position, size, orientation) in the robot base frame;
    perception on request       : it marks pixels on anything else (a handle, a door, a spot on a surface) and gets
                                  the measured position, surface normal and local shape of each;
    action                      : a waypoint program it writes from those numbers: how many waypoints, where each
                                  is, how the gripper is oriented, when it opens and closes, how precisely each
                                  must be reached, and what should abort the program.

One round is: step call -> [measure requested points -> step call] -> execute -> return to the start pose. The next
round's step call sees the scene before and after together with the execution log and the new object table, and
either declares the task done or tries again. The model never guesses metric values from pixels. Benchmark success
is never visible here; `run()` returns the agent's own claim.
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
from spar.open.measure import measure_point, scene_objects, scene_summary
from spar.open.program import WAYPOINT_SCHEMA, run_program, validate_program
from spar.perception.scene import estimate_table_z
from spar.planning.vlm import VLMPlanner, _planner_view, encode_png_b64
from spar.skills import get_skill
from spar.skills.motion import motion_command
from spar.trace import NullRecorder

log = logging.getLogger("spar.open")

DEFAULTS = {"max_rounds": 3, "max_waypoints": 24, "max_points": 8, "view_px": 1024}

STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "assessment": {"type": "string"},
        "task_done": {"type": "boolean"},
        "success_criteria": {"type": "array", "items": {"type": "string"}},
        "strategy": {"type": "string"},
        "measure": {"type": "array", "items": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "what": {"type": "string"},
                           "point": {"type": "array", "items": {"type": "number"}}},
            "required": ["id", "what", "point"], "additionalProperties": False}},
        "calculation": {"type": "string"},
        "waypoints": {"type": "array", "items": WAYPOINT_SCHEMA},
        "status": {"type": "string", "enum": ["ok", "impossible"]},
    },
    "required": ["assessment", "task_done", "success_criteria", "strategy", "measure", "calculation", "waypoints",
                 "status"],
    "additionalProperties": False,
}

SYSTEM = (
    "You control a robot arm and must work out by yourself how to do a manipulation task. The robot is a 7-joint "
    "arm with a parallel-jaw gripper, fixed at the far side of the table (top of the image). It moves its tool "
    "point in straight lines between waypoints that you choose; the gripper can only open and close. Which "
    "object, which part, from which side and with how many motions is your decision.\n\n"
    "WHAT YOU GET\n"
    "- The task instruction and an image from a fixed camera. Free-standing objects are numbered on the image, and "
    "a table gives each one's measured geometry in the robot base frame (metres): top centre, top height, bounds, "
    "and its narrow and wide axes with their widths. The numbers carry no identity and are reassigned every round: "
    "match them to what you see. The robot's own arm can appear in the table. "
    "Large fixtures and thin flat things are not in the table.\n"
    "- Facts about the robot, the gripper's size and the coordinate frame.\n"
    "- You cannot judge distances from an image. For anything not in the table (a handle, a knob, a door edge, a "
    "spot on a surface, a flat object) request a measurement: list it in measure with an id and its image point "
    "[u, v], u to the right and v downward from the top-left corner, on a grid {w} wide and {h} high spanning the "
    "whole image. Each point returns its 3D position, surface normal and local shape (longest direction and "
    "extents). Mark points on the visible surface of the thing itself, away from its edges; two points along a "
    "bar give its axis; a point on the face a part is mounted on gives, by its normal, the direction a drawer "
    "moves. Ask only for what your calculation needs, at most {max_points} points.\n\n"
    "WHAT YOU ANSWER\n"
    "- success_criteria: the conditions that must hold at the end, in checkable terms. Read the instruction "
    "strictly: every object and every relation it names. Aim for the unambiguous version of each relation (centred "
    "on the target, fully inside, clearly to the stated side with a gap), not a borderline one. Open, close, "
    "turn on, press and the like mean all the way: move the part until its end stop holds it, by commanding a "
    "little past the expected travel with if_blocked='continue'.\n"
    "- strategy: which part moves along what path (carried, slid, pulled or pushed along a rail, turned about a "
    "hinge or an axis, pressed), where the gripper takes hold or makes contact, and the order of actions. Two or "
    "three sentences.\n"
    "- Either measure (when you still need geometry; leave waypoints empty, you will be asked again with the "
    "results) or waypoints (the complete program for everything that remains to be done; leave measure empty).\n"
    "- calculation: how each waypoint follows from the measured numbers. Short.\n\n"
    "WAYPOINTS\n"
    "- position_m [x, y, z]: where the tool point (midway between the fingertips) goes.\n"
    "- approach [x, y, z]: the direction in which the fingers point. [0, 0, -1] is straight down; lean it or make "
    "it horizontal when that suits the part or keeps the wrist nearer the robot.\n"
    "- closing_axis [x, y, z]: the line along which the two fingers close. What you grip must lie between the "
    "fingers along this line: across a bar, handle, rim or the narrow width of an object. Not parallel to approach.\n"
    "- gripper_after_arrival: 'open' or 'closed'. The gripper keeps its state while moving and switches after "
    "arriving. It starts open.\n"
    "- precision: 'coarse' (within 2 cm, for moving through free space: faster) or 'fine' (within 4 mm, for "
    "grasping, contact and placing).\n"
    "- if_blocked: what it means if the tool is stopped before arriving. 'continue' when being stopped is part of "
    "the plan (pushing a part to its end stop, pressing down); 'abort' when it means the plan has failed (an "
    "approach or a carry that should have been free).\n"
    "- must_hold: true on a closing waypoint if the rest of the program depends on something being held; the "
    "program then aborts when the fingers close on nothing.\n\n"
    "HOW MOTION BEHAVES\n"
    "- The tool moves in a straight line to the next waypoint while turning to the new orientation. Add waypoints "
    "where a straight line would hit something, and approximate an arc (a door on a hinge, a knob) with several "
    "short segments around the measured axis.\n"
    "- Approach a grip from a clear side: a waypoint a few centimetres back along the approach, then the grip.\n"
    "- A closed gripper holding a part drags it along its rail or hinge. Fingers can also push; then put them "
    "behind the thing, low enough to meet it, and move through its centre toward the goal.\n"
    "- Grip at a depth where the fingers have real overlap with the object, and check the object's width against "
    "the gripper's opening. The palm is wide along the closing axis and sits above the tool point: mind tall "
    "neighbours and edges next to the grip.\n"
    "- Carry things high enough to clear what they pass over, lower them until they almost rest, then open. "
    "Something released on a slope or leaning will roll or fall: set it down the way it must stay.\n"
    "- Finish with the gripper open and the tool clear of what it handled. The arm then returns to its start "
    "pose by itself so the camera can see the result.\n"
    "- Each control step moves the tool about 1 cm; opening or closing takes 15 steps. You have {steps_left} "
    "steps left for the whole task: prefer one complete, economical program to several careful ones.\n\n"
    "LATER ROUNDS\n"
    "You also get the image from before your last program, the program, what happened at each waypoint, and the "
    "object table now. Check every success criterion against the image and the measured positions. Set "
    "task_done=true only if all of them hold (then leave measure and waypoints empty). Otherwise say in assessment "
    "what went wrong, using the log, and plan only what is still missing; things have moved, so use the new table "
    "and measure again where needed.\n"
    "Set status=impossible only if the task cannot be done with this robot at all. Be brief everywhere."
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
            step, program = self._plan_round(instruction, obs, view, prev, rnd, tr)
            if step is None:  # no answer from the model (quota, timeout, transport): not a judgement about the task
                return self._done(tr, t0, None, "infrastructure_failure", "a model call failed")
            if step["task_done"]:
                return self._done(tr, t0, True, None)
            if step["status"] == "impossible":
                return self._done(tr, t0, False, "unsupported", step.get("assessment", ""))
            if n == self.opt["max_rounds"]:
                return self._done(tr, t0, False, "manipulation_pose_error", "not done after the last round")
            if self.robot.budget_exhausted():
                return self._done(tr, t0, False, "timeout", "step budget exhausted")
            if program is None:
                return self._done(tr, t0, False, "relation_or_planning_error", rnd.get("program_problems", "no program"))
            exec_log, ex, closed = run_program(self.robot, program)
            rnd["execution"] = exec_log
            rnd["events"] = self.rec.write_events(ex.events, f"round{n}")
            rnd["control_steps"] = int(sum(e.get("steps", 0) for e in exec_log))
            home_cmd = motion_command("go_home", T_to_pose(self.T_home), {"max_steps_per_segment": 150}, self.robot.now())
            # keep holding whatever is held; the agent decides in the next round what to do about it
            home_cmd.parameters.update({"gripper_closed": closed, "pos_tol_m": 0.02, "rot_tol_rad": 0.2})
            home, _ = get_skill("go_home").execute(home_cmd, self.robot, np.inf)
            rnd["returned_home"] = home.status.value == "succeeded"
            prev = {"view": view, "step": step, "execution": exec_log, "gripper_still_closed": closed}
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
        view = {"image": img, "k": k, "grid": (1000, 1000) if norm else (vw, vh),
                "to_cam": (cam_w / 1000.0, cam_h / 1000.0) if norm else (1.0 / k, 1.0 / k)}
        return obs, view

    def _ask(self, system, images, text, tr, key):
        t = time.monotonic()
        data, usage = self.model._ask(system, [encode_png_b64(i) for i in images], text, STEP_SCHEMA)
        tr["timing_s"][key] = time.monotonic() - t
        tot = tr["usage"]
        for k in ("agent_calls", "latency_s", "tokens_in", "tokens_out", "cost_usd"):
            if isinstance(usage.get(k), (int, float)):
                tot[k] = (tot.get(k) or 0) + usage[k]
        tot.setdefault("calls", []).append(dict({k: v for k, v in usage.items() if k != "io_dir"}, kind=key))
        return data

    def _labelled(self, view, marks: Dict[str, List[float]]) -> np.ndarray:
        """The planner image with labels drawn at camera-pixel positions."""
        from PIL import Image, ImageDraw
        im = Image.fromarray(view["image"]).copy()
        d = ImageDraw.Draw(im)
        for name, (u, v) in marks.items():
            u, v = u * view["k"], v * view["k"]
            d.ellipse([u - 5, v - 5, u + 5, v + 5], outline=(255, 40, 40), width=2)
            d.rectangle([u + 7, v - 9, u + 13 + 7 * len(name), v + 5], fill=(0, 0, 0))
            d.text((u + 10, v - 8), name, fill=(255, 255, 0))
        return np.asarray(im)

    def _plan_round(self, instruction, obs, view, prev, rnd, tr):
        """Step calls until the agent declares the task done or delivers a valid program.
        Returns (step, program); step is None when a model call failed."""
        table_z = estimate_table_z(obs)
        objects = scene_objects(obs, table_z)
        g = view["grid"]
        cam_h, cam_w = obs.cameras["side"].rgb.shape[:2]
        table = [dict(o, pixel=[round(o["pixel"][0] * g[0] / cam_w), round(o["pixel"][1] * g[1] / cam_h)])
                 for o in objects]
        rnd["objects"] = objects
        steps_left = self.robot.steps_left()
        system = SYSTEM.format(w=g[0], h=g[1], max_points=self.opt["max_points"],
                               steps_left="an unlimited number of" if steps_left is None else steps_left)
        marks = {o["id"]: o["pixel"] for o in objects}
        text = (f"Instruction: {instruction}\n\nRobot and frame:\n"
                f"{json.dumps(scene_summary(obs, self.cfg.robot, self.T_home))}"
                f"\n\nObject table (numbered on the image):\n{json.dumps(table)}")
        if prev is None:
            images, text = [self._labelled(view, marks)], text + "\n\nThis is the first round. Image 1 is the scene now."
        else:
            images = [prev["view"]["image"], self._labelled(view, marks)]
            last = {k: prev["step"][k] for k in ("success_criteria", "strategy", "waypoints")}
            text += (f"\n\nImage 1: the scene before your last program. Image 2: the scene now.\n\nYour last answer:\n"
                     f"{json.dumps(last)}\n\nWhat happened at each waypoint:\n{json.dumps(prev['execution'])}\n\n"
                     f"The gripper is now {'closed' if prev['gripper_still_closed'] else 'open'} and the arm is back "
                     f"at its start pose.")
        measured: Dict[str, Any] = {}
        step = None
        for call in range(4):  # ask -> [measure -> ask] -> [repair -> ask]
            step = self._ask(system, images, text, tr, f"step_r{rnd['round']}_{call}")
            rnd["step"] = step
            if step is None or step["task_done"] or step["status"] == "impossible":
                return step, None
            if step["measure"] and not step["waypoints"] and call < 2:
                for kp in step["measure"][: self.opt["max_points"]]:
                    p = kp.get("point") or []
                    if len(p) != 2:
                        measured[kp["id"]] = {"what": kp["what"], "error": "point must be [u, v]"}
                        continue
                    uv = (p[0] * view["to_cam"][0], p[1] * view["to_cam"][1])
                    measured[kp["id"]] = dict({"what": kp["what"]}, **measure_point(obs, uv, table_z))
                    marks[kp["id"]] = [float(uv[0]), float(uv[1])]
                rnd["measurements"] = measured
                images = images[:-1] + [self._labelled(view, marks)]
                text += (f"\n\nYour strategy: {step['strategy']}\nMeasured points (now also labelled on the last "
                         f"image):\n{json.dumps(measured)}\nNow write the waypoints.")
                continue
            wps, problems = validate_program(step["waypoints"], self.R_nominal, self.cfg.robot.workspace_bounds_m,
                                             self.cfg.robot.reach or None, self.opt["max_waypoints"])
            if not problems:
                rnd["overlay"] = self.rec.save_overlay(obs.cameras["side"].rgb, {}, marks, f"marks_r{rnd['round']}")
                return step, wps
            rnd.setdefault("rejected_programs", []).append({"waypoints": step["waypoints"], "problems": problems})
            rnd["program_problems"] = "; ".join(problems)
            text += "\n\nYour program was rejected before execution:\n- " + "\n- ".join(problems) + "\nCorrect it."
        return step, None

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
