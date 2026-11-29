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
from spar.open.knowledge import catalog, load_library, render, valid
from spar.open.measure import measure_point, scene_objects, scene_summary
from spar.open.program import WAYPOINT_SCHEMA, run_program, validate_program
from spar.perception.scene import estimate_table_z
from spar.planning.vlm import VLMPlanner, _planner_view, encode_png_b64
from spar.skills import get_skill
from spar.skills.motion import motion_command
from spar.trace import NullRecorder

log = logging.getLogger("spar.open")

DEFAULTS = {"max_rounds": 3, "max_waypoints": 24, "max_points": 8, "view_px": 1024,
            # triage: one short call before the first plan rates the task and picks knowledge entries for it; off =
            # every entry is put into the prompt and the agent always lists its challenges
            "triage": True,
            # execution: 'sparse' runs the whole program, then the arm returns to its start pose and the next
            # round reviews; 'stepwise' runs one waypoint, observes from where the arm is and asks again for the
            # rest (same rounds, same return home when the program ends or aborts). Ablation of the execution mode.
            "execution": "sparse",
            # guard against a runaway episode: model calls per episode; reaching it ends the episode as 'call_cap'
            "max_model_calls": 80}

STEPWISE_NOTE = (
    "STEPWISE EXECUTION\n"
    "Your program is executed one waypoint at a time. After each waypoint you are shown the scene again, with the "
    "arm where that waypoint left it and the gripper in its state, and you write the program for everything that "
    "still remains from the tool's current position; again only its first waypoint is executed. A program with a "
    "single waypoint ends the current program: after that waypoint the arm returns to its start pose and you review "
    "the result as described under LATER ROUNDS. An abort also ends it.")

_STEP_PROPERTIES = {
    "assessment": {"type": "string"},
    "task_done": {"type": "boolean"},
    "success_criteria": {"type": "array", "items": {"type": "string"}},
    "challenges": {"type": "array", "items": {
        "type": "object",
        "properties": {"difficulty": {"type": "string"}, "how_the_plan_handles_it": {"type": "string"}},
        "required": ["difficulty", "how_the_plan_handles_it"], "additionalProperties": False}},
    "strategy": {"type": "string"},
    "measure": {"type": "array", "items": {
        "type": "object",
        "properties": {"id": {"type": "string"}, "what": {"type": "string"},
                       "point": {"type": "array", "items": {"type": "number"}}},
        "required": ["id", "what", "point"], "additionalProperties": False}},
    "request_knowledge": {"type": "array", "items": {"type": "string"}},
    "calculation": {"type": "string"},
    "waypoints": {"type": "array", "items": WAYPOINT_SCHEMA},
    "status": {"type": "string", "enum": ["ok", "impossible"]},
}


def step_schema(with_challenges: bool) -> Dict[str, Any]:
    props = {k: v for k, v in _STEP_PROPERTIES.items() if with_challenges or k != "challenges"}
    props["request_knowledge"] = {"type": "array", "items": {"type": "string", "enum": list(load_library())}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def triage_schema() -> Dict[str, Any]:
    props = {"task": {"type": "string"},
             "difficulty": {"type": "string", "enum": ["simple", "moderate", "hard"]},
             "hard_points": {"type": "array", "items": {"type": "string"}},
             "knowledge": {"type": "array", "items": {"type": "string", "enum": list(load_library())}}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


TRIAGE_SYSTEM = (
    "You prepare a robot manipulation task for planning. From the instruction, the image and the object table say:\n"
    "- task: what has to happen physically (which objects, which parts move, the end state), one or two sentences.\n"
    "- difficulty: 'simple' when one free-standing object of ordinary size is picked up and put on or into a clear, "
    "open target, with nothing tall or tight nearby, no part that moves on a rail or hinge, and nothing to push; "
    "'moderate' when exactly one thing makes it harder (a tight or tall surrounding, a thin, flat or slippery "
    "object, a far target, a part that moves, a relation that must be met precisely); 'hard' when several of these "
    "combine or the task has several steps.\n"
    "- hard_points: up to 3 short lines on what could go wrong in this scene (empty when simple).\n"
    "- knowledge: ids of the entries below that apply to this task (none when simple). Pick only an entry that "
    "answers a specific difficulty you can name in this scene, usually 1 to 3 and never more than 3; leave out "
    "entries that merely might help.\n"
    "Knowledge entries (id: when it applies):\n{catalog}\nBe brief."
)

SYSTEM = (
    "You control a robot arm and must work out by yourself how to do a manipulation task. The robot is a 7-joint "
    "arm with a parallel-jaw gripper, fixed at the far side of the table (top of the image). It moves its tool "
    "point in straight lines between waypoints that you choose; the gripper can only open and close. Which "
    "object, which part, from which side and with how many motions is your decision.\n\n"
    "WHAT YOU GET\n"
    "- The task instruction and an image from a fixed camera. Free-standing objects are numbered on the image, and "
    "a table gives each one's measured geometry in the robot base frame (metres): top centre, top height, bounds, "
    "and its narrow and wide axes with their widths. The numbers carry no identity and are reassigned every round: "
    "match them to what you see. The robot's own arm can appear in the table. Large fixtures and thin flat things "
    "are not in the table. The camera sees only the side of an object that faces it: an entry with "
    "round_diameter_m is a round thing completed about its axis (its centre and bounds are those of the whole "
    "body); any other entry covers the visible side only, so the object's middle lies further from the camera.\n"
    "- Facts about the robot, the gripper's size and the coordinate frame.\n"
    "- You cannot judge distances from an image. For anything not in the table (a handle, a knob, a door edge, a "
    "spot on a surface, a flat object) request a measurement: list it in measure with an id and its image point "
    "[u, v], u to the right and v downward from the top-left corner, on a grid {w} wide and {h} high spanning the "
    "whole image. Each point returns its 3D position, surface normal and local shape (longest direction and "
    "extents). Mark points on the visible surface of the thing itself, away from its edges; two points along a "
    "bar give its axis; a point on the face a part is mounted on gives, by its normal, the direction a drawer "
    "moves. Ask only for what your calculation needs, at most {max_points} points.\n"
    "- Knowledge: guidance on manipulation. Entries chosen for this task are at the end of these instructions; the "
    "others are listed there by id, and you can ask for any of them in request_knowledge (with empty waypoints) "
    "when a failure or a new difficulty calls for it.\n\n"
    "WHAT YOU ANSWER\n"
    "- success_criteria: the conditions that must hold at the end, in checkable terms with numbers where a number "
    "can be measured. Read the instruction strictly: every object and every relation it names, at the level the "
    "full task needs.\n"
    "- challenges (when asked for): what is hard in this task in this scene and how the plan deals with each, one "
    "line each, 2 to 4 items. Think about what keeps the part under control, what the whole hand will touch, "
    "reach, and how the end state will be judged.\n"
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
    "arriving. It starts open in the first round; later rounds keep the state reported in the feedback.\n"
    "- precision: 'coarse' (within 2 cm, for moving through free space: faster) or 'fine' (within 4 mm, for "
    "grasping, contact and placing).\n"
    "- if_blocked: what it means if the tool is stopped before arriving. 'continue' when being stopped is part of "
    "the plan (pushing a part to its end stop, pressing down); 'abort' when it means the plan has failed (an "
    "approach or a carry that should have been free).\n"
    "- must_hold: true on a closing waypoint if the rest of the program depends on something being held; the "
    "program then aborts when the fingers close on nothing or the grip is lost on the way.\n"
    "- until_blocked: true when the move should end at a physical stop whose exact place you do not know (a "
    "drawer or door at the end of its travel, a button pressed home). position_m is then where you expect the "
    "stop; the tool keeps going in the same direction, up to 10 cm further, until something stops it. False for "
    "every other move.\n\n"
    "HOW MOTION BEHAVES\n"
    "- The tool moves in a straight line to the next waypoint while turning to the new orientation. Add waypoints "
    "where a straight line would hit something, and approximate an arc with several short segments.\n"
    "- Approach a grip from a clear side: a waypoint a few centimetres back along the approach, then the grip. Grip "
    "where the fingers have real overlap with the object, and check its width against the gripper's opening.\n"
    "- A closed gripper holding a part drags it along its rail or hinge. Fingers can also push.\n"
    "- Opening, closing or turning a part goes all the way to its end stop: use until_blocked for that move. The "
    "part is at its stop only if the log says the move was stopped by resistance, and travel_m is how far it went: "
    "compare it with the travel the part should have, because a jam also stops the tool.\n"
    "- Carry things high enough to clear what they pass over, lower them until they almost rest, then open.\n"
    "- Put a placed object as near the centre of its target as you can: aim the object's own centre (not the "
    "tool point) at the target's centre, and verify by measuring the object itself, not from where it was "
    "released.\n"
    "- Finish with the gripper open and the tool clear of what it handled. The arm then returns to its start "
    "pose by itself so the camera can see the result.\n"
    "- Each control step moves the tool about 1 cm; opening or closing takes 15 steps. You have {steps_left} "
    "steps left for the whole task: prefer one complete, economical program to several careful ones.\n\n"
    "LATER ROUNDS\n"
    "You also get the image from before your last program, the program, what happened at each waypoint (reached or "
    "not, stopped by resistance, and, while the gripper is closed, the finger gap on arrival: near zero means the "
    "part is no longer held) and the object table now. Things have moved: use the new table and measure again "
    "where needed. Find the physical cause of a failure from the log and the two images. If an attempt failed "
    "with a mechanism, do not repeat it with small numeric changes: change what causes the failure (the contact or "
    "grip, the approach direction, the order, free a blocked path first). Plan only what is still missing.\n"
    "Before declaring the task done: your eyes on the image are not a measurement. For every criterion about a "
    "position, a distance or a relation, find the number in the table or request a measurement (waypoints empty) "
    "and write it in assessment next to its threshold. A value within about 2 cm of its threshold, or a part that "
    "is hard to see, counts as not yet satisfied. Cross-check the log against the claim: a move stopped earlier "
    "than planned or a large position error is evidence that something unplanned happened: explain or act on it. "
    "Set task_done=true only when every criterion holds by measurement and nothing in the log contradicts it (then "
    "leave measure and waypoints empty). Set status=impossible only if the task cannot be done with this robot at all.\n\n"
    "Think and write as briefly and clearly as you can: only what the decision needs, no restating of these "
    "instructions, the table or the log."
)


def contact_trouble(log: List[Dict[str, Any]]) -> bool:
    """The execution went wrong in a way that is about contact: the program aborted, or a grip closed on nothing."""
    return any("aborted" in str(e.get("skipped", "")) or e.get("lost_grip") or e.get("something_between_fingers") is False
               for e in log)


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
        self.difficulty, self.hard_points, self.knowledge, self.triage = "hard", [], [], None
        prev: Optional[Dict[str, Any]] = None
        for n in range(self.opt["max_rounds"] + 1):  # the last iteration only reviews
            obs, view = self._observe()
            rnd: Dict[str, Any] = {"round": n, "observation": self.rec.save_observation(obs, f"round{n}")}
            tr["rounds"].append(rnd)
            step, program = self._plan_round(instruction, obs, view, prev, rnd, tr)
            if step is None:  # no answer from the model (quota, timeout, transport): not a judgement about the task
                return self._no_answer(tr, t0)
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
            start_closed = prev["gripper_still_closed"] if prev is not None else False
            if self.opt["execution"] == "stepwise":
                exec_log, closed, step, stop = self._run_stepwise(instruction, view, step, program, start_closed, rnd, tr)
                rnd["execution"] = exec_log
                rnd["control_steps"] = int(sum(e.get("steps", 0) for e in exec_log))
                if stop == "no_answer":
                    return self._no_answer(tr, t0)
                if stop is not None:
                    return self._done(tr, t0, *stop)
            else:
                exec_log, ex, closed = run_program(self.robot, program, start_closed=start_closed)
                rnd["execution"] = exec_log
                rnd["events"] = self.rec.write_events(ex.events, f"round{n}")
                rnd["control_steps"] = int(sum(e.get("steps", 0) for e in exec_log))
            home_cmd = motion_command("go_home", T_to_pose(self.T_home), {"max_steps_per_segment": 150}, self.robot.now())
            # keep holding whatever is held; the agent decides in the next round what to do about it
            home_cmd.parameters.update({"gripper_closed": closed, "pos_tol_m": 0.02, "rot_tol_rad": 0.2})
            home, _ = get_skill("go_home").execute(home_cmd, self.robot, np.inf)
            rnd["returned_home"] = home.status.value == "succeeded"
            if contact_trouble(exec_log) and "blocked_moves" not in self.knowledge:  # retrieve by the log, not by asking
                self.knowledge = valid(self.knowledge + ["blocked_moves"])
                rnd["knowledge_added_by_log"] = ["blocked_moves"]
            prev = {"view": view, "step": step, "execution": exec_log, "gripper_still_closed": closed}
        return self._done(tr, t0, False, "manipulation_pose_error")

    # ----------------------------------------------------------------------------------------------- helpers
    def _no_answer(self, tr, t0):
        if tr.get("call_cap_hit"):
            return self._done(tr, t0, False, "call_cap", f"{self.opt['max_model_calls']} model calls reached")
        return self._done(tr, t0, None, "infrastructure_failure", "a model call failed")

    def _run_stepwise(self, instruction, view0, step, program, closed, rnd, tr):
        """One program, executed one waypoint at a time with a model call after each. The arm stays where each
        waypoint leaves it; gripper and grip state carry over. Ends when the program written last has a single
        waypoint, on an abort, when the step budget is spent, or when the agent says the task is done (the round
        loop then returns the arm home and reviews, as in sparse execution).
        Returns (log, closed, effective step, stop); stop is None (go home and review), "no_answer", or
        (claimed, failure, detail) to end the episode."""
        log_all, executed, holding, k = [], [], False, 0
        rnd["substeps"] = []
        while True:
            wlog, ex, closed = run_program(self.robot, program[:1], start_closed=closed, start_holding=holding)
            holding = ex.holding
            log_all += wlog
            executed.append(step["waypoints"][0])
            sub = rnd["substeps"][-1] if rnd["substeps"] else {"index": 0, "planned_waypoints": len(program)}
            if not rnd["substeps"]:
                rnd["substeps"].append(sub)
            sub.update(execution=wlog, events=self.rec.write_events(ex.events, f"round{rnd['round']}_w{k}"))
            rest = program[1:]
            why = ex.aborted or ("step budget exhausted" if self.robot.budget_exhausted() else "")
            if why or not rest:  # an aborted or exhausted program shows its unexecuted rest as skipped, as in sparse
                log_all += [{"name": w.name, "skipped": why} for w in rest] if why else []
                return log_all, closed, dict(step, waypoints=executed + step["waypoints"][1:]), None
            k += 1
            obs, view = self._observe()
            sub = {"index": k, "round": f"{rnd['round']}w{k}", "observation": self.rec.save_observation(obs, f"round{rnd['round']}_w{k}")}
            rnd["substeps"].append(sub)
            mid = {"view0": view0, "step": step, "log": log_all, "closed": closed,
                   "tool": self.robot.tcp_T_base()[:3, 3].round(3).tolist()}
            new_step, new_program = self._plan_round(instruction, obs, view, None, sub, tr, mid=mid)
            eff = dict(step, waypoints=executed + step["waypoints"][1:])
            if new_step is None:
                return log_all, closed, eff, "no_answer"
            if new_step["task_done"]:
                return log_all, closed, eff, None
            if new_step["status"] == "impossible":
                return log_all, closed, eff, (False, "unsupported", new_step.get("assessment", ""))
            if new_program is None:
                return log_all, closed, eff, (False, "relation_or_planning_error", sub.get("program_problems", "no program"))
            sub["planned_waypoints"] = len(new_program)
            step, program = new_step, new_program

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

    def _ask(self, system, images, text, tr, key, schema):
        if (tr["usage"].get("agent_calls") or 0) >= self.opt["max_model_calls"]:
            tr["call_cap_hit"] = True
            return None
        t = time.monotonic()
        data, usage = self.model._ask(system, [encode_png_b64(i) for i in images], text, schema)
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

    def _system(self, grid, steps_left) -> str:
        """The core instructions, then the knowledge entries chosen for this task, then the ids of the others."""
        parts = [SYSTEM.format(w=grid[0], h=grid[1], max_points=self.opt["max_points"],
                               steps_left="an unlimited number of" if steps_left is None else steps_left)]
        if self.knowledge:
            parts.append("KNOWLEDGE FOR THIS TASK\n" + render(self.knowledge))
        rest = [i for i in load_library() if i not in self.knowledge]
        if rest:
            parts.append("MORE KNOWLEDGE (ask by id in request_knowledge)\n" + catalog(rest))
        if self.opt["execution"] == "stepwise":
            parts.append(STEPWISE_NOTE)
        return "\n\n".join(parts)

    def _triage(self, text, image, tr, rnd) -> bool:
        """Rate the task and pick knowledge entries. False when the model call failed."""
        if not self.opt["triage"]:  # baseline: all knowledge, challenges asked for
            self.difficulty, self.knowledge = "hard", list(load_library())
            return True
        data = self._ask(TRIAGE_SYSTEM.format(catalog=catalog()), [image], text, tr, "triage", triage_schema())
        if data is None:
            return False
        self.triage = rnd["triage"] = tr["triage"] = data
        self.difficulty = data["difficulty"]
        self.hard_points = list(data.get("hard_points") or [])
        self.knowledge = [] if self.difficulty == "simple" else valid(data.get("knowledge") or [])
        return True

    def _plan_round(self, instruction, obs, view, prev, rnd, tr, mid=None):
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
        marks = {o["id"]: o["pixel"] for o in objects}
        text = (f"Instruction: {instruction}\n\nRobot and frame:\n"
                f"{json.dumps(scene_summary(obs, self.cfg.robot, self.T_home))}"
                f"\n\nObject table (numbered on the image):\n{json.dumps(table)}")
        if mid is not None:  # stepwise, inside a program: the arm is where the last waypoint left it
            images = [mid["view0"]["image"], self._labelled(view, marks)]
            last = {k: mid["step"][k] for k in ("success_criteria", "challenges", "strategy", "waypoints") if k in mid["step"]}
            text += (f"\n\nYou are in the middle of your program. Image 1: the scene before this program. Image 2: "
                     f"the scene now, with the arm where the last waypoint left it (not at its start pose).\n\n"
                     f"The program you wrote last (its first waypoint has now been executed):\n{json.dumps(last)}\n\n"
                     f"What happened at each waypoint of this program so far:\n{json.dumps(mid['log'])}\n\n"
                     f"The gripper is now {'closed' if mid['closed'] else 'open'} and the tool point is at "
                     f"{mid['tool']}. Write the program for everything that remains from here.")
        elif prev is None:
            images, text = [self._labelled(view, marks)], text + "\n\nThis is the first round. Image 1 is the scene now."
            if not self._triage(text, images[0], tr, rnd):
                return None, None
        else:
            images = [prev["view"]["image"], self._labelled(view, marks)]
            last = {k: prev["step"][k] for k in ("success_criteria", "challenges", "strategy", "waypoints") if k in prev["step"]}
            text += (f"\n\nImage 1: the scene before your last program. Image 2: the scene now.\n\nYour last answer:\n"
                     f"{json.dumps(last)}\n\nWhat happened at each waypoint:\n{json.dumps(prev['execution'])}\n\n"
                     f"The gripper is now {'closed' if prev['gripper_still_closed'] else 'open'} and the arm is back "
                     f"at its start pose.")
        if self.difficulty != "simple" and self.hard_points:
            text += f"\n\nPoints to watch in this scene (difficulty {self.difficulty}): {json.dumps(self.hard_points)}"
        measured: Dict[str, Any] = {}
        step = None
        for call in range(4):  # ask -> [measure / knowledge -> ask] -> [repair -> ask]
            step = self._ask(self._system(g, steps_left), images, text, tr, f"step_r{rnd['round']}_{call}",
                             step_schema(self.difficulty != "simple"))
            rnd["step"] = step
            asks = bool(step and step["measure"] and not step["waypoints"] and call < 2)
            if step is None or (step["task_done"] and not asks) or step["status"] == "impossible":
                return step, None
            new_k = valid(step.get("request_knowledge") or []) if not step["waypoints"] else []
            new_k = [i for i in new_k if i not in self.knowledge]
            if new_k and call < 3:
                self.knowledge = valid(self.knowledge + new_k)
                rnd.setdefault("knowledge_requests", []).append(new_k)
                text += "\n\nThe guidance you asked for is now in the instructions: " + ", ".join(new_k) + "."
                if not asks:
                    continue
            if asks:  # also while reviewing: a verdict that needs a measurement waits for it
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
        tr["knowledge"] = list(getattr(self, "knowledge", []))
        tr["claimed_success"] = claimed
        tr["failure_category"] = failure
        if detail:
            tr["failure_detail"] = detail
        tr["n_attempts"] = sum(1 for r in tr["rounds"] if "execution" in r)
        tr["attempts"] = tr["rounds"]
        tr["timing_s"]["agent_total"] = time.monotonic() - t0
        tr["sim_time_s"] = self.robot.now()
        return tr
