"""Open agent plumbing with a synthetic scene, a fake robot and a scripted model (no simulator, no model calls)."""
import numpy as np

from spar import SparConfig
from spar.backends.base import RobotBackend
from spar.geometry import T_to_pose, look_at_T_base_camera, make_T
from spar.open import OpenAgent
from spar.open.program import validate_program
from spar.planning.vlm import VLMPlanner
from spar.types import CameraFrame, CameraIntrinsics, CameraStatus, Observation, RobotState

N = 128


def _scene():
    """Table at z=0 with a 6 cm cube centred at (0.5, 0, 0.03), seen from a camera in front of the robot."""
    K = CameraIntrinsics(fx=150.0, fy=150.0, cx=N / 2, cy=N / 2, width=N, height=N)
    T = look_at_T_base_camera([1.2, 0.0, 0.7], [0.5, 0.0, 0.0])
    vv, uu = np.mgrid[0:N, 0:N]
    rays = np.stack([(uu - K.cx) / K.fx, (vv - K.cy) / K.fy, np.ones_like(uu, float)], -1) @ T[:3, :3].T
    o = T[:3, 3]
    depth = np.full((N, N), np.nan)
    for z_plane, box in ((0.0, None), (0.06, (0.47, 0.53, -0.03, 0.03))):
        t = (z_plane - o[2]) / rays[..., 2]
        p = o + rays * t[..., None]
        ok = t > 0
        if box:
            ok &= (p[..., 0] > box[0]) & (p[..., 0] < box[1]) & (p[..., 1] > box[2]) & (p[..., 1] < box[3])
        zc = t * (rays @ T[:3, 2])
        depth = np.where(ok & (np.isnan(depth) | (zc < depth)), zc, depth)
    return K, T, depth.astype(np.float32)


class FakeRobot(RobotBackend):
    backend_id = "fake"

    def __init__(self):
        self.K, self.Tc, self.depth = _scene()
        self.T = make_T(np.diag([1.0, -1.0, -1.0]), [0.4, 0.0, 0.3])
        self.t, self.moves, self.grips = 0.0, [], []

    def observe(self):
        cam = CameraFrame("side", CameraStatus.AVAILABLE, self.t, rgb=np.zeros((N, N, 3), np.uint8), rgb_intrinsics=self.K,
                          depth_m=self.depth, depth_intrinsics=self.K, validity_mask=np.isfinite(self.depth),
                          T_base_camera=self.Tc)
        return Observation("o", self.t, {"side": cam}, RobotState(self.t, None, T_to_pose(self.T), 0.08, False))

    def now(self): return self.t
    def T_base_world(self): return np.eye(4)
    def tcp_T_base(self): return self.T.copy()
    def gripper_width_m(self): return 0.03
    control_period_s = 0.05

    def servo_to(self, T, pos_tol_m, rot_tol_rad, max_steps, gripper_closed):
        self.T = T.copy(); self.moves.append((T[:3, 3].round(3).tolist(), gripper_closed)); self.t += 1.0
        return True, 10

    def actuate_gripper(self, close, steps):
        self.grips.append(close); return steps


class ScriptedModel(VLMPlanner):
    """Call 1 asks for one measurement, call 2 writes the program from the object table, call 3 reviews."""
    agent_id, model = "scripted", "none"

    def __init__(self, difficulty="simple", knowledge=()):
        self.calls, self.systems, self.schemas = [], [], []
        self.triage = {"task": "lift the cube", "difficulty": difficulty, "hard_points": [], "knowledge": list(knowledge)}

    def _ask(self, system, images_b64, text, schema):
        import json
        if "difficulty" in schema["properties"]:  # the triage call
            return dict(self.triage), {"agent_calls": 1}
        self.systems.append(system); self.schemas.append(schema)
        self.calls.append((len(images_b64), text))
        n = len(self.calls)
        ans = {"assessment": "", "task_done": n == 3, "success_criteria": ["cube in the air"], "challenges": [], "strategy": "grip from above",
               "measure": [], "request_knowledge": [], "calculation": "", "waypoints": [], "status": "ok"}
        if n == 1:
            ans["measure"] = [{"id": "top", "what": "cube top", "point": [63 * 3, 60 * 3]}]  # near the image centre
        if n == 2:
            objs = json.loads(text.split("Object table (numbered on the image):\n")[1].split("\n\n")[0])
            assert len(objs) == 1 and "Measured points" in text
            x, y = objs[0]["top_centre_xy_m"]
            z = objs[0]["top_z_m"]
            wp = lambda name, p, g, **k: dict({"name": name, "position_m": p, "approach": [0, 0, -1],  # noqa: E731
                                              "closing_axis": [0, 1, 0], "gripper_after_arrival": g, "precision": "fine",
                                              "if_blocked": "continue", "must_hold": False}, **k)
            ans["waypoints"] = [wp("above", [x, y, z + 0.08], "open", precision="coarse"),
                                wp("grip", [x, y, z - 0.02], "closed", must_hold=True), wp("lift", [x, y, z + 0.15], "closed")]
        return ans, {"agent_calls": 1}


def test_open_agent_measures_marked_points_and_runs_the_models_program():
    cfg = SparConfig.from_dict({"open_agent": {"enabled": True}})
    robot, model = FakeRobot(), ScriptedModel()
    tr = OpenAgent(cfg, robot, model).run("lift the cube")
    assert tr["claimed_success"] is True and tr["n_attempts"] == 1 and tr["usage"]["agent_calls"] == 4  # triage + 3
    rnd = tr["rounds"][0]
    obj = rnd["objects"][0]
    assert abs(obj["top_z_m"] - 0.06) < 0.005 and np.allclose(obj["top_centre_xy_m"], [0.5, 0.0], atol=0.01)
    m = rnd["measurements"]["top"]
    assert abs(m["surface_normal"][2]) > 0.95 and abs(m["xyz_m"][2] - 0.06) < 0.005
    grip = robot.moves[1]
    assert np.allclose(grip[0], [0.5, 0.0, 0.04], atol=0.012) and robot.grips == [True]
    assert robot.moves[2][1] is True and robot.moves[3][1] is True  # lifted and returned home still holding
    assert model.calls[2][0] == 2  # the review call sees the image before and after


def test_program_aborts_when_the_agent_said_a_block_or_an_empty_grasp_means_failure():
    from spar.open.program import run_program
    R = np.diag([1.0, -1.0, -1.0])
    ws = {"x": [0.2, 1.0], "y": [-0.6, 0.6], "z": [-0.1, 0.8]}
    w = {"name": "a", "position_m": [0.5, 0, 0.1], "approach": [0, 0, -1], "closing_axis": [0, 1, 0],
         "gripper_after_arrival": "closed", "precision": "fine", "if_blocked": "abort", "must_hold": True}
    wps, problems = validate_program([w, dict(w, name="b", gripper_after_arrival="open")], R, ws, None, 5)
    assert not problems
    robot = FakeRobot()
    robot.gripper_width_m = lambda: 0.001  # the fingers close on nothing
    exec_log, _, closed = run_program(robot, wps)
    assert "aborted" in exec_log[1]["skipped"] and closed and len(robot.moves) == 1


def test_open_agent_keeps_gripper_state_between_programs():
    class CarryThenRelease(ScriptedModel):
        def _ask(self, system, images_b64, text, schema):
            answer, usage = super()._ask(system, images_b64, text, schema)
            if "difficulty" in schema["properties"]:
                return answer, usage
            n = len(self.calls)
            if n in (3, 4):
                answer["task_done"] = False
                answer["waypoints"] = [{
                    "name": "carry" if n == 3 else "release",
                    "position_m": [0.5, 0.0, 0.3], "approach": [0, 0, -1],
                    "closing_axis": [0, 1, 0], "gripper_after_arrival": "closed" if n == 3 else "open",
                    "precision": "coarse", "if_blocked": "continue", "must_hold": False,
                }]
            elif n == 5:
                answer["task_done"] = True
            return answer, usage

    robot = FakeRobot()
    cfg = SparConfig.from_dict({"open_agent": {"enabled": True}})
    trace = OpenAgent(cfg, robot, CarryThenRelease()).run("carry the cube, then release it")
    assert trace["claimed_success"] is True
    carry = trace["rounds"][1]["execution"][0]
    release = trace["rounds"][2]["execution"][0]
    assert carry["gripper_during_move"] == "closed"
    assert release["gripper_during_move"] == "closed"
    assert release["gripper_now"] == "open"
    assert robot.grips == [True, False]  # close once, retain the grip across rounds, then release
    assert robot.moves[4][1] is True  # the first carry move after returning home
    assert robot.moves[-1][1] is False  # return home open after releasing


def test_program_validation_reports_problems_the_agent_can_fix():
    R = np.diag([1.0, -1.0, -1.0])
    ws = {"x": [0.2, 1.0], "y": [-0.6, 0.6], "z": [-0.1, 0.8]}
    reach = {"shoulder_xyz_m": [0, 0, 0.333], "tool_length_m": 0.21, "max_wrist_distance_m": 0.74}
    w = {"name": "a", "purpose": "", "position_m": [0.5, 0, 0.1], "approach": [0, 0, -1], "closing_axis": [0, 1, 0],
         "gripper_after_arrival": "open"}
    assert validate_program([w], R, ws, reach, 5)[1] == []
    bad = [dict(w, closing_axis=[0, 0, 1]), dict(w, position_m=[1.5, 0, 0.1]), dict(w, position_m=[0.95, 0, 0.1])]
    probs = validate_program(bad, R, ws, reach, 5)[1]
    assert any("parallel" in p for p in probs) and any("workspace" in p for p in probs) and any("reach" in p for p in probs)
    lean = dict(w, position_m=[0.82, 0, 0.12], approach=[0.34, 0, -0.94])
    assert validate_program([lean], R, ws, reach, 5)[1] == []  # leaning the wrist back restores reach


def test_simple_task_gets_the_core_prompt_only_and_a_hard_one_gets_its_knowledge():
    cfg = SparConfig.from_dict({"open_agent": {"enabled": True}})
    simple = ScriptedModel("simple", ["grip_security"])  # entries picked for a simple task are ignored
    OpenAgent(cfg, FakeRobot(), simple).run("lift the cube")
    assert "KNOWLEDGE FOR THIS TASK" not in simple.systems[0] and "MORE KNOWLEDGE" in simple.systems[0]
    assert "challenges" not in simple.schemas[0]["properties"]
    hard = ScriptedModel("hard", ["grip_security", "nonexistent"])
    tr = OpenAgent(cfg, FakeRobot(), hard).run("lift the cube")
    assert "KNOWLEDGE FOR THIS TASK" in hard.systems[0] and "Keeping a secure hold" in hard.systems[0]
    assert "challenges" in hard.schemas[0]["properties"] and tr["knowledge"] == ["grip_security"]
    assert "grip_security" not in hard.systems[0].split("MORE KNOWLEDGE")[1]


def test_agent_can_ask_for_more_knowledge_before_planning():
    class Asking(ScriptedModel):
        asked = False

        def _ask(self, system, images_b64, text, schema):
            if "difficulty" in schema["properties"] or self.asked:
                return super()._ask(system, images_b64, text, schema)
            self.asked = True  # the first planning call only asks for knowledge; the script starts after it
            self.systems.append(system)
            return {"assessment": "", "task_done": False, "success_criteria": [], "challenges": [], "strategy": "",
                    "measure": [], "request_knowledge": ["hand_clearance"], "calculation": "", "waypoints": [],
                    "status": "ok"}, {"agent_calls": 1}

    cfg = SparConfig.from_dict({"open_agent": {"enabled": True}})
    model = Asking()
    OpenAgent(cfg, FakeRobot(), model).run("lift the cube")
    assert "Clearance of the whole hand" not in model.systems[0] and "Clearance of the whole hand" in model.systems[1]


def test_contact_trouble_in_the_log_retrieves_the_blocked_moves_entry():
    from spar.open.agent import contact_trouble
    ok = [{"name": "a", "reached": True}, {"name": "b", "reached": False, "stopped_by_resistance": True}]
    assert not contact_trouble(ok)  # being stopped is normal for a push or a press
    assert contact_trouble(ok + [{"name": "c", "skipped": "aborted: nothing between the fingers after closing at b"}])
    assert contact_trouble([{"name": "g", "something_between_fingers": False}])
    assert contact_trouble([{"name": "m", "lost_grip": True}])


def test_round_things_are_centred_on_their_axis_and_boxes_are_left_alone():
    """One view shows only the camera side of a can: its centre is the fitted axis, not the middle of that side."""
    from spar.open.measure import _object_geometry
    rng = np.random.default_rng(0)
    ang = rng.uniform(np.radians(-60), np.radians(60), 600)  # the 120 degrees facing a camera at +x
    z = rng.uniform(0.0, 0.08, 600)
    can = np.stack([0.5 + 0.033 * np.cos(ang), 0.1 + 0.033 * np.sin(ang), z], 1) + rng.normal(0, 0.0007, (600, 3))
    geo = _object_geometry(can, table_z=-0.01)
    assert np.allclose(geo["top_centre_xy_m"], [0.5, 0.1], atol=0.004) and abs(geo["round_diameter_m"] - 0.066) < 0.006
    assert geo["bounds_min_m"][0] < 0.47 and geo["bounds_max_m"][0] > 0.53  # completed to the whole body
    face = np.stack([np.full(600, 0.53), rng.uniform(0.07, 0.13, 600), z], 1) + rng.normal(0, 0.0007, (600, 3))
    assert "round_diameter_m" not in _object_geometry(face, table_z=-0.01)  # a flat face has no axis


def test_until_blocked_runs_past_the_given_point_and_reports_where_the_stop_was():
    """A drawer's stop is found by running into it: the log gives the travel, and says so when nothing stopped it."""
    from spar.open.program import run_program

    class Walled(FakeRobot):
        wall_y = 0.13  # the tool cannot go beyond this

        def servo_to(self, T, pos_tol_m, rot_tol_rad, max_steps, gripper_closed):
            goal = T[:3, 3].copy()
            step = np.clip(goal - self.T[:3, 3], -0.01 * max_steps, 0.01 * max_steps)
            self.T[:3, 3] = self.T[:3, 3] + step
            self.T[1, 3] = min(self.T[1, 3], self.wall_y)
            return bool(np.linalg.norm(self.T[:3, 3] - goal) < pos_tol_m), max_steps

    R = np.diag([1.0, -1.0, -1.0])
    ws = {"x": [0.2, 1.0], "y": [-0.6, 0.6], "z": [-0.1, 0.8]}
    w = {"name": "pull", "position_m": [0.4, 0.10, 0.3], "approach": [0, 0, -1], "closing_axis": [1, 0, 0],
         "gripper_after_arrival": "closed", "precision": "fine", "if_blocked": "abort", "must_hold": False,
         "until_blocked": True}
    wps, problems = validate_program([w], R, ws, None, 5)
    assert not problems and wps[0].until_blocked
    log, _, _ = run_program(Walled(), wps)
    assert log[0]["stopped_by_resistance"] and abs(log[0]["travel_m"] - 0.13) < 0.005
    assert abs(log[0]["stopped_relative_to_given_point_m"] - 0.03) < 0.005 and "skipped" not in log[0]
    free = Walled()
    free.wall_y = 9.0
    log, _, _ = run_program(free, wps)
    assert not log[0]["stopped_by_resistance"] and abs(log[0]["travel_m"] - 0.20) < 0.021 and "note" in log[0]
