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
    agent_id, model = "scripted", "none"

    def __init__(self):
        self.calls = []

    def _ask(self, system, images_b64, text, schema):
        self.calls.append((len(images_b64), text))
        if "waypoints" in schema["properties"]:
            import json
            m = json.loads(text.split("Measured geometry of your marked points:\n")[1])
            x, y = m["cube"]["object"]["top_centre_xy_m"]
            z = m["cube"]["object"]["top_z_m"]
            down, across = [0, 0, -1], [0, 1, 0]
            wp = lambda n, p, g: {"name": n, "purpose": n, "position_m": p, "approach": down, "closing_axis": across,  # noqa: E731
                                  "gripper_after_arrival": g}
            return {"reasoning": "from the cube's measured top centre", "expected_result": "cube lifted",
                    "waypoints": [wp("above", [x, y, z + 0.08], "open"), wp("grip", [x, y, z - 0.02], "closed"),
                                  wp("lift", [x, y, z + 0.15], "closed")]}, {"agent_calls": 1}
        done = len(self.calls) > 1
        tu = {"goal_state": "cube in the air", "what_must_move_and_how": "cube, lifted", "strategy": "grip from above",
              "risks": []}
        # the cube's top centre projects near the image centre
        return {"task_done": done, "assessment": "", "task_understanding": tu, "status": "ok",
                "keypoints": [] if done else [{"id": "cube", "what": "the cube", "why_needed": "grip", "point": [63 * 3, 60 * 3]}]}, {"agent_calls": 1}


def test_open_agent_measures_marked_points_and_runs_the_models_program():
    cfg = SparConfig.from_dict({"open_agent": {"enabled": True}})
    robot, model = FakeRobot(), ScriptedModel()
    tr = OpenAgent(cfg, robot, model).run("lift the cube")
    assert tr["claimed_success"] is True and tr["n_attempts"] == 1 and tr["usage"]["agent_calls"] == 3
    m = tr["rounds"][0]["measurements"]["cube"]
    assert abs(m["object"]["top_z_m"] - 0.06) < 0.005 and np.allclose(m["object"]["top_centre_xy_m"], [0.5, 0.0], atol=0.01)
    assert abs(m["surface_normal"][2]) > 0.95
    grip = robot.moves[1]
    assert np.allclose(grip[0], [0.5, 0.0, 0.04], atol=0.012) and robot.grips == [True]
    assert robot.moves[2][1] is True and robot.moves[3][1] is True  # lifted and returned home still holding
    assert model.calls[2][0] == 2  # the review call sees the image before and after


def test_program_validation_reports_problems_the_agent_can_fix():
    R = np.diag([1.0, -1.0, -1.0])
    ws = {"x": [0.2, 1.0], "y": [-0.6, 0.6], "z": [-0.1, 0.8]}
    reach = {"shoulder_xyz_m": [0, 0, 0.333], "tool_length_m": 0.21, "max_wrist_distance_m": 0.74}
    w = {"name": "a", "purpose": "", "position_m": [0.5, 0, 0.1], "approach": [0, 0, -1], "closing_axis": [0, 1, 0],
         "gripper_after_arrival": "open"}
    assert validate_program([w], R, ws, reach, 5)[1] == []
    bad = [dict(w, closing_axis=[0, 0, 1]), dict(w, position_m=[1.5, 0, 0.1]), dict(w, position_m=[0.9, 0, 0.1])]
    probs = validate_program(bad, R, ws, reach, 5)[1]
    assert any("parallel" in p for p in probs) and any("workspace" in p for p in probs) and any("reach" in p for p in probs)
    lean = dict(w, position_m=[0.76, 0, 0.12], approach=[0.34, 0, -0.94])
    assert validate_program([lean], R, ws, reach, 5)[1] == []  # leaning the wrist back restores reach
