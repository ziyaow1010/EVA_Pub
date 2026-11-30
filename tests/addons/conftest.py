"""CPU stand-ins for the add-on tests: a synthetic RGB-D table scene seen from above, a robot that teleports and
carries boxes, and an OpenAI-compatible model server that answers from a script. No simulator, no GPU."""
import io
import json

import numpy as np
import pytest

from spar.backends.base import RobotBackend
from spar.types import CameraFrame, CameraIntrinsics, CameraStatus, Observation, Pose, RobotState

N = 256          # image size (px)
F = 256.0        # focal length (px): about 4 mm per pixel on the table
CAM_T = np.eye(4)
CAM_T[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])  # optical axis straight down
CAM_T[:3, 3] = [0.5, 0.0, 1.0]
K = CameraIntrinsics(fx=F, fy=F, cx=N / 2, cy=N / 2, width=N, height=N)


def to_px(x, y, z=0.0):
    """pixel (u, v) of a base-frame point"""
    pc = CAM_T[:3, :3].T @ (np.array([x, y, z]) - CAM_T[:3, 3])
    return [float(K.cx + F * pc[0] / pc[2]), float(K.cy + F * pc[1] / pc[2])]


class Scene:
    """Boxes on a table at z = 0: name -> dict(xy, size_xy, height, base_z, colour)."""

    def __init__(self, boxes):
        self.boxes = {k: dict(v, base_z=v.get("base_z", 0.0)) for k, v in boxes.items()}
        self.held = None

    def top(self, b):
        return b["base_z"] + b["height"]

    def render(self, t):
        vv, uu = np.mgrid[0:N, 0:N]
        rays = np.stack([(uu - K.cx) / F, (vv - K.cy) / F, np.ones((N, N))], -1) @ CAM_T[:3, :3].T
        depth = np.ones((N, N), np.float32)  # the table
        rgb = np.full((N, N, 3), 120, np.uint8)
        for name, b in sorted(self.boxes.items(), key=lambda kv: self.top(kv[1])):
            if name == self.held:
                continue
            s = 1.0 - self.top(b)
            xy = CAM_T[:2, 3] + s * rays[..., :2]
            inside = np.all(np.abs(xy - np.asarray(b["xy"])) <= np.asarray(b["size_xy"]) / 2, axis=-1)
            depth[inside] = s
            rgb[inside] = b.get("colour", (200, 30, 30))
        cam = CameraFrame("side", CameraStatus.AVAILABLE, t, rgb=rgb, rgb_intrinsics=K, depth_m=depth,
                          depth_intrinsics=K, validity_mask=np.isfinite(depth), T_base_camera=CAM_T.copy())
        return cam

    def box_under(self, xy, z):
        for name, b in self.boxes.items():
            if np.all(np.abs(np.asarray(xy) - b["xy"]) <= np.asarray(b["size_xy"]) / 2 + 0.01) \
                    and b["base_z"] - 0.01 < z < self.top(b) + 0.01:
                return name
        return None

    def support_top(self, xy, size_xy, skip):
        z = 0.0
        for name, b in self.boxes.items():
            if name != skip and np.all(np.abs(np.asarray(xy) - b["xy"]) < (np.asarray(b["size_xy"]) + size_xy) / 2):
                z = max(z, self.top(b))
        return z


class FakeRobot(RobotBackend):
    """Moves arrive at once; closing the gripper on a box narrower than the opening holds it; opening the gripper
    sets the box down under the tool."""
    backend_id = "fake"

    def __init__(self, scene, budget_steps=5000):
        self.scene = scene
        self.T = np.eye(4)
        self.T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        self.T[:3, 3] = [0.45, 0.0, 0.45]
        self.width, self.t, self.steps, self.budget = 0.08, 0.0, 0, budget_steps
        self.n_obs = 0

    def observe(self):
        self.n_obs += 1
        wrist = CameraFrame("robot0_eye_in_hand", CameraStatus.UNAVAILABLE, self.t)
        return Observation(f"obs{self.n_obs}", self.t, {"side": self.scene.render(self.t), "wrist": wrist},
                           RobotState(self.t, None, Pose(self.T[:3, 3].tolist(), [1.0, 0, 0, 0]), self.width,
                                      self.width < 0.07))

    def capture_highres(self, camera="side", size_px=1024):
        raise NotImplementedError

    def budget_exhausted(self):
        return self.steps >= self.budget

    def now(self):
        return self.t

    def T_base_world(self):
        return np.eye(4)

    def tcp_T_base(self):
        return self.T.copy()

    def gripper_width_m(self):
        return self.width

    def servo_to(self, T, pos_tol_m, rot_tol_rad, max_steps, gripper_closed):
        self.T = np.array(T, float)
        self.steps += 5
        self.t += 0.05
        return True, 5

    def actuate_gripper(self, close, steps):
        self.steps += steps
        self.t += 0.05
        sc = self.scene
        if close and sc.held is None:
            name = sc.box_under(self.T[:2, 3], self.T[2, 3])
            if name is not None and min(sc.boxes[name]["size_xy"]) < 0.08:
                sc.held, self.width = name, float(min(sc.boxes[name]["size_xy"]))
            else:
                self.width = 0.0
        elif not close:
            if sc.held is not None:
                b = sc.boxes[sc.held]
                b["xy"] = self.T[:2, 3].tolist()
                b["base_z"] = sc.support_top(b["xy"], np.asarray(b["size_xy"]), sc.held)
                sc.held = None
            self.width = 0.08
        return steps

    def control_period_s(self):
        return 0.05


class FakeServer:
    """OpenAI-compatible endpoint: `plan(body) -> dict` answers planning requests (they have a system message),
    `marks(body) -> dict` answers the numbered-selection request (one user turn with two images)."""

    def __init__(self, plan, marks=None):
        self.plan, self.marks = plan, marks
        self.bodies = []

    def __call__(self, req, timeout=None):
        body = json.loads(req.data.decode())
        self.bodies.append(body)
        is_plan = body["messages"][0]["role"] == "system"
        reply = self.plan(body) if is_plan else self.marks(body)
        resp = {"choices": [{"message": {"content": json.dumps(reply)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50}}
        return io.BytesIO(json.dumps(resp).encode())


def plan_json(objects, calls, status="ok"):
    """A planner answer on the 0-1000 grid (coord_space norm1000, as the Qwen configs). objects: id -> (description,
    role, x, y, half size) in the base frame; calls: skill-call fields (pick, place, placement, ...)."""
    g = 1000.0 / N
    objs = []
    for oid, (desc, role, x, y, half) in objects.items():
        u, v = to_px(x, y)
        bb = [to_px(x + half, y + half), to_px(x - half, y - half)]
        box = [min(bb[0][0], bb[1][0]), min(bb[0][1], bb[1][1]), max(bb[0][0], bb[1][0]), max(bb[0][1], bb[1][1])]
        objs.append({"object_id": oid, "description": desc, "role": role, "point_px": [g * u, g * v],
                     "bbox_px": [g * c for c in box]})
    sc = []
    for c in calls:
        call = {"skill_name": "pick_place", "grasp_strategy": "top_down_center", "grasp_point_px": [],
                "grasp_reason": "", "approach": "top_down", "approach_reason": "", "placement": "on_top",
                "relation_constraints": [], "termination": ""}
        call.update(c)
        sc.append(call)
    return {"task_understanding": {"goal_state": "", "constraints": [], "target_object_analysis": "", "steps": []},
            "objects": objs, "skill_calls": sc, "status": status, "rationale": ""}


@pytest.fixture
def world():
    """(Scene, FakeRobot, FakeServer, plan_json, to_px) factory pieces"""
    return {"Scene": Scene, "FakeRobot": FakeRobot, "FakeServer": FakeServer, "plan_json": plan_json,
            "to_px": to_px}
