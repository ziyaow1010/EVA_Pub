"""spar_real.record: timeline, totals, index and labels (no hardware)."""
import json
import os

import numpy as np

from spar_real.record import Timeline, append_index, label, next_trial, read_index, summarize_timeline


def test_wrap_logs_duration_and_errors(tmp_path):
    tl = Timeline(str(tmp_path / "timeline.jsonl"))

    class Obj:
        def f(self, x):
            return x + 1

        def bad(self):
            raise ValueError("no")

    o = Obj()
    tl.wrap(o, "f", "model", lambda a, k, r: f"call{a[0]}", lambda a, k, r: {"result": r})
    tl.wrap(o, "bad", "arm")
    tl.wrap(o, "f", "model")  # wrapping twice keeps one layer
    assert o.f(2) == 3
    try:
        o.bad()
    except ValueError:
        pass
    tl.write()
    evs = [json.loads(l) for l in open(tl.path)]
    assert [e["name"] for e in evs] == ["call2", "bad"]
    assert evs[0]["result"] == 3 and evs[0]["cat"] == "model"
    assert "ValueError" in evs[1]["error"]


def test_summary_counts_overlaps_once():
    evs = [{"t0": 0, "t1": 10, "cat": "plan", "name": "p"},
           {"t0": 1, "t1": 4, "cat": "model", "name": "a", "cli_duration_api_s": 2.5},
           {"t0": 3, "t1": 6, "cat": "model", "name": "b", "cli_duration_api_s": 2.0},
           {"t0": 10, "t1": 30, "cat": "execute", "name": "run_program"}]
    s = summarize_timeline(evs, [[11, 20], [22, 29]])
    assert s["model_s"] == 5 and s["model_calls"] == 2 and s["model_api_s"] == 4.5
    assert s["plan_local_s"] == 5 and s["execute_s"] == 20 and s["arm_moving_s"] == 16 and s["episode_s"] == 30


def test_index_trials_and_labels(tmp_path):
    root = str(tmp_path)
    for i in range(2):
        os.makedirs(os.path.join(root, f"ep{i}"))
        append_index(root, {"episode_id": f"ep{i}", "tag": "veg", "trial": next_trial(root, "veg")})
    append_index(root, {"episode_id": "ep9", "tag": "cups", "trial": next_trial(root, "cups")})
    assert [r["trial"] for r in read_index(root)] == ["1", "2", "1"]
    label(os.path.join(root, "ep1"), True, "clean", "3/3")
    r = {x["episode_id"]: x for x in read_index(root)}
    assert r["ep1"]["success"] == "1" and r["ep1"]["note"] == "clean" and r["ep0"]["success"] == ""
    assert r["ep1"]["score"] == "3/3"
    assert json.load(open(os.path.join(root, "ep1", "outcome.json")))["success"] is True


def test_info_with_its_own_error_field(tmp_path):
    tl = Timeline(str(tmp_path / "t.jsonl"))

    class Obj:
        def f(self):
            return None

    o = Obj()
    tl.wrap(o, "f", "model", "ask", lambda a, k, r: {"error": None, "latency_s": 1.0})
    o.f()
    assert tl.events[0]["latency_s"] == 1.0 and "error" not in tl.events[0]


def test_planning_saver_writes_obs_calls_and_plan(tmp_path):
    from types import SimpleNamespace as NS
    from spar_real.record import PlanningSaver
    K = np.array([[300.0, 0, 160], [0, 300.0, 120], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]  # camera looks along the base +x... from behind the origin
    T = np.linalg.inv(np.vstack([np.c_[np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]]), [0, 0, 0]], [0, 0, 0, 1]]))
    cam = NS(rgb=np.zeros((240, 320, 3), np.uint8), depth_m=np.full((240, 320), 0.8, np.float32),
             validity_mask=np.ones((240, 320), bool), rgb_intrinsics=NS(K=lambda: K), T_base_camera=T)
    obs = NS(cameras={"side": cam})
    s = PlanningSaver(str(tmp_path), Timeline(str(tmp_path / "t.jsonl")))
    s.observation(obs)
    s.model_call("sys", [cam.rgb], "user text", "step_r0_0", {"waypoints": []})
    wp = dict(name="grasp", position_m=[0.5, 0.0, 0.0], approach=[0, 0, -1], closing_axis=[0, 1, 0],
              gripper_after_arrival="closed")
    s.plan(obs, {"round": 0, "step": {"strategy": "x", "waypoints": [wp]}, "objects": [{"id": "o1", "pixel": [160, 120]}],
                 "measurements": {"m1": {"what": "top", "xyz_m": [0.5, 0.05, 0.0]}}})
    s.close()
    d = tmp_path / "planning"
    names = sorted(os.listdir(d))
    for f in ("obs_00.npz", "obs_00_side_depth.png", "step_r0_0_input.txt", "step_r0_0_image1.png",
              "step_r0_0_output.json", "plan_round0.png", "plan_round0.json"):
        assert f in names, names
    plan = json.load(open(d / "plan_round0.json"))
    assert plan["waypoints"][0]["order"] == 1 and np.allclose(plan["waypoints"][0]["pixel"], [160, 120])
