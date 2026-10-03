"""Debug only: corrupt the FIRST attempt's grasp pose (lateral offset) to exercise the closed-loop retry path.

$LIBERO_PY scripts/run_episode/debug_force_retry_libero.py --task-id 2 --init-state 0 --offset 0.04
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import robot_agent.skills.pick_place as pp  # noqa: E402
from robot_agent.config import load_experiment  # noqa: E402
from robot_agent.run_episode import run_episode  # noqa: E402

_orig = pp.execute_pick_place
_calls = {"n": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments/libero_object_agent_points.yaml")
    ap.add_argument("--task-id", type=int, default=2)
    ap.add_argument("--init-state", type=int, default=0)
    ap.add_argument("--offset", type=float, default=0.04)
    a = ap.parse_args()

    def corrupted(cmd, robot, max_age):
        _calls["n"] += 1
        if _calls["n"] == 1:
            p = cmd.key_poses["pick"]
            p.position_m = [p.position_m[0], p.position_m[1] + a.offset, p.position_m[2]]
            print(f"[debug] first attempt: pick pose shifted by {a.offset} m in y")
        return _orig(cmd, robot, max_age)
    pp.execute_pick_place = corrupted
    rec = run_episode(load_experiment(a.config), a.task_id, a.init_state, a.init_state, "outputs/runs/debug_retry")
    for at in rec["attempts"]:
        print("attempt", at["attempt"], at.get("outcome"), "reseed", at.get("reseed"),
              "exec", at.get("execution", {}).get("terminal_error_code"))
    print("success", rec["success"], rec["failure_category"], "attempts", rec["n_attempts"])


if __name__ == "__main__":
    main()
