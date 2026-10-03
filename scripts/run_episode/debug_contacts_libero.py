"""Debug only (uses privileged simulator contacts): run one episode and print gripper contacts at the end
of every skill segment. Never imported by method code.

$LIBERO_PY scripts/run_episode/debug_contacts_libero.py --task-id 1 --init-state 0
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from spar import SparConfig  # noqa: E402
from spar.backends import libero as lb  # noqa: E402
from spar_bench.runner import run_episode  # noqa: E402

_orig_servo = lb.LiberoBackend.servo_to


def _contacts(sim):
    out = set()
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        a, b = sim.model.geom_id2name(c.geom1), sim.model.geom_id2name(c.geom2)
        if any(s and ("gripper" in s or "finger" in s) for s in (a, b)):
            out.add((a, b))
    return sorted(out)


def servo_with_contacts(self, T, *args, **kw):
    ok, steps = _orig_servo(self, T, *args, **kw)
    reached = self.tcp_T_base()[:3, 3]
    print(f"  segment end ok={ok} steps={steps} target={T[:3, 3].round(3)} reached={reached.round(3)}")
    for a, b in _contacts(self._s.sim):
        print(f"    contact: {a} <-> {b}")
    return ok, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments/libero_object_annotations.yaml")
    ap.add_argument("--task-id", type=int, default=1)
    ap.add_argument("--init-state", type=int, default=0)
    a = ap.parse_args()
    lb.LiberoBackend.servo_to = servo_with_contacts
    rec = run_episode(SparConfig.from_yaml(a.config), a.task_id, a.init_state, a.init_state, "outputs/runs/debug")
    print("success", rec["success"], rec["failure_category"])


if __name__ == "__main__":
    main()
