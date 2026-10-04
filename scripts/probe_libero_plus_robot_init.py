"""Probe how LIBERO-plus applies the 'Robot Initial States' perturbation, using LIBERO-plus's own code.
Run with PYTHONPATH and LIBERO_CONFIG_PATH pointing at third_party/LIBERO-plus."""
import os
import sys

import types

import numpy as np
import torch

# LIBERO-plus imports ImageMagick (wand) and scikit-image for its sensor-noise perturbation only; stub them so
# the robot-initial-state tasks can be built without those system libraries.
for name in ("wand", "wand.api", "wand.image", "skimage", "skimage.filters"):
    sys.modules.setdefault(name, types.ModuleType(name))


class _Lib:
    def __getattr__(self, k):
        return types.SimpleNamespace(argtypes=None)


sys.modules["wand.api"].library = _Lib()
sys.modules["wand.image"].Image = type("Image", (), {})
sys.modules["skimage.filters"].gaussian = lambda *a, **k: None

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

suite = benchmark.get_benchmark_dict()["libero_object"]()
names = [t.name for t in suite.tasks]
print("n tasks", len(names))
base = "pick_up_the_alphabet_soup_and_place_it_in_the_basket"
ids = [i for i, n in enumerate(names) if n.startswith(base) and ("initstate_" in n) and n.split("_view_")[1].startswith("0_0_100_0_0_")][:3]
ids = [names.index(base)] + ids if base in names else ids
for i in ids:
    task = suite.get_task(i)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
    env.seed(0)
    obs = env.reset()
    q0, e0 = np.array(obs["robot0_joint_pos"]), np.array(obs["robot0_eef_pos"])
    init_states = suite.get_task_init_states(i)
    obs = env.set_init_state(init_states[0])
    q1, e1 = np.array(obs["robot0_joint_pos"]), np.array(obs["robot0_eef_pos"])
    for _ in range(10):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    q2, e2 = np.array(obs["robot0_joint_pos"]), np.array(obs["robot0_eef_pos"])
    print("TASK", i, task.name[len(base):] or "(original)", "| instruction:", task.language, "| init states", len(init_states), "state dim", len(init_states[0]))
    print("  after reset     q", q0.round(3), "eef", e0.round(3))
    print("  after set_init  q", q1.round(3), "eef", e1.round(3))
    print("  after 10 steps  q", q2.round(3), "eef", e2.round(3))
    env.close()
