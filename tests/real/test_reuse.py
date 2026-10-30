"""Reusing a calibration: the comparison of the cell now with the moment of calibration."""
import numpy as np

from spar_real import reuse as R


def ref(rng):
    depth = rng.uniform(0.6, 1.5, (36, 64)).astype(np.float32)
    return {"side_depth_m": depth, "side_plane_n": np.array([0.0, -0.9, -0.44]) / np.hypot(0.9, 0.44),
            "side_plane_d": -0.42, "fingertip_offset_mm": np.array([8.8, -1.7, -1.9]), "wrist_table_z_m": -0.009}


def test_unchanged_cell_with_objects_moved_is_kept():
    rng = np.random.default_rng(0)
    a = ref(rng)
    b = {k: np.copy(v) for k, v in a.items()}
    b["side_depth_m"] = a["side_depth_m"] + rng.normal(0, 0.003, a["side_depth_m"].shape).astype(np.float32)
    b["side_depth_m"][10:15, 20:30] -= 0.08  # an object put on the table
    b["fingertip_offset_mm"] = a["fingertip_offset_mm"] + [1.5, -2.0, 1.0]
    ok, lines = R.compare(a, b)
    assert ok, lines


def test_camera_turned_about_the_vertical_is_caught_by_the_fingertips():
    rng = np.random.default_rng(1)
    a = ref(rng)
    b = {k: np.copy(v) for k, v in a.items()}  # same plane, same depth (flat scene): only the fingertips tell
    b["fingertip_offset_mm"] = a["fingertip_offset_mm"] + [0.0, 17.0, 0.0]
    ok, lines = R.compare(a, b)
    assert not ok and any("MOVED fingertips" in s for s in lines)


def test_camera_tilted_or_depth_changed_is_caught():
    rng = np.random.default_rng(2)
    a = ref(rng)
    b = {k: np.copy(v) for k, v in a.items()}
    b["side_plane_n"] = np.array([0.0, -0.88, -0.475]) / np.hypot(0.88, 0.475)
    b["side_depth_m"] = a["side_depth_m"] + 0.05
    ok, lines = R.compare(a, b)
    assert not ok and sum("MOVED" in s for s in lines) == 2


def test_gripper_out_of_view_is_not_reused():
    rng = np.random.default_rng(3)
    a = ref(rng)
    b = {k: np.copy(v) for k, v in a.items()}
    b["fingertip_offset_mm"] = np.full(3, np.nan)
    ok, lines = R.compare(a, b)
    assert not ok and any("not checkable" in s for s in lines)


def test_reference_sits_next_to_the_calibration():
    assert R.reference_path("calibration/uf850_lab.yaml").name == "uf850_lab.ref.npz"
