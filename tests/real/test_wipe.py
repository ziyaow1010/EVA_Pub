"""Wiping a region with a held tool: lines that cover it, the tool turned across the wiping direction."""
import numpy as np

from spar_real.wipe import PARAMS, turn_to_across, wipe_lines


def test_one_line_covers_a_narrow_region_with_overrun():
    box = np.array([[0.40, 0.20], [0.40, 0.33], [0.43, 0.33], [0.43, 0.20]])  # 13 cm along y, 3 cm across
    d, lines = wipe_lines(box, PARAMS)
    assert abs(abs(d[1]) - 1) < 1e-9 and len(lines) == 1
    a, b = lines[0]
    assert np.isclose(np.linalg.norm(b - a), 0.13 + 2 * PARAMS["overrun_m"])
    assert np.allclose((a + b) / 2, [0.415, 0.265])


def test_a_wide_region_gets_several_lines_inside_it():
    box = np.array([[0.25, 0.10], [0.25, 0.30], [0.45, 0.30], [0.45, 0.10]])  # 20 x 20 cm
    d, lines = wipe_lines(box, PARAMS)
    offs = sorted(((a + b) / 2)[0] for a, b in lines)
    assert len(lines) == 3 and offs[0] > 0.25 and offs[-1] < 0.45


def test_tool_long_side_ends_across_the_wiping_direction():
    R = np.diag([1.0, -1.0, -1.0])
    for long_xy, d in (([1, 0], [1, 0]), ([0.6, 0.8], [0, 1]), ([1, 1], [1, -1])):
        Rw = turn_to_across(R, np.array(long_xy, float), np.array(d, float) / np.linalg.norm(d))
        a = Rw @ R.T @ np.r_[np.array(long_xy, float) / np.linalg.norm(long_xy), 0]
        assert abs(a[:2] @ (np.array(d) / np.linalg.norm(d))) < 1e-9 and np.allclose(Rw[:3, 2], [0, 0, -1])


def test_fingertips_keep_clear_of_the_surface_whatever_the_press():
    import inspect
    from spar_real import wipe
    src = inspect.getsource(wipe.WipeAgent.run)
    assert 'surface_z + P["finger_surface_clearance_m"]' in src and PARAMS["finger_surface_clearance_m"] >= 0.005
