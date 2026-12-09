"""A drawing program held with a pen goes through spar_real.draw: its pen-down runs become the strokes."""
from types import SimpleNamespace

from spar_real.open_real import pen_strokes


def _w(x, y, z):
    return SimpleNamespace(position_m=[x, y, z])


def test_pen_down_runs_become_strokes():
    up, down = -0.09, -0.107
    wps = [_w(0.40, -0.20, -0.06),                                   # above the start
           _w(0.40, -0.20, down), _w(0.42, -0.20, down), _w(0.42, -0.18, down),
           _w(0.42, -0.18, up), _w(0.45, -0.20, up),                  # lift, move
           _w(0.45, -0.20, down), _w(0.47, -0.20, down),
           _w(0.47, -0.20, -0.02)]
    s = pen_strokes(wps)
    assert [len(x) for x in s] == [3, 2]
    assert s[1][1].tolist() == [0.47, -0.20]


def test_no_strokes_without_a_run():
    assert pen_strokes([_w(0.4, -0.2, -0.06), _w(0.4, -0.2, -0.107), _w(0.4, -0.2, -0.06)]) == []
