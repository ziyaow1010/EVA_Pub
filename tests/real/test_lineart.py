import json

import numpy as np
import pytest

from spar_real.lineart import LineArtError, board_frame, read_svg, strokes_on_board

BOARD = {"corners_base_xy": [[0.3696, -0.0199], [0.2375, -0.2038], [0.4308, -0.3426], [0.5628, -0.1587]]}


def _svg(tmp_path, body, vb="0 0 100 100"):
    f = tmp_path / "a.svg"
    f.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}">'
                 f'<rect x="0" y="0" width="100" height="100" fill="white"/>{body}</svg>')
    return f


def test_subpaths_relative_and_shapes(tmp_path):
    f = _svg(tmp_path, '<path d="M10,10 l20,0 h10 v10 Z m50,0 c0,10 10,10 10,0 s10,-10 10,0"/>'
                       '<circle cx="50" cy="70" r="10"/><polyline points="0,90 50,95 100,90"/>')
    subs, vb = read_svg(f)
    assert vb == (0, 0, 100, 100)
    assert len(subs) == 4                                  # two subpaths, the circle, the polyline; no background
    assert np.allclose(subs[0][-1][2], [10, 10])           # Z closes back to the start
    assert np.allclose(subs[1][0][1], [60, 10])            # relative m from the closed subpath's start
    assert np.allclose(subs[1][1][2], [70, 0])            # s: the first control point mirrored


def test_refused(tmp_path):
    with pytest.raises(LineArtError):
        read_svg(_svg(tmp_path, '<path d="M0,0 A10,10 0 0 1 20,20"/>'))
    with pytest.raises(LineArtError):
        read_svg(_svg(tmp_path, '<g transform="scale(2)"><path d="M0,0 L1,1"/></g>'))


def test_placed_inside_the_board_top_toward_the_robot(tmp_path):
    f = _svg(tmp_path, '<path d="M50,0 L50,100"/><circle cx="50" cy="50" r="50"/>')
    strokes, info = strokes_on_board(f, BOARD)
    ctr, up, right, L_up, L_rt = board_frame(BOARD)
    A = np.vstack(strokes) - ctr
    assert np.all(np.abs(A @ up) <= L_up / 2 - 0.025 + 1e-6) and np.all(np.abs(A @ right) <= L_rt / 2 - 0.025 + 1e-6)
    top = strokes[0][0]                                    # the SVG's y = 0: nearer the robot (the base, xy = 0)
    assert np.linalg.norm(top) < np.linalg.norm(strokes[0][-1])
    assert 20 < info["points"] < 120                       # the circle cut within 0.8 mm
