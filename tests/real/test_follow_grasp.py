from types import SimpleNamespace

import numpy as np

from spar_real.open_real import RealOpenAgent


def _wp(name, xyz):
    return SimpleNamespace(name=name, position_m=list(xyz))


def test_the_lift_follows_a_corrected_grasp_and_the_place_stays():
    wps = [_wp("hover", (0.47, -0.122, -0.06)), _wp("grip", (0.481, -0.164, -0.19)),
           _wp("lift", (0.46, -0.122, -0.05)), _wp("over", (0.445, -0.032, -0.05)), _wp("lower", (0.445, -0.032, -0.12))]
    moved = RealOpenAgent._follow_corrected_grasp(wps, 1, np.array([0.47, -0.122]))
    assert moved == ["lift"]
    assert np.allclose(wps[2].position_m, [0.471, -0.164, -0.05])
    assert np.allclose(wps[3].position_m, [0.445, -0.032, -0.05]) and np.allclose(wps[4].position_m[:2], [0.445, -0.032])
