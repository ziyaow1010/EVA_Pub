"""Board-free localisation of the fixed camera: matching objects by their layout on the table."""
import numpy as np
import pytest

from spar_real import markerless as M


def scene(rng, n=4):
    return [{"centre": np.r_[c, 0.03], "height": h, "pixels": 500, "points": np.zeros((1, 3))}
            for c, h in zip(rng.uniform([0.3, -0.2], [0.6, 0.3], (n, 2)), rng.uniform(0.03, 0.09, n))]


def moved(objs, ang, t, rng, noise=0.004):
    """The same objects in another camera's table-aligned frame (inverse of the motion to recover)."""
    out = []
    for o in objs:
        back = lambda p: np.c_[M._apply_2d(-ang, np.zeros(2), p[:, :2] - t), p[:, 2]]  # noqa: E731
        out.append({"centre": back(o["centre"][None])[0] + np.r_[rng.normal(0, noise, 2), 0], "height": o["height"],
                    "pixels": o["pixels"], "points": o["points"]})
    return out


def test_objects_are_matched_by_layout_despite_clutter_and_order():
    rng = np.random.default_rng(0)
    wrist = scene(rng)
    side = moved(wrist, 2.3, np.array([1.0, 0.2]), rng)[::-1]
    side.insert(1, {"centre": np.array([5.0, 5.0, 0.2]), "height": 0.24, "pixels": 9000})
    pairs, ang, t = M.match_layouts(side, wrist)
    assert sorted(pairs) == [(0, 3), (2, 2), (3, 1), (4, 0)]  # the wall chunk (index 1) has no partner
    assert ang == pytest.approx(2.3, abs=0.03) and np.allclose(t, [1.0, 0.2], atol=0.02)


def test_too_few_common_objects_is_an_error():
    rng = np.random.default_rng(1)
    wrist = scene(rng, 2)
    with pytest.raises(RuntimeError, match="at least three"):
        M.match_layouts(moved(wrist, 0.5, np.array([0.1, 0.0]), rng), wrist)
