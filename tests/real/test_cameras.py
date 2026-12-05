"""Removing the lens distortion of a D555's colour stream."""
from types import SimpleNamespace

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from spar.backends.realsense import RealSenseCamera  # noqa: E402
from spar_real.cameras import RectifiedRealSenseCamera, RectifyingAlign  # noqa: E402
from spar_real.cell import make_camera  # noqa: E402

K = np.array([[643.7, 0, 632.7], [0, 643.2, 360.3], [0, 0, 1]])
D = [-0.0552, 0.0625, 0.00046, 0.00048, -0.0203]  # a D555's, 2026-12-03


def _align(color, depth):
    img = lambda a: None if a is None else SimpleNamespace(get_data=lambda: a)  # noqa: E731
    return SimpleNamespace(process=lambda _: SimpleNamespace(get_color_frame=lambda: img(color),
                                                             get_depth_frame=lambda: img(depth)))


def test_a_point_is_where_the_pinhole_model_puts_it():
    for xyz in ([0.0, 0.0, 1.0], [0.75, 0.40, 1.0], [-0.70, -0.45, 1.0], [0.5, -0.3, 0.6]):
        sensor = cv2.projectPoints(np.array([xyz]), np.zeros(3), np.zeros(3), K, np.array(D))[0].ravel()
        color, depth = np.zeros((720, 1280, 3), np.uint8), np.zeros((720, 1280), np.uint16)
        u, v = sensor.round().astype(int)
        cv2.circle(color, (int(u), int(v)), 5, (255, 255, 255), -1)
        cv2.circle(depth, (int(u), int(v)), 5, 1000, -1)
        f = RectifyingAlign(_align(color, depth), K, D, 1280, 720).process(None)
        pinhole = (K @ (np.array(xyz) / xyz[2]))[:2]
        for img in (f.get_color_frame().get_data()[..., 0], f.get_depth_frame().get_data()):
            got = np.argwhere(img > 0).mean(0)[::-1]
            assert np.abs(got - pinhole).max() < 1.0
        assert set(np.unique(f.get_depth_frame().get_data())) == {0, 1000}  # no invented depths


def test_a_missing_frame_stays_missing():
    f = RectifyingAlign(_align(np.zeros((720, 1280, 3), np.uint8), None), K, D, 1280, 720).process(None)
    assert f.get_depth_frame() is None and f.get_color_frame() is not None


def test_only_a_camera_marked_rectify_is_rectified():
    assert type(make_camera({"serial": "1", "mount": "base", "rectify": True, "fps": 5})) is RectifiedRealSenseCamera
    assert type(make_camera({"serial": "1", "mount": "base"})) is RealSenseCamera
