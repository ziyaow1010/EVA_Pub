"""A RealSense camera whose colour stream has lens distortion (D555: brown_conrady, up to 10 px at 1280x720).

`RealSenseCamera` refuses such a stream, because everything behind it uses a pinhole model. Here the aligned colour
and depth images are resampled to the pinhole camera with the same focal lengths and centre, before anyone sees them
(also while recording: the recorder takes its frames from `_align` too; its video stays as the sensor sent it).
"""
from __future__ import annotations

import numpy as np

from spar.backends.realsense import RealSenseCamera
from spar.types import CameraIntrinsics


class _Image:
    def __init__(self, data: np.ndarray):
        self._data = data

    def get_data(self) -> np.ndarray:
        return self._data


class _Frames:
    def __init__(self, color, depth):
        self._color, self._depth = color, depth

    def get_color_frame(self):
        return self._color

    def get_depth_frame(self):
        return self._depth


class RectifyingAlign:
    """`rs.align`, followed by the removal of the colour camera's distortion (OpenCV's k1 k2 p1 p2 k3)."""

    def __init__(self, align, K: np.ndarray, coeffs, width: int, height: int):
        import cv2
        self.align = align
        self.maps = cv2.initUndistortRectifyMap(K, np.asarray(coeffs, float), None, K, (width, height), cv2.CV_32FC1)

    def process(self, frames):
        import cv2
        f = self.align.process(frames)
        c, d = f.get_color_frame(), f.get_depth_frame()
        return _Frames(
            _Image(cv2.remap(np.asanyarray(c.get_data()), *self.maps, cv2.INTER_LINEAR)) if c else None,
            # nearest: a depth between a near and a far pixel belongs to no surface; outside the image = 0 = invalid
            _Image(cv2.remap(np.asanyarray(d.get_data()), *self.maps, cv2.INTER_NEAREST)) if d else None)


class RectifiedRealSenseCamera(RealSenseCamera):
    def start(self) -> "RectifiedRealSenseCamera":
        if self._pipeline is not None:
            return self
        import pyrealsense2 as rs
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, self.size[0], self.size[1], rs.format.rgb8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.depth_size[0], self.depth_size[1], rs.format.z16, self.fps)
        pipeline = rs.pipeline()
        profile = pipeline.start(cfg)
        try:
            ds = profile.get_device().first_depth_sensor()
            self._depth_scale = float(ds.get_depth_scale())
            if self.depth_exposure_us is not None:
                ds.set_option(rs.option.enable_auto_exposure, 0)
                ds.set_option(rs.option.exposure, float(self.depth_exposure_us))
            elif ds.supports(rs.option.enable_auto_exposure):
                ds.set_option(rs.option.enable_auto_exposure, 1)
            i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            align = rs.align(rs.stream.color)
            if any(abs(c) > 1e-9 for c in i.coeffs):
                if i.model != rs.distortion.brown_conrady:  # the only model here that is OpenCV's
                    raise RuntimeError(f"camera {self.serial}: distortion model {i.model} is not supported")
                K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]], float)
                align = RectifyingAlign(align, K, i.coeffs, i.width, i.height)
            for _ in range(self.warmup_frames):  # let auto-exposure settle
                pipeline.wait_for_frames()
        except BaseException:
            pipeline.stop()
            raise
        self._K_native = CameraIntrinsics(fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy, width=i.width, height=i.height)
        self._align, self._pipeline = align, pipeline
        return self
