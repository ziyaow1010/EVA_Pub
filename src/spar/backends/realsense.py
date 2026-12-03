"""Intel RealSense RGB-D camera driver for real-robot backends.

One `RealSenseCamera` owns one device (selected by serial number) and returns `RGBDCapture`s: a rectified colour
image at native resolution (for the planner), and a colour + depth pair on a coarser grid for geometry. Depth is
aligned to the colour optical frame by librealsense, fused over a few frames (temporal median; the scene is static
while the arm waits) and block-median pooled, which removes most of the stereo noise and the flying pixels at
object edges that a simulator does not have.

Where the camera is (its extrinsics) is not known here: the backend combines a capture with the calibration.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from spar.geometry import scale_intrinsics
from spar.types import CameraIntrinsics


@dataclass
class RGBDCapture:
    rgb_native: np.ndarray  # HxWx3 uint8 at the stream resolution
    K_native: CameraIntrinsics
    rgb: np.ndarray  # hxwx3 uint8 on the geometry grid
    depth_m: np.ndarray  # hxw float32 metres (optical z), registered to `rgb`; NaN where invalid
    valid: np.ndarray  # hxw bool
    K: CameraIntrinsics  # intrinsics of the geometry grid


def fuse_depth(stack_m: np.ndarray, min_depth_m: float, max_depth_m: float) -> Tuple[np.ndarray, np.ndarray]:
    """Temporal median of N aligned depth frames (N, H, W; 0 or NaN = no measurement).
    A pixel is valid when more than half of the frames measured it inside [min_depth_m, max_depth_m]."""
    d = np.asarray(stack_m, np.float32)
    ok = np.isfinite(d) & (d >= min_depth_m) & (d <= max_depth_m)
    d = np.where(ok, d, np.nan)
    valid = ok.sum(0) * 2 > d.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN pixels
        med = np.nanmedian(d, axis=0)
    return np.where(valid, med, np.nan).astype(np.float32), valid


def downsample_rgbd(rgb: np.ndarray, depth_m: np.ndarray, valid: np.ndarray, k: int
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool an RGB-D image over k x k blocks: mean colour, median of the valid depths. A block is valid when at
    least half of its pixels are; the median keeps a block on one side of a depth edge instead of averaging
    foreground and background."""
    if k <= 1:
        return rgb, depth_m, valid
    h, w = depth_m.shape[0] // k * k, depth_m.shape[1] // k * k
    blocks = lambda a: a[:h, :w].reshape(h // k, k, w // k, k, *a.shape[2:]).swapaxes(1, 2)  # noqa: E731
    rgb_s = blocks(rgb).reshape(h // k, w // k, k * k, 3).mean(2).round().astype(np.uint8)
    d = np.where(valid, depth_m, np.nan)
    d = blocks(d).reshape(h // k, w // k, k * k)
    n = np.isfinite(d).sum(2)
    valid_s = n * 2 >= k * k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        d_s = np.nanmedian(d, axis=2)
    return rgb_s, np.where(valid_s, d_s, np.nan).astype(np.float32), valid_s


class RealSenseCamera:
    """A RealSense device streaming colour + depth.

    Args:
        serial: device serial number (see `spar-real cameras`).
        width, height, fps: colour stream; this is the image the planner sees.
        depth_width, depth_height: depth stream (848x480 is the D435's best-accuracy mode).
        downsample: integer factor between the colour stream and the geometry grid.
        frames: depth frames fused per capture.
        min_depth_m, max_depth_m: depth outside this range is invalid (too close for stereo; background).
        depth_exposure_us: fixed exposure of the depth (IR) sensor; None: auto exposure. Over a dark table the auto
            exposure saturates bright parcels in the IR image and they get no depth (Topstar cell 2026-11-25:
            8500 us auto, 3-13 % of a mailer with depth; 3000 us fixed, 78-96 %).
    """

    def __init__(self, serial: str, width: int = 1280, height: int = 720, fps: int = 15, depth_width: int = 848,
                 depth_height: int = 480, downsample: int = 2, frames: int = 5, min_depth_m: float = 0.2,
                 max_depth_m: float = 2.0, warmup_frames: int = 20, depth_exposure_us: Optional[float] = None):
        if width % downsample or height % downsample:
            raise ValueError(f"colour size {width}x{height} is not divisible by downsample={downsample}")
        self.serial = str(serial)
        self.size, self.fps = (width, height), fps
        self.depth_size = (depth_width, depth_height)
        self.downsample, self.frames = int(downsample), int(frames)
        self.min_depth_m, self.max_depth_m = float(min_depth_m), float(max_depth_m)
        self.warmup_frames = warmup_frames
        self.depth_exposure_us = depth_exposure_us
        self._pipeline = None
        self._align = None
        self._depth_scale = 1e-3
        self._K_native: Optional[CameraIntrinsics] = None

    # ------------------------------------------------------------------------------------------- lifecycle
    def start(self) -> "RealSenseCamera":
        if self._pipeline is not None:
            return self
        import pyrealsense2 as rs
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, self.size[0], self.size[1], rs.format.rgb8, self.fps)
        cfg.enable_stream(rs.stream.depth, self.depth_size[0], self.depth_size[1], rs.format.z16, self.fps)
        pipeline = rs.pipeline()
        profile = pipeline.start(cfg)
        ds = profile.get_device().first_depth_sensor()
        self._depth_scale = float(ds.get_depth_scale())
        if self.depth_exposure_us is not None:
            ds.set_option(rs.option.enable_auto_exposure, 0)
            ds.set_option(rs.option.exposure, float(self.depth_exposure_us))
        elif ds.supports(rs.option.enable_auto_exposure):
            ds.set_option(rs.option.enable_auto_exposure, 1)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        if any(abs(c) > 1e-9 for c in i.coeffs):
            pipeline.stop()
            raise RuntimeError(f"camera {self.serial}: colour stream is not rectified (coeffs {list(i.coeffs)})")
        self._K_native = CameraIntrinsics(fx=i.fx, fy=i.fy, cx=i.ppx, cy=i.ppy, width=i.width, height=i.height)
        self._align = rs.align(rs.stream.color)
        self._pipeline = pipeline
        for _ in range(self.warmup_frames):  # let auto-exposure settle
            pipeline.wait_for_frames()
        return self

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None

    @property
    def intrinsics_native(self) -> CameraIntrinsics:
        if self._K_native is None:
            raise RuntimeError("camera not started")
        return self._K_native

    # --------------------------------------------------------------------------------------------- capture
    def _frames(self, n: int):
        """n fresh (colour, aligned depth in metres) pairs; frames buffered before the call are dropped."""
        self.start()
        for _ in range(2):
            self._pipeline.wait_for_frames()
        out = []
        while len(out) < n:
            f = self._align.process(self._pipeline.wait_for_frames())
            c, d = f.get_color_frame(), f.get_depth_frame()
            if not c or not d:
                continue
            out.append((np.asanyarray(c.get_data()).copy(),
                        np.asanyarray(d.get_data()).astype(np.float32) * self._depth_scale))
        return out

    def capture_rgb(self) -> np.ndarray:
        """One native-resolution colour image (calibration target detection)."""
        return self._frames(1)[-1][0]

    def capture(self) -> RGBDCapture:
        fr = self._frames(self.frames)
        rgb = fr[-1][0]
        depth, valid = fuse_depth(np.stack([d for _, d in fr]), self.min_depth_m, self.max_depth_m)
        k = self.downsample
        rgb_s, depth_s, valid_s = downsample_rgbd(rgb, depth, valid, k)
        K = self.intrinsics_native
        return RGBDCapture(rgb_native=rgb, K_native=K, rgb=rgb_s, depth_m=depth_s, valid=valid_s,
                           K=scale_intrinsics(K, K.width // k, K.height // k))

    def capture_native(self) -> RGBDCapture:
        """Capture with the geometry grid at the native resolution (calibration needs depth at detected corners)."""
        fr = self._frames(self.frames)
        depth, valid = fuse_depth(np.stack([d for _, d in fr]), self.min_depth_m, self.max_depth_m)
        K = self.intrinsics_native
        return RGBDCapture(rgb_native=fr[-1][0], K_native=K, rgb=fr[-1][0], depth_m=depth, valid=valid, K=K)


def list_devices():
    """[(name, serial, usb type)] of the connected RealSense devices."""
    import pyrealsense2 as rs
    info = rs.camera_info
    return [(d.get_info(info.name), d.get_info(info.serial_number),
             d.get_info(info.usb_type_descriptor) if d.supports(info.usb_type_descriptor) else "?")
            for d in rs.context().query_devices()]
