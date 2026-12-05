"""Calibration target: a grid of large ArUco markers printed on one sheet.

Large markers (rather than a fine chessboard) because the fixed camera sees the sheet from about a metre away at
a shallow angle. The board frame has its origin at the top-left corner of marker 0, x to the right, y down the
sheet and z into the table; marker corners are ordered top-left, top-right, bottom-right, bottom-left, which is
the order the detector returns.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

# paper: page size (mm, landscape) and the marker side that fits it with room for a printer's margins
PAPERS: Dict[str, Tuple[Tuple[float, float], float]] = {"a4": ((297.0, 210.0), 0.080),
                                                        "letter": ((279.4, 215.9), 0.075)}


@dataclass(frozen=True)
class MarkerBoard:
    cols: int = 3
    rows: int = 2
    marker_m: float = 0.080
    gap_m: float = 0.016
    dictionary: str = "DICT_4X4_50"

    @property
    def size_m(self) -> Tuple[float, float]:
        return (self.cols * self.marker_m + (self.cols - 1) * self.gap_m,
                self.rows * self.marker_m + (self.rows - 1) * self.gap_m)

    @property
    def centre(self) -> np.ndarray:
        w, h = self.size_m
        return np.array([w / 2, h / 2, 0.0])

    def marker_corners(self, marker_id: int) -> np.ndarray:
        """4x3 corner positions of one marker in the board frame (m)."""
        r, c = divmod(int(marker_id), self.cols)
        x0, y0, s = c * (self.marker_m + self.gap_m), r * (self.marker_m + self.gap_m), self.marker_m
        return np.array([[x0, y0, 0.0], [x0 + s, y0, 0.0], [x0 + s, y0 + s, 0.0], [x0, y0 + s, 0.0]])

    def scaled(self, marker_m: float) -> "MarkerBoard":
        """The same sheet printed at a different scale (the gap scales with the marker)."""
        return MarkerBoard(self.cols, self.rows, marker_m, self.gap_m * marker_m / self.marker_m, self.dictionary)

    def with_width(self, width_m: float) -> "MarkerBoard":
        """The board whose printed markers measure `width_m` from the left edge of the left marker to the right
        edge of the right one (what a ruler gives when the print scale is not known)."""
        return self.scaled(self.marker_m * width_m / self.size_m[0])

    def _dict(self):
        import cv2
        return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))

    # ------------------------------------------------------------------------------------------- printing
    def render(self, dpi: int = 300, page_mm: Tuple[float, float] = (297.0, 210.0)):
        """The sheet as a PIL image at exact scale (default A4 landscape)."""
        from PIL import Image, ImageDraw
        px = lambda mm: int(round(mm / 25.4 * dpi))  # noqa: E731
        page = Image.new("L", (px(page_mm[0]), px(page_mm[1])), 255)
        w, h = (1000 * v for v in self.size_m)
        if w > page_mm[0] - 10 or h > page_mm[1] - 24:
            raise ValueError(f"board {w:.0f}x{h:.0f} mm does not fit the page {page_mm}")
        ox, oy = (page_mm[0] - w) / 2, (page_mm[1] - h) / 2 - 4
        d, side = self._dict(), px(1000 * self.marker_m)
        for i in range(self.cols * self.rows):
            x0, y0 = 1000 * self.marker_corners(i)[0, :2]
            page.paste(Image.fromarray(d.generateImageMarker(i, side)), (px(ox + x0), px(oy + y0)))
        draw = ImageDraw.Draw(page)
        try:
            from PIL import ImageFont
            font = ImageFont.load_default(size=max(10, px(3.0)))
        except TypeError:  # Pillow < 10.1: fixed-size bitmap font
            font = None
        y = px(oy + h + 9)
        draw.line([px(ox), y, px(ox + 100), y], fill=0, width=3)  # 100 mm check line
        for x in (ox, ox + 100):
            draw.line([px(x), y - px(2), px(x), y + px(2)], fill=0, width=3)
        draw.text((px(ox + 104), y - px(2.0)),
                  f"100 mm at actual size; markers {1000 * self.marker_m:.0f} mm; SPAR board "
                  f"{self.dictionary} ids 0-{self.cols * self.rows - 1}", fill=0, font=font)
        return page

    def save(self, path: str, dpi: int = 300, page_mm: Tuple[float, float] = (297.0, 210.0)) -> None:
        from pathlib import Path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.render(dpi, page_mm).save(path, resolution=dpi)

    # ------------------------------------------------------------------------------------------ detection
    def detect(self, rgb: np.ndarray) -> Dict[int, np.ndarray]:
        """{marker id: 4x2 corner pixels} for the board's markers found in an RGB image."""
        import cv2
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
        corners, ids, _ = cv2.aruco.ArucoDetector(self._dict(), p).detectMarkers(gray)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2).astype(float) for c, i in zip(corners, ids.ravel())
                if 0 <= int(i) < self.cols * self.rows}

    def correspondences(self, detection: Dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """(Nx3 board points, Nx2 pixels) for a detection, in a fixed order."""
        ids = sorted(detection)
        if not ids:
            return np.zeros((0, 3)), np.zeros((0, 2))
        return (np.concatenate([self.marker_corners(i) for i in ids]),
                np.concatenate([detection[i] for i in ids]))


def average_detections(dets) -> Dict[int, np.ndarray]:
    """Mean corner positions over several images of a static scene; markers must be seen in most of them."""
    out = {}
    for i in set().union(*[set(d) for d in dets]) if dets else ():
        seen = [d[i] for d in dets if i in d]
        if len(seen) * 2 > len(dets):
            out[i] = np.mean(seen, axis=0)
    return out
