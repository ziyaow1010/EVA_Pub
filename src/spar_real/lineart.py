"""Line art (SVG) for the pen: every subpath is one pen-down line, curves cut into straight pieces.

    python -m spar_real.lineart x5_cell/lineart/*.svg      no robot: strokes, points, drawing time, <name>.check.png

Drawn by `python -m spar_real.draw --config CFG svg FILE.svg [--preview]`: centred on the board (outputs/draw/
board.json), scaled to fill it less a margin, the SVG's top toward the robot (the board edge facing the base).
The format the files must keep is in x5_cell/lineart/README.md.

Supported: <path> (M L H V C S Q T Z, absolute and relative), <line>, <polyline>, <polygon>, <circle>, <ellipse>,
<rect> (square corners). Refused: arcs (A), transform attributes, <use>, <text>, <image>. Fill is ignored.

2026-12-09, X5 at the booth, the pen stopping at every point: 72 points in 9 lines took 53 s, 216 points in 16 lines
128 s, about 0.4 s a point and 2.8 s a line (over it, down, up).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

TOL_M = 0.0008          # curves cut into straight pieces off the curve by at most this (the marker's line is ~2 mm)
MIN_STEP_M = 0.001      # points closer than this to the one before are dropped
MARGIN_M = 0.025        # from the board's edge
BOARD_M = (0.226, 0.238)  # the booth board's sides (2026-12-09), for checking without a board file
S_PER_POINT, S_PER_LINE = 0.4, 2.8
SLOW_S = 90.0
_K = 0.5522847498       # a quarter circle as one cubic

_TOK = re.compile(r"[MmLlHhVvCcSsQqTtZzAa]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


class LineArtError(ValueError):
    pass


def _path(d: str) -> List[List[Tuple]]:
    """Subpaths, each a list of ('L', p0, p1) / ('C', p0, c1, c2, p1)."""
    toks = _TOK.findall(d)
    i, cmd, prev = 0, None, ""
    cur = start = np.zeros(2)
    last_c = last_q = None
    subs: List[List[Tuple]] = []
    segs: Optional[List[Tuple]] = None

    def nums(n):
        nonlocal i
        if i + n > len(toks) or any(t.isalpha() for t in toks[i:i + n]):
            raise LineArtError(f"path data: command {cmd} needs {n} numbers")
        v = [float(t) for t in toks[i:i + n]]
        i += n
        return v

    while i < len(toks):
        t = toks[i]
        if t.isalpha():
            cmd = t
            i += 1
            if cmd in "Aa":
                raise LineArtError("arcs (A) are not supported: write them as cubic curves (C)")
            if cmd in "Zz":
                if segs is not None:
                    if np.linalg.norm(cur - start) > 1e-9:
                        segs.append(("L", cur, start))
                    subs.append(segs)
                segs, cur, prev = None, start, "Z"
            continue
        if cmd is None or cmd in "Zz":
            raise LineArtError("path data: numbers without a command")
        rel, C = cmd.islower(), cmd.upper()
        o = cur if rel else np.zeros(2)
        if C == "M":
            p = o + nums(2)
            if segs:
                subs.append(segs)
            segs, cur, start, prev = [], p, p, "M"
            cmd = "l" if rel else "L"
            continue
        if segs is None:                     # drawing on after Z without an M: from where the subpath closed
            segs, start = [], cur
        if C == "L":
            p = o + nums(2)
            segs.append(("L", cur, p))
        elif C == "H":
            x = nums(1)[0]
            p = np.array([cur[0] + x if rel else x, cur[1]])
            segs.append(("L", cur, p))
        elif C == "V":
            y = nums(1)[0]
            p = np.array([cur[0], cur[1] + y if rel else y])
            segs.append(("L", cur, p))
        elif C in "CS":
            if C == "C":
                v = nums(6)
                c1 = o + v[0:2]
            else:
                v = [0.0, 0.0] + nums(4)
                c1 = 2 * cur - last_c if prev in "CS" and last_c is not None else cur.copy()
            c2, p = o + v[2:4], o + v[4:6]
            segs.append(("C", cur, c1, c2, p))
            last_c = c2
        elif C in "QT":
            if C == "Q":
                v = nums(4)
                q = o + v[0:2]
                p = o + v[2:4]
            else:
                q = 2 * cur - last_q if prev in "QT" and last_q is not None else cur.copy()
                p = o + nums(2)
            segs.append(("C", cur, cur + 2 / 3 * (q - cur), p + 2 / 3 * (q - p), p))
            last_q = q
        else:
            raise LineArtError(f"path command {cmd} is not supported")
        cur, prev = p, C
    if segs:
        subs.append(segs)
    return subs


def _ellipse(cx, cy, rx, ry) -> List[Tuple]:
    P = [np.array([cx + rx, cy]), np.array([cx, cy + ry]), np.array([cx - rx, cy]), np.array([cx, cy - ry])]
    T = [np.array([0, ry]), np.array([-rx, 0]), np.array([0, -ry]), np.array([rx, 0])]
    return [("C", P[k], P[k] + _K * T[k], P[(k + 1) % 4] - _K * T[(k + 1) % 4], P[(k + 1) % 4]) for k in range(4)]


def _f(el, name, default=0.0) -> float:
    v = el.get(name)
    if v is None:
        return default
    m = _NUM.match(v.strip())
    if not m:
        raise LineArtError(f"<{el.tag.split('}')[-1]}> {name}={v!r}: not a number")
    return float(m.group())


def read_svg(path) -> Tuple[List[List[Tuple]], Optional[Tuple[float, float, float, float]]]:
    """The subpaths of every drawable element, in SVG units (y down), and the viewBox."""
    root = ET.fromstring(Path(path).read_text())
    vb = root.get("viewBox")
    viewbox = tuple(float(v) for v in _NUM.findall(vb)) if vb else None
    subs: List[List[Tuple]] = []
    for el in root.iter():
        tag = el.tag.split("}")[-1]
        if el.get("transform"):
            raise LineArtError(f"<{tag}> has a transform: write the coordinates out instead")
        if tag in ("use", "text", "image", "tspan", "textPath", "foreignObject"):
            raise LineArtError(f"<{tag}> is not supported")
        if tag == "path":
            subs += _path(el.get("d", ""))
        elif tag == "line":
            subs.append([("L", np.array([_f(el, "x1"), _f(el, "y1")]), np.array([_f(el, "x2"), _f(el, "y2")]))])
        elif tag in ("polyline", "polygon"):
            v = [float(t) for t in _NUM.findall(el.get("points", ""))]
            P = [np.array(v[k:k + 2]) for k in range(0, len(v) - 1, 2)]
            if tag == "polygon" and len(P) > 2:
                P.append(P[0])
            if len(P) >= 2:
                subs.append([("L", P[k], P[k + 1]) for k in range(len(P) - 1)])
        elif tag == "circle":
            r = _f(el, "r")
            subs.append(_ellipse(_f(el, "cx"), _f(el, "cy"), r, r))
        elif tag == "ellipse":
            subs.append(_ellipse(_f(el, "cx"), _f(el, "cy"), _f(el, "rx"), _f(el, "ry")))
        elif tag == "rect":
            if el is root:
                continue
            x, y, w, h = _f(el, "x"), _f(el, "y"), _f(el, "width"), _f(el, "height")
            if (el.get("fill") or "").strip().lower() in ("white", "#fff", "#ffffff") and (el.get("stroke") in (None, "none")):
                continue                     # a white background
            if _f(el, "rx") or _f(el, "ry"):
                raise LineArtError("<rect> with rounded corners is not supported: use a <path>")
            P = [np.array(p, float) for p in ((x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y))]
            subs.append([("L", P[k], P[k + 1]) for k in range(4)])
    subs = [s for s in subs if s]
    if not subs:
        raise LineArtError("nothing to draw")
    return subs, viewbox


def _flatten(p0, c1, c2, p1, tol, out, depth=0):
    d = p1 - p0
    n = max(float(np.hypot(*d)), 1e-12)
    far = max(abs(d[0] * (c - p0)[1] - d[1] * (c - p0)[0]) / n for c in (c1, c2))
    if far <= tol or depth > 12:
        out.append(p1)
        return
    a, b, c = (p0 + c1) / 2, (c1 + c2) / 2, (c2 + p1) / 2
    e, f = (a + b) / 2, (b + c) / 2
    g = (e + f) / 2
    _flatten(p0, a, e, g, tol, out, depth + 1)
    _flatten(g, f, c, p1, tol, out, depth + 1)


def board_frame(board: Optional[Dict]):
    """The board's centre, the drawing's up and right (base xy) and the board's length along each."""
    if not board:
        up = np.array([-1.0, 0.0])
        return np.zeros(2), up, np.array([up[1], -up[0]]), BOARD_M[1], BOARD_M[0]
    C = np.array(board["corners_base_xy"], float)
    ctr = C.mean(0)
    sides = [C[1] - C[0], C[2] - C[1]]
    to_base = -ctr / max(np.linalg.norm(ctr), 1e-9)
    cands = [(s * v / np.linalg.norm(v), np.linalg.norm(v), k) for k, v in enumerate(sides) for s in (1, -1)]
    up, L_up, k = max(cands, key=lambda c: float(np.dot(c[0], to_base)))       # the edge facing the robot
    return ctr, up, np.array([up[1], -up[0]]), float(L_up), float(np.linalg.norm(sides[1 - k]))


def strokes_on_board(path, board: Optional[Dict] = None, margin_m: float = MARGIN_M,
                     height_m: Optional[float] = None) -> Tuple[List[np.ndarray], Dict]:
    """The SVG's lines in base xy (m): centred on the board, as large as fits inside the margin (or height_m tall)."""
    subs, _ = read_svg(path)
    ctrl = np.vstack([p for s in subs for seg in s for p in seg[1:]])
    lo, hi = ctrl.min(0), ctrl.max(0)
    span = np.maximum(hi - lo, 1e-9)
    ctr, up, right, L_up, L_rt = board_frame(board)
    s = min((L_up - 2 * margin_m) / span[1], (L_rt - 2 * margin_m) / span[0])
    if height_m:
        s = min(s, height_m / span[1])
    mid = (lo + hi) / 2
    tol = TOL_M / s
    out = []
    for segs in subs:
        P = [segs[0][1]]
        for seg in segs:
            if seg[0] == "L":
                P.append(seg[2])
            else:
                _flatten(*seg[1:], tol, P)
        P = np.array(P)
        Q = ctr + np.outer((P[:, 0] - mid[0]) * s, right) - np.outer((P[:, 1] - mid[1]) * s, up)
        keep = [Q[0]]
        for q in Q[1:]:
            if np.linalg.norm(q - keep[-1]) >= MIN_STEP_M:
                keep.append(q)
        if len(keep) == 1:                   # a dot: a short dash
            keep.append(keep[0] + 0.0015 * right)
        out.append(np.array(keep))
    n = sum(len(P) for P in out)
    info = dict(lines=len(out), points=n, scale_mm_per_unit=1000 * s, height_m=s * span[1], width_m=s * span[0],
                seconds=S_PER_POINT * n + S_PER_LINE * len(out),
                shortest_line_mm=1000 * min(float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) for P in out))
    return out, info


def render(strokes: Sequence[np.ndarray], board: Optional[Dict], out_png, px_per_mm: float = 3.0,
           pen_mm: float = 2.0) -> None:
    """The lines as the marker leaves them, seen upright (the robot beyond the top edge)."""
    import cv2
    ctr, up, right, L_up, L_rt = board_frame(board)
    W, H = int(L_rt * 1000 * px_per_mm), int(L_up * 1000 * px_per_mm)
    img = np.full((H, W, 3), 255, np.uint8)
    for P in strokes:
        d = P - ctr
        u = (d @ right) * 1000 * px_per_mm + W / 2
        v = H / 2 - (d @ up) * 1000 * px_per_mm
        cv2.polylines(img, [np.round(np.c_[u, v]).astype(np.int32)], False, (40, 40, 40),
                      max(1, int(round(pen_mm * px_per_mm))), cv2.LINE_AA)
        for x, y in np.c_[u, v]:
            cv2.circle(img, (int(round(x)), int(round(y))), 1, (0, 0, 230), -1)
    m = int(MARGIN_M * 1000 * px_per_mm)
    cv2.rectangle(img, (m, m), (W - m, H - m), (200, 200, 200), 1)
    cv2.imwrite(str(out_png), img)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check SVG line art for the pen (no robot).")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--board", default=None, help="a board file (default: the booth board's size, 22.6 x 23.8 cm)")
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args(argv)
    board = json.loads(Path(a.board).read_text()) if a.board else None
    bad = 0
    for f in a.files:
        try:
            strokes, info = strokes_on_board(f, board)
        except (LineArtError, ET.ParseError) as e:
            print(f"FAIL {f}: {e}")
            bad += 1
            continue
        verdict = "SLOW" if info["seconds"] > SLOW_S else "ok"
        print(f"{verdict:4s} {f}: {info['lines']} lines, {info['points']} points, about {info['seconds']:.0f} s; "
              f"{100 * info['height_m']:.1f} x {100 * info['width_m']:.1f} cm; shortest line "
              f"{info['shortest_line_mm']:.1f} mm")
        if not a.no_png:
            png = Path(f).with_suffix(".check.png")
            render(strokes, board, png)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
