"""Extract closed polygon rings from font glyphs and SVG path strings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from fontTools.pens.recordingPen import DecomposingRecordingPen, RecordingPen
from fontTools.ttLib import TTFont
from fontTools.varLib.mutator import instantiateVariableFont

Ring = npt.NDArray[np.float64]

STEPS = 16
_QUAD_BASIS = tuple(
    ((1.0 - s / STEPS) ** 2, 2.0 * (1.0 - s / STEPS) * (s / STEPS), (s / STEPS) ** 2)
    for s in range(1, STEPS + 1)
)
_CUBIC_BASIS = tuple(
    (
        (1.0 - s / STEPS) ** 3,
        3.0 * ((1.0 - s / STEPS) ** 2) * (s / STEPS),
        3.0 * (1.0 - s / STEPS) * ((s / STEPS) ** 2),
        (s / STEPS) ** 3,
    )
    for s in range(1, STEPS + 1)
)

_SVG_TOKEN_RE = re.compile(r"[MmLlHhVvQqCcZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _close_ring(points: list[tuple[float, float]]) -> Ring | None:
    if len(points) < 3:
        return None
    ring = np.asarray(points, dtype=np.float64)
    if not np.array_equal(ring[0], ring[-1]):
        ring = np.vstack([ring, ring[:1]])
    return ring


def _flatten_qcurve(
    current: tuple[float, float],
    pts: tuple[tuple[float, float], ...],
    append: Any,
) -> tuple[float, float]:
    """Flatten a TrueType quadratic spline run (with implied on-curve midpoints)."""
    if not pts:
        return current
    off = pts[:-1]
    end = pts[-1]
    x0, y0 = current
    if not off:
        append(end)
        return end
    for i, (cx, cy) in enumerate(off):
        if i + 1 < len(off):
            nx, ny = off[i + 1]
            tx, ty = 0.5 * (cx + nx), 0.5 * (cy + ny)
        else:
            tx, ty = end
        for b0, b1, b2 in _QUAD_BASIS:
            append((b0 * x0 + b1 * cx + b2 * tx, b0 * y0 + b1 * cy + b2 * ty))
        x0, y0 = tx, ty
    return end


def _rings_from_recording(value: list[tuple[str, tuple[Any, ...]]]) -> list[Ring]:
    out: list[Ring] = []
    points: list[tuple[float, float]] = []
    current = (0.0, 0.0)

    def flush() -> None:
        nonlocal points
        ring = _close_ring(points)
        if ring is not None:
            out.append(ring)
        points = []

    for op, args in value:
        if op == "moveTo":
            flush()
            current = (float(args[0][0]), float(args[0][1]))
            points.append(current)
        elif op == "lineTo":
            current = (float(args[0][0]), float(args[0][1]))
            points.append(current)
        elif op == "qCurveTo":
            if args and args[-1] is None:
                # All-off-curve closed TrueType contour
                off = tuple((float(p[0]), float(p[1])) for p in args[:-1])
                start = (0.5 * (off[-1][0] + off[0][0]), 0.5 * (off[-1][1] + off[0][1]))
                points.append(start)
                current = _flatten_qcurve(start, (*off, start), points.append)
            else:
                pts = tuple((float(p[0]), float(p[1])) for p in args)
                current = _flatten_qcurve(current, pts, points.append)
        elif op == "curveTo":
            if len(args) == 3:
                c1, c2, end = args
                x0, y0 = current
                c1x, c1y = float(c1[0]), float(c1[1])
                c2x, c2y = float(c2[0]), float(c2[1])
                ex, ey = float(end[0]), float(end[1])
                for b0, b1, b2, b3 in _CUBIC_BASIS:
                    points.append((
                        b0 * x0 + b1 * c1x + b2 * c2x + b3 * ex,
                        b0 * y0 + b1 * c1y + b2 * c2y + b3 * ey,
                    ))
                current = (ex, ey)
            elif len(args) > 3:
                # Super-bezier cubic spline (rare): fall back to segment endpoints
                for p in args:
                    current = (float(p[0]), float(p[1]))
                    points.append(current)
        elif op in ("closePath", "endPath"):
            flush()
    flush()
    return out


def rings_from_font(
    font_path: str | Path,
    char: str,
    *,
    font_number: int = 0,
    variation: Mapping[str, float] | None = None,
) -> list[Ring]:
    """Extract flattened closed contour rings for a character from a font file.

    Supports TTF, OTF, TTC/OTC (via `font_number`), and variable fonts (via `variation`,
    e.g. `{"wght": 400}`). Output coordinates have y-up converted to y-down for rasterization.
    """
    if len(char) != 1:
        raise ValueError(f"Expected a single character, got {char!r}")

    font = TTFont(str(font_path), fontNumber=font_number)
    try:
        if variation and "fvar" in font:
            font = instantiateVariableFont(font, dict(variation), inplace=False)
        cmap = font.getBestCmap()
        if cmap is None:
            raise ValueError(f"Font {font_path} has no Unicode cmap")
        glyph_name = cmap.get(ord(char))
        if glyph_name is None:
            raise KeyError(f"Character {char!r} (U+{ord(char):04X}) not found in {font_path}")
        glyph_set = font.getGlyphSet()
        rec = RecordingPen()
        decomp = DecomposingRecordingPen(glyph_set)
        glyph_set[glyph_name].draw(decomp)
        decomp.replay(rec)
        rings = _rings_from_recording(rec.value)
    finally:
        font.close()

    # Flip y-axis (font coordinates are y-up; image/SVG grids are y-down)
    flipped: list[Ring] = []
    for ring in rings:
        r = ring.copy()
        r[:, 1] = -r[:, 1]
        flipped.append(r)
    return flipped


def rings_from_svg_path(d: str) -> list[Ring]:
    """Extract flattened closed contour rings from an SVG path `d` attribute string.

    Supports M/m, L/l, H/h, V/v, Q/q, C/c, and Z/z commands.
    """
    tokens = _SVG_TOKEN_RE.findall(d)
    out: list[Ring] = []
    points: list[tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    idx = 0
    cmd = ""

    def flush() -> None:
        nonlocal points
        ring = _close_ring(points)
        if ring is not None:
            out.append(ring)
        points = []

    def next_float() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    while idx < len(tokens):
        tok = tokens[idx]
        if tok.isalpha():
            cmd = tok
            idx += 1
        elif not cmd:
            raise ValueError(f"Unexpected numeric token {tok!r} before command")

        if cmd in ("M", "m"):
            flush()
            x, y = next_float(), next_float()
            if cmd == "m":
                x, y = cx + x, cy + y
            cx, cy = x, y
            sx, sy = x, y
            points.append((cx, cy))
            # Subsequent coordinate pairs after M/m are implicit L/l
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = next_float(), next_float()
            if cmd == "l":
                x, y = cx + x, cy + y
            cx, cy = x, y
            points.append((cx, cy))
        elif cmd in ("H", "h"):
            x = next_float()
            cx = x if cmd == "H" else cx + x
            points.append((cx, cy))
        elif cmd in ("V", "v"):
            y = next_float()
            cy = y if cmd == "V" else cy + y
            points.append((cx, cy))
        elif cmd in ("Q", "q"):
            qx, qy, x, y = next_float(), next_float(), next_float(), next_float()
            if cmd == "q":
                qx, qy, x, y = cx + qx, cy + qy, cx + x, cy + y
            for b0, b1, b2 in _QUAD_BASIS:
                points.append((b0 * cx + b1 * qx + b2 * x, b0 * cy + b1 * qy + b2 * y))
            cx, cy = x, y
        elif cmd in ("C", "c"):
            c1x, c1y, c2x, c2y, x, y = (
                next_float(),
                next_float(),
                next_float(),
                next_float(),
                next_float(),
                next_float(),
            )
            if cmd == "c":
                c1x, c1y = cx + c1x, cy + c1y
                c2x, c2y = cx + c2x, cy + c2y
                x, y = cx + x, cy + y
            for b0, b1, b2, b3 in _CUBIC_BASIS:
                points.append((
                    b0 * cx + b1 * c1x + b2 * c2x + b3 * x,
                    b0 * cy + b1 * c1y + b2 * c2y + b3 * y,
                ))
            cx, cy = x, y
        elif cmd in ("Z", "z"):
            cx, cy = sx, sy
            flush()
            cmd = ""
        else:
            raise ValueError(f"Unsupported SVG path command: {cmd!r}")

    flush()
    return out
