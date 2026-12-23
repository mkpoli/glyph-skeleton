"""Box-normalized even-odd scanline rasterization and filled IoU."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from .outlines import Ring

FloatGrid = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]


def rasterize(
    rings: Sequence[Ring],
    side: int = 128,
    *,
    sub: int = 2,
    keep_aspect: bool = False,
    padding: float = 0.0,
) -> FloatGrid:
    """Rasterize closed polygon rings onto a `side × side` coverage grid in `[0, 1]`.

    By default (`keep_aspect=False`), x and y are stretched independently to fill `[0, 1]^2`
    so scale and aspect ratio are factored out before thinning. Set `keep_aspect=True` to
    preserve the glyph's aspect ratio centered in the square.
    """
    if not rings:
        return np.zeros((side, side), dtype=np.float64)

    points = np.vstack(rings)
    minx, miny = float(points[:, 0].min()), float(points[:, 1].min())
    maxx, maxy = float(points[:, 0].max()), float(points[:, 1].max())
    width = max(maxx - minx, 1e-9)
    height = max(maxy - miny, 1e-9)

    inner = 1.0 - 2.0 * padding
    if inner <= 0.0:
        raise ValueError(f"padding must be < 0.5, got {padding}")

    edges = np.vstack([np.column_stack([ring[:-1], ring[1:]]) for ring in rings])
    if keep_aspect:
        span = max(width, height)
        ox = padding + 0.5 * inner * (1.0 - width / span)
        oy = padding + 0.5 * inner * (1.0 - height / span)
        x0 = ox + inner * (edges[:, 0] - minx) / span
        y0 = oy + inner * (edges[:, 1] - miny) / span
        x1 = ox + inner * (edges[:, 2] - minx) / span
        y1 = oy + inner * (edges[:, 3] - miny) / span
    else:
        x0 = padding + inner * (edges[:, 0] - minx) / width
        y0 = padding + inner * (edges[:, 1] - miny) / height
        x1 = padding + inner * (edges[:, 2] - minx) / width
        y1 = padding + inner * (edges[:, 3] - miny) / height

    dy = y1 - y0
    non_horiz = dy != 0.0
    x0, y0, x1, y1 = x0[non_horiz], y0[non_horiz], x1[non_horiz], y1[non_horiz]
    slope = (x1 - x0) / dy[non_horiz]

    fine = side * sub
    centres = (np.arange(fine, dtype=np.float64) + 0.5) / fine
    grid = np.zeros((fine, fine), dtype=np.uint8)
    for row, y in enumerate(centres):
        hit = (y0 > y) != (y1 > y)
        if not hit.any():
            continue
        crossings = np.sort(x0[hit] + slope[hit] * (y - y0[hit]))
        grid[row] = np.searchsorted(crossings, centres, side="right") % 2

    out = grid.reshape(side, sub, side, sub).mean(axis=(1, 3))
    return np.asarray(out, dtype=np.float64)


def to_mask(grid: FloatGrid, threshold: float = 0.5) -> Mask:
    """Threshold a coverage grid into a boolean mask."""
    return np.asarray(grid > threshold, dtype=np.bool_)


def iou(left: FloatGrid | Mask, right: FloatGrid | Mask, threshold: float = 0.5) -> float:
    """Intersection over union of two rasters or boolean masks."""
    a = left if left.dtype == np.bool_ else (left > threshold)
    b = right if right.dtype == np.bool_ else (right > threshold)
    union = int(np.logical_or(a, b).sum())
    return float(np.logical_and(a, b).sum() / union) if union else 0.0
