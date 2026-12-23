"""Zhang-Suen thinning, spur pruning, and normalized skeleton point extraction."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Mask = npt.NDArray[np.bool_]
PointCloud = npt.NDArray[np.float64]

DEFAULT_ROUNDS = 64

_OFFSETS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


def _neighbours(padded: Mask) -> list[Mask]:
    """P2..P9 of Zhang-Suen: N, NE, E, SE, S, SW, W, NW."""
    return [
        padded[:-2, 1:-1],
        padded[:-2, 2:],
        padded[1:-1, 2:],
        padded[2:, 2:],
        padded[2:, 1:-1],
        padded[2:, :-2],
        padded[1:-1, :-2],
        padded[:-2, :-2],
    ]


def _zs_pass(mask: Mask, step: int) -> Mask:
    """One Zhang-Suen sub-iteration returning pixels marked for deletion."""
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), dtype=np.bool_)
    padded[1:-1, 1:-1] = mask
    p = _neighbours(padded)
    count = sum(n.astype(np.uint8) for n in p)
    ring = [*p, p[0]]
    transitions = sum((~ring[i] & ring[i + 1]).astype(np.uint8) for i in range(8))
    keep = mask & (count >= 2) & (count <= 6) & (transitions == 1)
    if step == 0:
        thinnable = ~(p[0] & p[2] & p[4]) & ~(p[2] & p[4] & p[6])
    else:
        thinnable = ~(p[0] & p[2] & p[6]) & ~(p[0] & p[4] & p[6])
    out: Mask = keep & thinnable
    return out


def zhang_suen(mask: Mask, *, max_rounds: int = DEFAULT_ROUNDS) -> Mask:
    """Thin a binary mask to a 1-pixel medial skeleton via Zhang-Suen."""
    current = np.asarray(mask, dtype=np.bool_).copy()
    for _ in range(max_rounds):
        changed = False
        for step in (0, 1):
            doomed = _zs_pass(current, step)
            if doomed.any():
                current = current & ~doomed
                changed = True
        if not changed:
            break
    return current


def _neighbor_count(mask: Mask) -> npt.NDArray[np.uint8]:
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), dtype=np.bool_)
    padded[1:-1, 1:-1] = mask
    p = _neighbours(padded)
    counts = np.zeros(mask.shape, dtype=np.uint8)
    for n in p:
        counts += n.astype(np.uint8)
    return counts


def _crossing_number(mask: Mask) -> npt.NDArray[np.uint8]:
    """Rutovitz crossing number: 0->1 transitions around the 8-neighbor ring."""
    padded = np.zeros((mask.shape[0] + 2, mask.shape[1] + 2), dtype=np.bool_)
    padded[1:-1, 1:-1] = mask
    p = _neighbours(padded)
    ring = [*p, p[0]]
    transitions = np.zeros(mask.shape, dtype=np.uint8)
    for i in range(8):
        transitions += (~ring[i] & ring[i + 1]).astype(np.uint8)
    return transitions


def _neighbors_of(mask: Mask, r: int, c: int) -> list[tuple[int, int]]:
    h, w = mask.shape
    out: list[tuple[int, int]] = []
    for dr, dc in _OFFSETS_8:
        nr, nc = r + dr, c + dc
        if 0 <= nr < h and 0 <= nc < w and bool(mask[nr, nc]):
            out.append((nr, nc))
    return out


def prune_spurs(skeleton: Mask, *, max_length: int = 6) -> Mask:
    """Remove terminal skeleton branches (spurs) shorter than `max_length` pixels.

    Only branches terminating at a junction (crossing number >= 3) are pruned; isolated
    strokes whose both ends are endpoints are preserved regardless of length.
    """
    if max_length <= 0:
        return np.asarray(skeleton, dtype=np.bool_).copy()

    current = np.asarray(skeleton, dtype=np.bool_).copy()
    while True:
        trans = _crossing_number(current)
        endpoints = list(zip(*np.nonzero(current & (trans == 1)), strict=True))
        if not endpoints:
            break

        to_remove: list[tuple[int, int]] = []
        for er, ec in endpoints:
            path: list[tuple[int, int]] = [(int(er), int(ec))]
            prev: tuple[int, int] | None = None
            curr = (int(er), int(ec))
            hit_junction = False

            while len(path) <= max_length:
                nbrs = [n for n in _neighbors_of(current, curr[0], curr[1]) if n != prev]
                if not nbrs:
                    break
                if any(int(trans[n[0], n[1]]) >= 3 for n in nbrs):
                    hit_junction = True
                    break
                if len(nbrs) > 1:
                    # Adjacent to a junction cluster or thick crossing
                    hit_junction = True
                    break
                nxt = nbrs[0]
                if int(trans[nxt[0], nxt[1]]) == 1:
                    # Reached another endpoint: this is an isolated stroke, never prune
                    break
                path.append(nxt)
                prev = curr
                curr = nxt

            if hit_junction and 0 < len(path) <= max_length:
                to_remove.extend(path)

        if not to_remove:
            break
        for r, c in to_remove:
            current[r, c] = False
    return current


def skeleton_points(skeleton: Mask) -> PointCloud:
    """Convert a binary skeleton mask into normalized `(N, 2)` `(x, y)` coordinates in `[0, 1]^2`."""
    h, w = skeleton.shape
    ys, xs = np.nonzero(skeleton)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return np.column_stack([(xs + 0.5) / w, (ys + 0.5) / h]).astype(np.float64)
