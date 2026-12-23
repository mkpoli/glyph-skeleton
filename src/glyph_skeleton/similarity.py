"""Detail-free skeleton similarity metrics (directed/symmetric Chamfer + filled IoU)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .graph import SkeletonGraph, extract_graph
from .outlines import Ring, rings_from_font
from .raster import FloatGrid, Mask, iou, rasterize, to_mask
from .thin import PointCloud, prune_spurs, skeleton_points, zhang_suen


@dataclass(frozen=True)
class GlyphSkeleton:
    """Extracted medial skeleton, binary mask, point cloud, and planar topology graph."""

    filled: FloatGrid
    mask: Mask
    skeleton: Mask
    points: PointCloud
    graph: SkeletonGraph


@dataclass(frozen=True)
class ComparisonResult:
    """Pairwise comparison between two glyph skeletons."""

    directed_ab: float
    directed_ba: float
    symmetric_chamfer: float
    max_chamfer: float
    filled_iou: float
    filled_distance: float
    topo_a: dict[str, int]
    topo_b: dict[str, int]

    def to_dict(self) -> dict[str, object]:
        return {
            "directed_ab": round(self.directed_ab, 5),
            "directed_ba": round(self.directed_ba, 5),
            "symmetric_chamfer": round(self.symmetric_chamfer, 5),
            "max_chamfer": round(self.max_chamfer, 5),
            "filled_iou": round(self.filled_iou, 5),
            "filled_distance": round(self.filled_distance, 5),
            "topo_a": self.topo_a,
            "topo_b": self.topo_b,
        }


def directed_chamfer(a: PointCloud, b: PointCloud) -> float:
    """Mean Euclidean distance from each point in `a` to its nearest point in `b`."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    dx = a[:, 0:1] - b[:, 0]
    dy = a[:, 1:2] - b[:, 1]
    d2 = dx * dx + dy * dy
    return float(np.nanmean(np.sqrt(d2.min(axis=1))))


def symmetric_chamfer(a: PointCloud, b: PointCloud) -> float:
    """Symmetric Chamfer distance: `0.5 * (d(a -> b) + d(b -> a))`."""
    return 0.5 * (directed_chamfer(a, b) + directed_chamfer(b, a))


def max_chamfer(a: PointCloud, b: PointCloud) -> float:
    """Worst-direction mean nearest-neighbor distance: `max(d(a -> b), d(b -> a))`."""
    return max(directed_chamfer(a, b), directed_chamfer(b, a))


def extract_skeleton(
    rings: Sequence[Ring],
    *,
    side: int = 128,
    sub: int = 2,
    keep_aspect: bool = False,
    prune: int = 6,
    merge_radius: float = 0.04,
) -> GlyphSkeleton:
    """Run the full pipeline from polygon rings to skeleton, point cloud, and planar graph."""
    filled = rasterize(rings, side=side, sub=sub, keep_aspect=keep_aspect)
    mask = to_mask(filled)
    skel = zhang_suen(mask)
    if prune > 0:
        skel = prune_spurs(skel, max_length=prune)
    pts = skeleton_points(skel)
    graph = extract_graph(skel, merge_radius=merge_radius)
    return GlyphSkeleton(filled=filled, mask=mask, skeleton=skel, points=pts, graph=graph)


def compare_skeletons(a: GlyphSkeleton, b: GlyphSkeleton) -> ComparisonResult:
    """Compare two extracted glyph skeletons."""
    dab = directed_chamfer(a.points, b.points)
    dba = directed_chamfer(b.points, a.points)
    fiou = iou(a.mask, b.mask)
    return ComparisonResult(
        directed_ab=dab,
        directed_ba=dba,
        symmetric_chamfer=0.5 * (dab + dba),
        max_chamfer=max(dab, dba),
        filled_iou=fiou,
        filled_distance=1.0 - fiou,
        topo_a=a.graph.summary(),
        topo_b=b.graph.summary(),
    )


def compare_glyphs(
    font_a: str | Path,
    char_a: str,
    char_b: str,
    *,
    font_b: str | Path | None = None,
    font_number_a: int = 0,
    font_number_b: int = 0,
    variation_a: Mapping[str, float] | None = None,
    variation_b: Mapping[str, float] | None = None,
    side: int = 128,
    keep_aspect: bool = False,
    prune: int = 6,
    merge_radius: float = 0.04,
) -> ComparisonResult:
    """Extract and compare skeletons for two characters from one or two fonts."""
    rings_a = rings_from_font(font_a, char_a, font_number=font_number_a, variation=variation_a)
    rings_b = rings_from_font(
        font_b if font_b is not None else font_a,
        char_b,
        font_number=font_number_b,
        variation=variation_b if variation_b is not None else variation_a,
    )
    skel_a = extract_skeleton(rings_a, side=side, keep_aspect=keep_aspect, prune=prune, merge_radius=merge_radius)
    skel_b = extract_skeleton(rings_b, side=side, keep_aspect=keep_aspect, prune=prune, merge_radius=merge_radius)
    return compare_skeletons(skel_a, skel_b)
