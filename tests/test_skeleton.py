"""Unit tests for glyph_skeleton."""

from __future__ import annotations

import numpy as np
import pytest

from glyph_skeleton import (
    compare_skeletons,
    directed_chamfer,
    extract_graph,
    extract_skeleton,
    iou,
    max_chamfer,
    prune_spurs,
    rasterize,
    rings_from_svg_path,
    skeleton_points,
    symmetric_chamfer,
    zhang_suen,
)


def _rect_path(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"M {x0} {y0} L {x1} {y0} L {x1} {y1} L {x0} {y1} Z"


def _plus_rings() -> list[np.ndarray]:
    """A thick '+' shape (like 十): one horizontal bar + one vertical bar."""
    d = _rect_path(10, 44, 90, 56) + " " + _rect_path(44, 10, 56, 90)
    # Use a single non-overlapping union polygon for clean even-odd fill
    union_d = (
        "M 44 10 L 56 10 L 56 44 L 90 44 L 90 56 L 56 56 "
        "L 56 90 L 44 90 L 44 56 L 10 56 L 10 44 L 44 44 Z"
    )
    _ = d
    return rings_from_svg_path(union_d)


def _box_ring_rings() -> list[np.ndarray]:
    """A hollow square frame (like 口): outer square minus inner square."""
    d = _rect_path(10, 10, 90, 90) + " " + _rect_path(22, 22, 78, 78)
    return rings_from_svg_path(d)


def _two_bars_rings() -> list[np.ndarray]:
    """Two disjoint horizontal bars (like 二)."""
    d = _rect_path(20, 20, 80, 32) + " " + _rect_path(10, 68, 90, 80)
    return rings_from_svg_path(d)


def test_svg_path_parsing_commands() -> None:
    d = "M 0 0 h 100 v 100 H 0 Z"
    rings = rings_from_svg_path(d)
    assert len(rings) == 1
    assert rings[0].shape == (5, 2)
    assert np.allclose(rings[0][0], rings[0][-1])

    curved = rings_from_svg_path("M 0 0 Q 50 0 50 50 C 50 100 0 100 0 50 Z")
    assert len(curved) == 1
    assert len(curved[0]) > 20


def test_rasterize_and_iou() -> None:
    rings = rings_from_svg_path(_rect_path(10, 10, 90, 90))
    grid = rasterize(rings, side=32)
    assert grid.shape == (32, 32)
    assert float(grid.mean()) > 0.99
    assert iou(grid, grid) == pytest.approx(1.0)


def test_zhang_suen_and_spurs() -> None:
    # Create a horizontal line with a 3-pixel vertical spur at the midpoint
    skel = np.zeros((32, 32), dtype=np.bool_)
    skel[16, 4:28] = True
    skel[13:16, 16] = True
    pruned = prune_spurs(skel, max_length=4)
    assert not pruned[13:16, 16].any()
    assert pruned[16, 4:28].all()

    # Isolated 3-pixel stroke (no junction) must NOT be pruned
    iso = np.zeros((32, 32), dtype=np.bool_)
    iso[10, 10:13] = True
    assert np.array_equal(prune_spurs(iso, max_length=6), iso)


def test_plus_topology_collapses_split_crossing() -> None:
    skel = extract_skeleton(_plus_rings(), side=96, prune=4, merge_radius=0.06)
    s = skel.graph.summary()
    assert s["components"] == 1
    assert s["endpoints"] == 4
    assert s["junctions"] == 1
    assert s["loops"] == 0
    junc = [n for n in skel.graph.nodes if n.kind == "junction"]
    assert junc[0].degree == 4


def test_hollow_square_has_one_loop() -> None:
    skel = extract_skeleton(_box_ring_rings(), side=96, prune=4, merge_radius=0.04)
    s = skel.graph.summary()
    assert s["components"] == 1
    assert s["loops"] == 1


def test_two_disjoint_bars_have_two_components() -> None:
    skel = extract_skeleton(_two_bars_rings(), side=96, prune=4, merge_radius=0.04)
    s = skel.graph.summary()
    assert s["components"] == 2
    assert s["endpoints"] == 4
    assert s["junctions"] == 0
    assert s["loops"] == 0


def test_chamfer_similarity_metrics() -> None:
    plus = extract_skeleton(_plus_rings(), side=96, prune=4)
    box = extract_skeleton(_box_ring_rings(), side=96, prune=4)
    two = extract_skeleton(_two_bars_rings(), side=96, prune=4)

    self_cmp = compare_skeletons(plus, plus)
    assert self_cmp.symmetric_chamfer == pytest.approx(0.0)
    assert self_cmp.filled_iou == pytest.approx(1.0)
    assert self_cmp.filled_distance == pytest.approx(0.0)

    diff_cmp = compare_skeletons(plus, box)
    assert diff_cmp.symmetric_chamfer > 0.1
    assert diff_cmp.max_chamfer >= diff_cmp.symmetric_chamfer

    # Slightly shifted '+' should be much closer to '+' than '口' or '二'
    shifted_d = (
        "M 46 10 L 58 10 L 58 46 L 90 46 L 90 58 L 58 58 "
        "L 58 90 L 46 90 L 46 58 L 10 58 L 10 46 L 46 46 Z"
    )
    shifted_plus = extract_skeleton(rings_from_svg_path(shifted_d), side=96, prune=4)
    assert compare_skeletons(plus, shifted_plus).symmetric_chamfer < 0.03
    assert compare_skeletons(plus, shifted_plus).symmetric_chamfer < compare_skeletons(plus, two).symmetric_chamfer


def test_empty_point_cloud_returns_nan() -> None:
    empty = np.zeros((0, 2), dtype=np.float64)
    pts = np.array([[0.5, 0.5]], dtype=np.float64)
    assert np.isnan(directed_chamfer(empty, pts))
    assert np.isnan(symmetric_chamfer(empty, pts))
    assert np.isnan(max_chamfer(empty, pts))


def test_svg_and_json_export() -> None:
    skel = extract_skeleton(_plus_rings(), side=64, prune=4)
    svg = skel.graph.to_svg()
    assert svg.startswith("<svg")
    assert "</svg>" in svg
    data = skel.graph.to_dict()
    assert "summary" in data and "nodes" in data and "edges" in data


def test_zhang_suen_thinning_reduces_area() -> None:
    mask = np.zeros((32, 32), dtype=np.bool_)
    mask[10:22, 4:28] = True
    thinned = zhang_suen(mask)
    pts = skeleton_points(thinned)
    assert 0 < len(pts) < int(mask.sum()) / 4
    g = extract_graph(thinned)
    assert g.components == 1
