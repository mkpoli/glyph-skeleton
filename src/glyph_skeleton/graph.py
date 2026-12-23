"""Planar skeleton graph extraction with nearby-junction merging."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .thin import Mask, _neighbor_count, _neighbors_of

NodeKind = Literal["endpoint", "junction", "isolated"]


@dataclass(frozen=True)
class Node:
    """A vertex of the planar skeleton graph in normalized `[0, 1]^2` coordinates."""

    id: int
    x: float
    y: float
    degree: int
    kind: NodeKind


@dataclass(frozen=True)
class Edge:
    """A skeleton branch connecting two nodes (or a closed loop when `u == v`)."""

    u: int
    v: int
    points: tuple[tuple[float, float], ...]
    length: float


@dataclass(frozen=True)
class SkeletonGraph:
    """Planar graph representation of a thinned glyph skeleton."""

    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    components: int
    loops: int

    @property
    def endpoints(self) -> int:
        return sum(1 for n in self.nodes if n.kind == "endpoint")

    @property
    def junctions(self) -> int:
        return sum(1 for n in self.nodes if n.kind == "junction")

    def summary(self) -> dict[str, int]:
        return {
            "nodes": len(self.nodes),
            "edges": len(self.edges),
            "endpoints": self.endpoints,
            "junctions": self.junctions,
            "components": self.components,
            "loops": self.loops,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "summary": self.summary(),
            "nodes": [
                {"id": n.id, "x": round(n.x, 4), "y": round(n.y, 4), "degree": n.degree, "kind": n.kind}
                for n in self.nodes
            ],
            "edges": [
                {
                    "u": e.u,
                    "v": e.v,
                    "length": round(e.length, 4),
                    "points": [[round(x, 4), round(y, 4)] for x, y in e.points],
                }
                for e in self.edges
            ],
        }

    def to_svg(self, size: int = 256) -> str:
        """Render the skeleton graph as a standalone SVG for visual inspection."""
        lines: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">',
            f'  <rect width="{size}" height="{size}" fill="#ffffff"/>',
        ]
        for edge in self.edges:
            if len(edge.points) < 2:
                continue
            pts = " ".join(f"{x * size:.1f},{y * size:.1f}" for x, y in edge.points)
            lines.append(
                f'  <polyline points="{pts}" fill="none" stroke="#1f2937" stroke-width="2" '
                'stroke-linecap="round" stroke-linejoin="round"/>'
            )
        for node in self.nodes:
            color = "#dc2626" if node.kind == "junction" else "#2563eb"
            r = 4.0 if node.kind == "junction" else 3.0
            lines.append(
                f'  <circle cx="{node.x * size:.1f}" cy="{node.y * size:.1f}" r="{r:.1f}" fill="{color}"/>'
            )
        lines.append("</svg>")
        return "\n".join(lines)


def _clean_staircases(mask: Mask) -> Mask:
    """Remove redundant 90-degree staircase corner pixels while preserving 8-connectivity."""
    out = np.asarray(mask, dtype=np.bool_).copy()
    h, w = out.shape
    ys, xs = np.nonzero(out)
    for r, c in zip(ys, xs, strict=True):
        ri, ci = int(r), int(c)
        if ri == 0 or ri == h - 1 or ci == 0 or ci == w - 1:
            continue
        n = bool(out[ri - 1, ci])
        s = bool(out[ri + 1, ci])
        e = bool(out[ri, ci + 1])
        west = bool(out[ri, ci - 1])
        ne = bool(out[ri - 1, ci + 1])
        nw = bool(out[ri - 1, ci - 1])
        se = bool(out[ri + 1, ci + 1])
        sw = bool(out[ri + 1, ci - 1])
        # A corner pixel whose two 4-neighbors are connected diagonally and no other branch relies on it
        if (
            (n and e and not sw and not s and not west)
            or (e and s and not nw and not n and not west)
            or (s and west and not ne and not n and not e)
            or (west and n and not se and not s and not e)
        ):
            out[ri, ci] = False
    return out


def _polyline_length(pts: list[tuple[float, float]]) -> float:
    total = 0.0
    for i in range(1, len(pts)):
        dx = pts[i][0] - pts[i - 1][0]
        dy = pts[i][1] - pts[i - 1][1]
        total += float(np.hypot(dx, dy))
    return total


def extract_graph(skeleton: Mask, *, merge_radius: float = 0.04) -> SkeletonGraph:
    """Extract a planar skeleton graph from a 1-pixel binary skeleton.

    Nearby junctions within `merge_radius` (in normalized `[0, 1]` coordinates) are merged
    into a single node so that split 8-connected X-crossings (two adjacent T-junctions)
    collapse into one degree-4 crossing node.
    """
    clean = _clean_staircases(skeleton)
    h, w = clean.shape
    counts = _neighbor_count(clean)

    # 1. Assign pixel roles: isolated (deg 0), endpoint (deg 1), chain (deg 2), junction (deg >= 3)
    node_pixels: dict[tuple[int, int], int] = {}
    node_groups: list[list[tuple[int, int]]] = []
    node_kinds: list[NodeKind] = []

    visited_junc: set[tuple[int, int]] = set()
    ys, xs = np.nonzero(clean)
    all_fg = {(int(r), int(c)) for r, c in zip(ys, xs, strict=True)}
    if not all_fg:
        return SkeletonGraph(nodes=(), edges=(), components=0, loops=0)

    # Connected components of foreground pixels for exact component count
    seen_cc: set[tuple[int, int]] = set()
    components = 0
    for px in all_fg:
        if px in seen_cc:
            continue
        components += 1
        q = collections.deque([px])
        seen_cc.add(px)
        while q:
            cur = q.popleft()
            for nb in _neighbors_of(clean, cur[0], cur[1]):
                if nb not in seen_cc:
                    seen_cc.add(nb)
                    q.append(nb)

    # Group connected junction pixels into initial junction clusters
    for r, c in sorted(all_fg):
        deg = int(counts[r, c])
        if deg == 0:
            nid = len(node_groups)
            node_groups.append([(r, c)])
            node_kinds.append("isolated")
            node_pixels[(r, c)] = nid
        elif deg == 1:
            nid = len(node_groups)
            node_groups.append([(r, c)])
            node_kinds.append("endpoint")
            node_pixels[(r, c)] = nid
        elif deg >= 3 and (r, c) not in visited_junc:
            nid = len(node_groups)
            cluster: list[tuple[int, int]] = []
            q = collections.deque([(r, c)])
            visited_junc.add((r, c))
            while q:
                cur = q.popleft()
                cluster.append(cur)
                node_pixels[cur] = nid
                for nb in _neighbors_of(clean, cur[0], cur[1]):
                    if int(counts[nb[0], nb[1]]) >= 3 and nb not in visited_junc:
                        visited_junc.add(nb)
                        q.append(nb)
            node_groups.append(cluster)
            node_kinds.append("junction")

    # 2. Trace chain edges between initial nodes
    raw_edges: list[tuple[int, int, list[tuple[int, int]]]] = []
    visited_chain: set[tuple[int, int]] = set()

    def px_to_norm(r: int, c: int) -> tuple[float, float]:
        return ((c + 0.5) / w, (r + 0.5) / h)

    # First trace edges starting from each node cluster into adjacent chain pixels (or direct node-node)
    seen_direct: set[tuple[int, int]] = set()
    for nid, group in enumerate(node_groups):
        for r, c in group:
            for nb in _neighbors_of(clean, r, c):
                if nb in node_pixels:
                    other = node_pixels[nb]
                    if other != nid:
                        key = (min(nid, other), max(nid, other))
                        if key not in seen_direct:
                            seen_direct.add(key)
                            raw_edges.append((nid, other, [(r, c), nb]))
                    continue
                if nb in visited_chain:
                    continue
                # Walk along degree-2 chain
                chain: list[tuple[int, int]] = [(r, c), nb]
                visited_chain.add(nb)
                prev = (r, c)
                cur = nb
                end_nid: int | None = None
                while True:
                    nexts = [x for x in _neighbors_of(clean, cur[0], cur[1]) if x != prev]
                    if not nexts:
                        break
                    nxt = nexts[0]
                    if nxt in node_pixels:
                        end_nid = node_pixels[nxt]
                        chain.append(nxt)
                        break
                    if nxt in visited_chain:
                        break
                    visited_chain.add(nxt)
                    chain.append(nxt)
                    prev = cur
                    cur = nxt
                if end_nid is not None:
                    raw_edges.append((nid, end_nid, chain))

    # Any unvisited chain pixels form pure closed loops (e.g. a circle 'O' with no junctions)
    pure_loops = 0
    for r, c in sorted(all_fg):
        if (r, c) in node_pixels or (r, c) in visited_chain:
            continue
        pure_loops += 1
        # Promote one pixel as a synthetic loop anchor node
        nid = len(node_groups)
        node_groups.append([(r, c)])
        node_kinds.append("junction")
        node_pixels[(r, c)] = nid
        loop_pts: list[tuple[int, int]] = [(r, c)]
        visited_chain.add((r, c))
        nbrs = _neighbors_of(clean, r, c)
        if nbrs:
            prev = (r, c)
            cur = nbrs[0]
            while cur != (r, c):
                visited_chain.add(cur)
                loop_pts.append(cur)
                nexts = [x for x in _neighbors_of(clean, cur[0], cur[1]) if x != prev]
                if not nexts:
                    break
                prev = cur
                cur = nexts[0]
            loop_pts.append((r, c))
        raw_edges.append((nid, nid, loop_pts))

    # 3. Merge nearby junction nodes within merge_radius (collapses split X-crossings)
    n_init = len(node_groups)
    parent = list(range(n_init))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    centroids = [
        (
            float(np.mean([(c + 0.5) / w for _, c in grp])),
            float(np.mean([(r + 0.5) / h for r, _ in grp])),
        )
        for grp in node_groups
    ]

    if merge_radius > 0.0:
        junc_ids = [i for i, k in enumerate(node_kinds) if k == "junction"]
        r2 = merge_radius * merge_radius
        for idx_i, i in enumerate(junc_ids):
            xi, yi = centroids[i]
            for j in junc_ids[idx_i + 1 :]:
                xj, yj = centroids[j]
                if (xi - xj) ** 2 + (yi - yj) ** 2 <= r2:
                    ri_root, rj_root = find(i), find(j)
                    if ri_root != rj_root:
                        parent[max(ri_root, rj_root)] = min(ri_root, rj_root)

    # Rebuild compact node list and edges
    root_to_new: dict[int, int] = {}
    merged_groups: list[list[tuple[int, int]]] = []
    merged_kinds: list[NodeKind] = []
    for i in range(n_init):
        root = find(i)
        if root not in root_to_new:
            root_to_new[root] = len(merged_groups)
            merged_groups.append([])
            merged_kinds.append(node_kinds[root])
        merged_groups[root_to_new[root]].extend(node_groups[i])

    merged_centroids = [
        (
            float(np.mean([(c + 0.5) / w for _, c in grp])),
            float(np.mean([(r + 0.5) / h for r, _ in grp])),
        )
        for grp in merged_groups
    ]

    edges: list[Edge] = []
    degrees = [0] * len(merged_groups)
    for u_raw, v_raw, chain in raw_edges:
        u = root_to_new[find(u_raw)]
        v = root_to_new[find(v_raw)]
        norm_pts = [px_to_norm(r, c) for r, c in chain]
        # Drop internal short bridge edges collapsed by merging two adjacent junctions
        if u == v and len(chain) <= max(3, int(round(merge_radius * max(h, w) * 1.5))):
            if u_raw != v_raw:
                continue
        # Snap endpoints to merged node centroids
        norm_pts[0] = merged_centroids[u]
        norm_pts[-1] = merged_centroids[v]
        length = _polyline_length(norm_pts)
        edges.append(Edge(u=u, v=v, points=tuple(norm_pts), length=length))
        degrees[u] += 1
        degrees[v] += 1

    nodes: list[Node] = []
    for nid, (cx, cy) in enumerate(merged_centroids):
        deg = degrees[nid]
        kind: NodeKind = "isolated" if deg == 0 else ("endpoint" if deg == 1 else "junction")
        nodes.append(Node(id=nid, x=cx, y=cy, degree=deg, kind=kind))

    # First Betti number: |E| - |V| + C (clamped at 0 for empty/degenerate cases)
    loops = max(0, len(edges) - len(nodes) + components)
    return SkeletonGraph(nodes=tuple(nodes), edges=tuple(edges), components=components, loops=loops)
