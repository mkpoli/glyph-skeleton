# glyph-skeleton

Extract medial skeletons, planar topology graphs, and style-tolerant similarity scores from font glyphs and SVG paths.

## Method

1. **Outline flattening & box normalization.** Quadratic and cubic Bézier contours from a font glyph (`.ttf`, `.otf`, `.ttc`, `.woff2`, including variable fonts) or SVG path `d` string are flattened into closed polygon rings. Each glyph's ink bounding box is mapped independently to $[0, 1]^2$ (optionally preserving aspect ratio) and rasterized with even-odd fill at $S \times S$ ($S=128$, $2\times 2$ supersampling, threshold $0.5$).
2. **Zhang–Suen thinning & spur pruning.** Iterative two-subiteration Zhang–Suen thinning reduces the binary mask to a 1-pixel medial skeleton. Terminal branches terminating at a junction that are shorter than `prune` pixels are removed to suppress serif and brush-terminal spurs while preserving isolated short strokes.
3. **Planar skeleton graph.** After staircase cleanup, connected junction pixels and nearby junctions within `merge_radius` (default `0.04` in normalized coordinates) are merged so that split 8-connected X-crossings collapse back into a single degree-4 node. The resulting graph records endpoints, junctions, connected components, and loops ($\beta_1 = |E| - |V| + C$).
4. **Detail-free similarity.** Two skeletons $P_A, P_B \subset [0, 1]^2$ are compared as unlabeled point clouds via directed and symmetric Chamfer distance:

$$d_{\rightarrow}(A, B) = \frac{1}{|P_A|} \sum_{p \in P_A} \min_{q \in P_B} \|p - q\|_2, \qquad d_{\leftrightarrow}(A, B) = \frac{1}{2}\big(d_{\rightarrow}(A, B) + d_{\rightarrow}(B, A)\big)$$

Paired with filled $1 - \mathrm{IoU}$, this compares structural shape without requiring stroke segmentation or crossing disambiguation.

## Install

```bash
uv sync
```

## CLI

```bash
# Extract skeleton summary and SVG visualization
uv run glyph-skeleton extract Font.ttf 十 --svg ten.svg

# Compare two characters (optionally across two fonts or variable font instances)
uv run glyph-skeleton compare Font.ttf 土 士 --variation wght=400

# Screen a set of characters for structurally close pairs
uv run glyph-skeleton screen Font.ttf 示礻土士王玉 --threshold 0.08
```

## Python API

```python
from glyph_skeleton import compare_glyphs, extract_skeleton, rings_from_font

rings = rings_from_font("Font.ttf", "十")
skel = extract_skeleton(rings, side=128, prune=6, merge_radius=0.04)
print(skel.graph.summary())

res = compare_glyphs("Font.ttf", "土", "士")
print(res.symmetric_chamfer, res.filled_iou)
```

## License

MIT
