"""Command-line interface for glyph-skeleton."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .outlines import rings_from_font
from .similarity import compare_skeletons, extract_skeleton

app = typer.Typer(
    name="glyph-skeleton",
    help="Extract medial skeletons, planar topology graphs, and similarity scores from font glyphs.",
    no_args_is_help=True,
)


def _parse_variation(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    out: dict[str, float] = {}
    for item in raw.split(","):
        key, _, val = item.partition("=")
        if not key or not val:
            raise typer.BadParameter(f"Expected axis=value pair, got {item!r}")
        out[key.strip()] = float(val.strip())
    return out


@app.command()
def extract(
    font: Annotated[Path, typer.Argument(help="Path to a font file (.ttf, .otf, .ttc, .woff2).")],
    char: Annotated[str, typer.Argument(help="Single character to extract.")],
    side: Annotated[int, typer.Option(help="Rasterization grid size.")] = 128,
    prune: Annotated[int, typer.Option(help="Max terminal spur length in pixels to prune (0 disables).")] = 6,
    merge_radius: Annotated[float, typer.Option(help="Normalized radius to merge nearby junctions.")] = 0.04,
    keep_aspect: Annotated[bool, typer.Option(help="Preserve aspect ratio instead of filling [0, 1]^2.")] = False,
    font_number: Annotated[int, typer.Option(help="Face index inside a TTC/OTC collection.")] = 0,
    variation: Annotated[str | None, typer.Option(help="Variable font axes, e.g. 'wght=400'.")] = None,
    svg: Annotated[Path | None, typer.Option(help="Write an SVG visualization of the skeleton graph.")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print full graph JSON.")] = False,
) -> None:
    """Extract a glyph's medial skeleton and planar topology graph."""
    rings = rings_from_font(font, char, font_number=font_number, variation=_parse_variation(variation))
    skel = extract_skeleton(rings, side=side, keep_aspect=keep_aspect, prune=prune, merge_radius=merge_radius)
    if svg is not None:
        svg.write_text(skel.graph.to_svg(), encoding="utf-8")
    if json_out:
        typer.echo(json.dumps(skel.graph.to_dict(), ensure_ascii=False, indent=2))
    else:
        s = skel.graph.summary()
        typer.echo(
            f"{char} (U+{ord(char):04X}): points={len(skel.points)} "
            f"nodes={s['nodes']} edges={s['edges']} "
            f"endpoints={s['endpoints']} junctions={s['junctions']} "
            f"components={s['components']} loops={s['loops']}"
        )


@app.command()
def compare(
    font: Annotated[Path, typer.Argument(help="Path to the font file for char_a (and char_b if --font-b omitted).")],
    char_a: Annotated[str, typer.Argument(help="First character.")],
    char_b: Annotated[str, typer.Argument(help="Second character.")],
    font_b: Annotated[Path | None, typer.Option(help="Optional second font file for char_b.")] = None,
    side: Annotated[int, typer.Option(help="Rasterization grid size.")] = 128,
    prune: Annotated[int, typer.Option(help="Max terminal spur length in pixels to prune.")] = 6,
    merge_radius: Annotated[float, typer.Option(help="Normalized radius to merge nearby junctions.")] = 0.04,
    keep_aspect: Annotated[bool, typer.Option(help="Preserve aspect ratio.")] = False,
    font_number: Annotated[int, typer.Option(help="Face index inside a TTC/OTC collection.")] = 0,
    variation: Annotated[str | None, typer.Option(help="Variable font axes, e.g. 'wght=400'.")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output.")] = False,
) -> None:
    """Compare two characters by skeleton Chamfer distance, filled IoU, and topology."""
    var = _parse_variation(variation)
    rings_a = rings_from_font(font, char_a, font_number=font_number, variation=var)
    rings_b = rings_from_font(font_b or font, char_b, font_number=font_number, variation=var)
    skel_a = extract_skeleton(rings_a, side=side, keep_aspect=keep_aspect, prune=prune, merge_radius=merge_radius)
    skel_b = extract_skeleton(rings_b, side=side, keep_aspect=keep_aspect, prune=prune, merge_radius=merge_radius)
    res = compare_skeletons(skel_a, skel_b)
    if json_out:
        typer.echo(json.dumps(res.to_dict(), ensure_ascii=False, indent=2))
    else:
        typer.echo(
            f"{char_a} vs {char_b}: sym_chamfer={res.symmetric_chamfer:.4f} "
            f"(a->b={res.directed_ab:.4f}, b->a={res.directed_ba:.4f}) "
            f"filled_iou={res.filled_iou:.4f} "
            f"topo_a={res.topo_a} topo_b={res.topo_b}"
        )


@app.command()
def screen(
    font: Annotated[Path, typer.Argument(help="Path to a font file.")],
    chars: Annotated[str, typer.Argument(help="String of characters to screen pairwise (e.g. '示礻土士王玉').")],
    threshold: Annotated[float, typer.Option(help="Max symmetric Chamfer distance to report.")] = 0.06,
    side: Annotated[int, typer.Option(help="Rasterization grid size.")] = 128,
    prune: Annotated[int, typer.Option(help="Max terminal spur length in pixels to prune.")] = 6,
    merge_radius: Annotated[float, typer.Option(help="Normalized radius to merge nearby junctions.")] = 0.04,
    keep_aspect: Annotated[bool, typer.Option(help="Preserve aspect ratio.")] = False,
    font_number: Annotated[int, typer.Option(help="Face index inside a TTC/OTC collection.")] = 0,
    variation: Annotated[str | None, typer.Option(help="Variable font axes, e.g. 'wght=400'.")] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Print JSON output.")] = False,
) -> None:
    """Batch-screen character pairs below a symmetric Chamfer distance threshold."""
    unique_chars = list(dict.fromkeys(chars))
    var = _parse_variation(variation)
    skels = {}
    for ch in unique_chars:
        rings = rings_from_font(font, ch, font_number=font_number, variation=var)
        skels[ch] = extract_skeleton(rings, side=side, keep_aspect=keep_aspect, prune=prune, merge_radius=merge_radius)

    matches: list[dict[str, object]] = []
    for i, ca in enumerate(unique_chars):
        for cb in unique_chars[i + 1 :]:
            res = compare_skeletons(skels[ca], skels[cb])
            if res.symmetric_chamfer <= threshold:
                matches.append({"a": ca, "b": cb, **res.to_dict()})

    matches.sort(key=lambda row: float(row["symmetric_chamfer"]))  # type: ignore[arg-type]
    if json_out:
        typer.echo(json.dumps(matches, ensure_ascii=False, indent=2))
    else:
        for row in matches:
            typer.echo(
                f"{row['a']} ~ {row['b']}  sym_chamfer={row['symmetric_chamfer']:.4f}  "
                f"filled_iou={row['filled_iou']:.4f}"
            )
