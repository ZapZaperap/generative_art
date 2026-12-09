"""Reusable conversion of font glyphs into filled Shapely geometry."""

from __future__ import annotations

import os

import numpy as np
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from shapely.geometry import Polygon
from shapely.ops import unary_union


def resolve_font(font: str | None = None) -> FontProperties:
    """Return Matplotlib font properties for a family name or font file."""
    if font is None:
        return FontProperties(fname=findfont(FontProperties(family="DejaVu Sans Mono")))
    if os.path.isfile(font):
        return FontProperties(fname=font)
    return FontProperties(family=font)


def text_to_shapely(
    text: str,
    font: str | None = None,
    size: float = 1.0,
    x_scale: float = 1.0,
    underline: bool = False,
    underline_height: float = 0.05,
    underline_margin: float = 0.02,
) -> Polygon:
    """Convert text into filled Shapely geometry, preserving glyph holes."""
    if not text:
        raise ValueError("text must not be empty")
    if size <= 0 or x_scale <= 0:
        raise ValueError("size and x_scale must be positive")
    prop = resolve_font(font)
    prop.set_weight("bold")
    contours: list[np.ndarray] = []
    current_x = 0.0
    for char in text:
        char_path = TextPath((0, 0), char or "A", size=1.0, prop=prop)
        width = float(char_path.get_extents().width)
        if char != " ":
            transform = Affine2D().translate(current_x, 0).scale(size, size)
            contours.extend(np.asarray(poly, dtype=float) for poly in char_path.transformed(transform).to_polygons())
        current_x += width * x_scale * size
    if not contours:
        raise ValueError(f"No contours could be generated for text: {text!r}")

    rings: list[dict[str, object]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        coords = np.asarray(contour, dtype=float)
        if not np.allclose(coords[0], coords[-1]):
            coords = np.vstack((coords, coords[0]))
        ring = Polygon(coords)
        if ring.is_valid and ring.area > 1e-8:
            rings.append({"coords": coords, "poly": ring, "area": ring.area})
    if not rings:
        raise ValueError("No valid polygon rings were extracted from the text path")

    parents: list[int | None] = [None] * len(rings)
    for index, ring in enumerate(rings):
        containing = [
            (float(other["area"]), other_index)
            for other_index, other in enumerate(rings)
            if other_index != index and other["poly"].covers(ring["poly"])
        ]
        if containing:
            parents[index] = min(containing)[1]

    holes: dict[int, list[list[tuple[float, float]]]] = {i: [] for i in range(len(rings))}
    exteriors: list[int] = []
    for index, ring in enumerate(rings):
        if parents[index] is None:
            exteriors.append(index)
        else:
            coordinates = np.asarray(ring["coords"][:-1], dtype=float)
            holes[parents[index]].append([tuple(point) for point in coordinates])

    polygons = []
    for index in exteriors:
        polygon = Polygon(np.asarray(rings[index]["coords"]), holes=holes[index])
        if polygon.is_valid and polygon.area > 0:
            polygons.append(polygon)
    if not polygons:
        raise ValueError("Could not assemble valid text polygons")
    shape = unary_union(polygons)
    if underline:
        min_x, min_y, max_x, _ = shape.bounds
        shape = unary_union((shape, Polygon([
            (min_x, min_y - underline_height),
            (max_x, min_y - underline_height),
            (max_x, min_y + underline_margin),
            (min_x, min_y + underline_margin),
            (min_x, min_y - underline_height),
        ])))
    shape = shape.buffer(0.0)
    if shape.is_empty:
        raise ValueError("The generated shape is empty")
    return shape


__all__ = ["resolve_font", "text_to_shapely"]
