"""Simple single-stroke glyph paths for spectral experiments."""

from __future__ import annotations

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from shapely.geometry import LineString, MultiLineString
from shapely.geometry import Polygon
from shapely.ops import polygonize, unary_union


def _bezier(control_points: np.ndarray, samples: int) -> np.ndarray:
    points = np.asarray(control_points, dtype=float)
    t = np.linspace(0.0, 1.0, samples, endpoint=False)
    if len(points) == 4:
        values = (
            (1 - t[:, None]) ** 3 * points[0]
            + 3 * (1 - t[:, None]) ** 2 * t[:, None] * points[1]
            + 3 * (1 - t[:, None]) * t[:, None] ** 2 * points[2]
            + t[:, None] ** 3 * points[3]
        )
    else:
        raise ValueError("stroke Bezier segments must have four control points")
    return values


def single_stroke_letter(letter: str = "S", scale: float = 1.0, samples: int = 160) -> LineString:
    """Return a smooth, manually defined centerline for uppercase ``S`` or ``C``."""
    normalized_letter = letter.upper()
    if normalized_letter not in {"S", "C"}:
        raise ValueError("the single-stroke implementation supports only uppercase S and C")
    if scale <= 0 or samples < 8:
        raise ValueError("scale must be positive and samples must be at least 8")
    if normalized_letter == "S":
        segments = [
            np.array([[0.34, 0.50], [0.05, 0.68], [-0.42, 0.58], [-0.40, 0.20]]),
            np.array([[-0.40, 0.20], [-0.38, -0.08], [0.38, 0.08], [0.40, -0.24]]),
            np.array([[0.40, -0.24], [0.38, -0.55], [-0.10, -0.66], [-0.36, -0.48]]),
        ]
    else:
        segments = [
            np.array([[0.38, 0.48], [0.10, 0.68], [-0.32, 0.62], [-0.42, 0.28]]),
            np.array([[-0.42, 0.28], [-0.55, 0.04], [-0.55, -0.04], [-0.42, -0.28]]),
            np.array([[-0.42, -0.28], [-0.30, -0.62], [0.10, -0.68], [0.38, -0.48]]),
        ]
    points = np.vstack([_bezier(segment, samples // len(segments)) for segment in segments])
    points = points * float(scale)
    return LineString(points)


def sample_stroke(stroke: LineString, count: int) -> np.ndarray:
    """Sample a stroke approximately uniformly in arc length."""
    if count < 2 or stroke.length <= 0:
        raise ValueError("stroke sample count must be at least 2")
    return np.asarray(
        [stroke.interpolate(index * stroke.length / count).coords[0] for index in range(count)],
        dtype=float,
    )


def font_letter_outline(
    letter: str,
    font: str | None = None,
    height: float = 1.3,
) -> MultiLineString:
    """Return a centered Shapely outline for one uppercase font glyph.

    The result contains every closed contour, including counters in letters
    such as ``A`` and ``R``.  It is intended for distance-to-curve potentials,
    so contours are returned as lines rather than filled polygons.
    """
    if len(letter) != 1 or letter.isspace():
        raise ValueError("letter must be one non-whitespace character")
    if height <= 0:
        raise ValueError("height must be positive")
    properties = FontProperties(fname=font) if font else FontProperties(family="DejaVu Sans")
    path = TextPath((0.0, 0.0), letter.upper(), size=1.0, prop=properties)
    polygons = path.to_polygons()
    if not polygons:
        raise ValueError(f"font has no drawable outline for {letter!r}")
    contours = []
    for polygon in polygons:
        points = np.asarray(polygon, dtype=float)
        if len(points) < 2:
            continue
        points = np.vstack((points, points[0]))
        contours.append(LineString(points))
    if not contours:
        raise ValueError(f"font has no usable outline for {letter!r}")
    geometry = MultiLineString(contours)
    min_x, min_y, max_x, max_y = geometry.bounds
    actual_height = max_y - min_y
    if actual_height <= 0:
        raise ValueError(f"font outline for {letter!r} has zero height")
    scale = float(height) / actual_height
    from shapely.affinity import scale as affine_scale, translate

    geometry = affine_scale(geometry, xfact=scale, yfact=scale, origin=(0.0, 0.0))
    min_x, min_y, max_x, max_y = geometry.bounds
    return translate(
        geometry,
        xoff=-(min_x + max_x) / 2.0,
        yoff=-(min_y + max_y) / 2.0,
    )


def font_letter_region(
    letter: str,
    font: str | None = None,
    height: float = 1.3,
):
    """Return a centered filled Shapely region for one font glyph.

    Polygonized font contours are classified with the original Matplotlib
    glyph path, preserving counters, holes, and disconnected components.
    """
    if len(letter) != 1 or letter.isspace():
        raise ValueError("letter must be one non-whitespace character")
    if height <= 0:
        raise ValueError("height must be positive")
    properties = FontProperties(fname=font) if font else FontProperties(family="DejaVu Sans")
    path = TextPath((0.0, 0.0), letter.upper(), size=1.0, prop=properties)
    contours = []
    for polygon in path.to_polygons():
        points = np.asarray(polygon, dtype=float)
        if len(points) >= 3:
            contours.append(LineString(np.vstack((points, points[0]))))
    if not contours:
        raise ValueError(f"font has no usable outline for {letter!r}")
    linework = unary_union(contours)
    faces = list(polygonize(linework))
    contour_polygons = [Polygon(contour.coords) for contour in contours]
    region = unary_union([
        face for face in faces
        if sum(
            polygon.contains(face.representative_point())
            for polygon in contour_polygons
        ) % 2 == 1
    ])
    min_x, min_y, max_x, max_y = region.bounds
    scale = float(height) / (max_y - min_y)
    from shapely.affinity import scale as affine_scale, translate
    region = affine_scale(region, xfact=scale, yfact=scale, origin=(0.0, 0.0))
    min_x, min_y, max_x, max_y = region.bounds
    return translate(region, xoff=-(min_x + max_x) / 2.0, yoff=-(min_y + max_y) / 2.0)

