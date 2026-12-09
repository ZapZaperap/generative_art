"""Render an outline-Gaussian versus filled-plateau letter-potential diagnostic."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import erf
from shapely.geometry import Point

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from spectral_reconstruction.stroke_utils import font_letter_outline, font_letter_region  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--letter", default="S")
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--sigma", type=float, default=0.04)
    parser.add_argument("--resolution", type=int, default=240)
    parser.add_argument("--output", type=Path, default=Path("internal_potential/output/profile_comparison.png"))
    args = parser.parse_args()

    outline = font_letter_outline(args.letter)
    region = font_letter_region(args.letter)
    min_x, min_y, max_x, max_y = region.bounds
    x = np.linspace(min_x - 4 * args.sigma, max_x + 4 * args.sigma, args.resolution)
    y = np.linspace(min_y - 4 * args.sigma, max_y + 4 * args.sigma, args.resolution)
    xx, yy = np.meshgrid(x, y)
    points = [Point(float(px), float(py)) for px, py in zip(xx.ravel(), yy.ravel())]
    outline_values = np.asarray([
        args.kappa * np.exp(-0.5 * (outline.distance(point) / args.sigma) ** 2)
        for point in points
    ]).reshape(xx.shape)
    plateau_values = np.asarray([
        0.5 * args.kappa * (1.0 + erf((1 if region.covers(point) else -1)
                                      * region.boundary.distance(point)
                                      / (np.sqrt(2.0) * args.sigma)))
        for point in points
    ]).reshape(xx.shape)

    figure, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
    for contour in outline.geoms:
        axes[0].plot(*contour.xy, color="black")
    axes[0].set_title(f"{args.letter} outline")
    for axis, values, title in zip(
        axes[1:3], (outline_values, plateau_values), ("outline Gaussian", "filled plateau")
    ):
        axis.imshow(values, origin="lower", extent=(x.min(), x.max(), y.min(), y.max()), cmap="magma")
        axis.set_title(title)
    mid = len(y) // 2
    axes[3].plot(x, outline_values[mid], label="outline Gaussian")
    axes[3].plot(x, plateau_values[mid], label="filled plateau")
    axes[3].set_title("horizontal cross-section")
    axes[3].legend()
    for axis in axes:
        axis.set_aspect("equal")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=140)
    plt.close(figure)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
