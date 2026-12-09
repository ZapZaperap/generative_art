"""Compare Dirichlet and homogeneous-Neumann Gaussian response fields."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import Normalize
import meshio
import numpy as np
from shapely.affinity import translate

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from chladni_eigenmodes.fem_utils import meshio_to_points_triangles  # noqa: E402
from internal_potential.solver import (  # noqa: E402
    assemble_curve_potential,
    assemble_force,
    build_operators,
    solve_gaussian_response,
)
from random_shape import generate_random_shape_mesh  # noqa: E402
from spectral_reconstruction.stroke_utils import single_stroke_letter  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--letter", default="S", help="Letter used for the comparison field")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the FEM domain")
    parser.add_argument("--mesh-size", type=float, default=0.05, help="Gmsh characteristic mesh size")
    parser.add_argument("--kappa", type=float, default=500.0, help="Letter-potential stiffness")
    parser.add_argument("--sigma", type=float, default=0.04, help="Letter-potential width")
    parser.add_argument("--potential-profile", choices=("outline_gaussian", "filled_plateau"), default="outline_gaussian",
                        help="Letter potential profile")
    parser.add_argument("--omega", type=float, default=8.0, help="Driving angular frequency")
    parser.add_argument("--bandwidth", type=float, default=1.0, help="Gaussian response bandwidth")
    parser.add_argument("--frequency-samples", type=int, default=25, help="Frequency samples for Gaussian response")
    parser.add_argument("--frequency-span", type=float, default=4.0, help="Frequency span around the drive")
    parser.add_argument("--gamma", type=float, default=0.02, help="Mass-proportional damping")
    parser.add_argument("--force-profile", choices=("point", "gaussian", "uniform"), default="point", help="Spatial driving-force profile")
    parser.add_argument("--force-x", type=float, default=0.0, help="Driving-force x coordinate")
    parser.add_argument("--force-y", type=float, default=0.0, help="Driving-force y coordinate")
    parser.add_argument("--force-sigma", type=float, default=0.1, help="Gaussian driving-force width")
    parser.add_argument("--force-amplitude", type=float, default=1.0, help="Driving-force amplitude")
    parser.add_argument("--force-normalization", choices=("none", "integral", "l2"), default="none", help="Driving-force normalization")
    parser.add_argument("--output-dir", type=Path, default=Path("internal_potential/output"), help="Output directory")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    mesh_path = args.output_dir / f"boundary_comparison_{args.letter}_seed{args.seed}_domain.msh"
    generate_random_shape_mesh(
        mesh_path, outer_r_mean=1.55, outer_n_harmonics=7,
        outer_noise_strength=0.18, with_hole=False,
        mesh_char_length=args.mesh_size, seed=args.seed,
    )
    points, triangles = meshio_to_points_triangles(meshio.read(mesh_path))
    curve = translate(single_stroke_letter(args.letter, scale=1.0), xoff=0.0, yoff=0.0)
    fields = []
    for boundary_condition in ("dirichlet", "neumann"):
        operators = build_operators(points, triangles, boundary_condition=boundary_condition)
        potential = assemble_curve_potential(operators, curve, args.kappa, args.sigma, args.potential_profile)
        force = assemble_force(
            operators, args.force_profile, args.force_x, args.force_y, args.force_sigma,
            args.force_amplitude, args.force_normalization,
        )
        amplitude, _ = solve_gaussian_response(
            operators, potential, force, args.omega, args.bandwidth,
            args.frequency_samples, 1.0, args.gamma, args.frequency_span,
        )
        fields.append(amplitude ** 2)

    limit = max(float(np.percentile(np.asarray(fields), 99.5)), np.finfo(float).eps)
    triangulation = mtri.Triangulation(points[:, 0], points[:, 1], triangles)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for axis, boundary_condition, field in zip(axes, ("dirichlet", "neumann"), fields):
        image = axis.tripcolor(
            triangulation, field, cmap="magma", norm=Normalize(0.0, limit), shading="flat"
        )
        axis.set_title(f"{boundary_condition.title()} boundary")
        axis.set_aspect("equal")
        axis.set_axis_off()
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    output = args.output_dir / f"{run_id}_boundary_comparison_{args.letter}.png"
    figure.savefig(output, dpi=140)
    plt.close(figure)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
