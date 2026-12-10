"""Visualize eigenmodes and driven responses of a curve-shaped FEM potential."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.colors import LogNorm, Normalize, PowerNorm
import meshio
import numpy as np
from shapely.affinity import translate

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from random_shape import generate_random_shape_mesh  # noqa: E402
from experiment_config import (  # noqa: E402
    add_params_json_argument,
    parameter_output_path,
    parse_args_with_params,
    replay_output_path,
)
from chladni_eigenmodes.fem_utils import meshio_to_points_triangles  # noqa: E402
from spectral_reconstruction.stroke_utils import single_stroke_letter  # noqa: E402
from internal_potential.solver import (  # noqa: E402
    assemble_curve_potential,
    assemble_force,
    build_operators,
    interpolate_potentials,
    solve_gaussian_response,
    solve_harmonic_response,
    solve_modes,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--model", choices=("eigenmode", "single-frequency", "gaussian"), default="eigenmode",
                        help="Response model used to compute the internal potential field")
    parser.add_argument("--boundary-condition", choices=("dirichlet", "neumann"), default="dirichlet",
                        help="Homogeneous membrane boundary condition")
    parser.add_argument("--letter", default="S", help="Initial single-stroke letter")
    parser.add_argument("--morph-to", help="Second letter for a fixed-mesh potential morph")
    parser.add_argument("--morph-frames", type=int, default=24, help="Number of frames for a letter morph")
    parser.add_argument("--interpolation", choices=("smoothstep", "linear"), default="smoothstep",
                        help="Interpolation profile between source and target letters")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the FEM domain")
    parser.add_argument("--mesh-size", type=float, default=0.045, help="Gmsh characteristic mesh size")
    parser.add_argument("--n-modes", type=int, default=8, help="Number of FEM eigenmodes to retain")
    parser.add_argument("--mode-index", type=int, default=1, help="Eigenmode index used by the eigenmode model")
    parser.add_argument("--potential-profile", choices=("outline_gaussian", "filled_plateau"), default="outline_gaussian",
                        help="Letter potential profile")
    parser.add_argument("--kappa", type=float, default=80.0, help="Letter-potential stiffness")
    parser.add_argument("--sigma", type=float, default=0.08, help="Letter-potential width")
    parser.add_argument("--omega", type=float, default=8.0, help="Driving angular frequency")
    parser.add_argument("--bandwidth", type=float, default=1.0, help="Gaussian response bandwidth")
    parser.add_argument("--frequency-samples", type=int, default=25, help="Frequency samples for Gaussian response")
    parser.add_argument("--frequency-span", type=float, default=4.0, help="Frequency span around the drive")
    parser.add_argument("--wave-speed", type=float, default=1.0, help="Membrane wave speed")
    parser.add_argument("--gamma", type=float, default=0.02, help="Mass-proportional damping")
    parser.add_argument("--force-amplitude", type=float, default=1.0, help="Driving-force amplitude")
    parser.add_argument("--force-x", type=float, default=0.0, help="Driving-force x coordinate")
    parser.add_argument("--force-y", type=float, default=0.0, help="Driving-force y coordinate")
    parser.add_argument("--force-profile", choices=("point", "gaussian", "uniform"), default="point",
                        help="Spatial profile of the driving force")
    parser.add_argument("--force-sigma", type=float, default=0.1, help="Gaussian driving-force width")
    parser.add_argument("--force-normalization", choices=("none", "integral", "l2"), default="none",
                        help="Normalization applied to the driving force")
    parser.add_argument("--output-dir", type=Path, default=Path("internal_potential/output"), help="Output directory")
    parser.add_argument("--output", "--output-file", dest="output_file", type=Path, default=None,
                        help="Output image/movie path; inferred from --json-params when omitted")
    parser.add_argument("--fps", type=int, default=12, help="Frame rate for morph movies")
    parser.add_argument("--dpi", type=int, default=140, help="Output image/movie resolution")
    parser.add_argument("--show-curve", action=argparse.BooleanOptionalAction, default=False, help="Draw the target letter curve")
    parser.add_argument("--show-nodal-lines", action=argparse.BooleanOptionalAction, default=True, help="Draw zero/nodal lines")
    parser.add_argument("--color-scale", choices=("linear", "log", "gamma"), default="linear", help="Field color scaling")
    parser.add_argument("--color-gamma", type=float, default=0.5, help="Exponent for gamma color scaling")
    add_params_json_argument(parser)
    return parser


def _curve_in_domain(letter: str):
    return translate(single_stroke_letter(letter, scale=1.0), xoff=0.0, yoff=0.0)


def _plot_field(
    axis, triangulation, field, title, curve, show_curve, show_nodal_lines,
    signed, color_limit, color_scale, color_gamma,
):
    field = np.asarray(field, dtype=float)
    limit = max(float(color_limit), np.finfo(float).eps)
    if signed:
        image = axis.tripcolor(
            triangulation, field, cmap="RdBu_r", norm=Normalize(-limit, limit), shading="flat"
        )
        if show_nodal_lines:
            axis.tricontour(triangulation, field, levels=[0.0], colors="black", linewidths=0.7)
    else:
        if color_scale == "log":
            norm = LogNorm(max(limit * 1e-6, np.finfo(float).eps), limit)
        elif color_scale == "gamma":
            norm = PowerNorm(color_gamma, 0.0, limit)
        else:
            norm = Normalize(0.0, limit)
        image = axis.tripcolor(
            triangulation, field, cmap="magma", norm=norm, shading="flat"
        )
    if show_curve:
        x, y = curve.xy
        axis.plot(x, y, color="gold", linewidth=1.2)
    axis.set_title(title)
    axis.set_aspect("equal")
    axis.set_axis_off()
    return image


def _validate(args):
    if args.n_modes < 1 or args.mode_index < 0 or args.mode_index >= args.n_modes:
        raise SystemExit("mode-index must be non-negative and smaller than n-modes")
    if args.morph_frames < 2 or args.kappa < 0 or args.sigma <= 0:
        raise SystemExit("morph-frames must be at least 2; kappa non-negative; sigma positive")
    if args.model == "gaussian" and args.frequency_samples < 2:
        raise SystemExit("frequency-samples must be at least 2")
    if args.color_gamma <= 0 or not np.isfinite(args.color_gamma):
        raise SystemExit("color-gamma must be finite and positive")


def _build_problem(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"internal_potential_{args.letter}_seed{args.seed}"
    mesh_path = args.output_dir / f"{stem}_domain.msh"
    generate_random_shape_mesh(
        mesh_path, outer_r_mean=1.55, outer_n_harmonics=7, outer_noise_strength=0.18,
        with_hole=False, mesh_char_length=args.mesh_size, seed=args.seed,
    )
    points, triangles = meshio_to_points_triangles(meshio.read(mesh_path))
    operators = build_operators(points, triangles, boundary_condition=args.boundary_condition)
    curve_a = _curve_in_domain(args.letter)
    potential_a = assemble_curve_potential(operators, curve_a, args.kappa, args.sigma, args.potential_profile)
    if args.morph_to:
        curve_b = _curve_in_domain(args.morph_to)
        potential_b = assemble_curve_potential(operators, curve_b, args.kappa, args.sigma, args.potential_profile)
    else:
        curve_b, potential_b = curve_a, potential_a
    return points, triangles, operators, curve_a, curve_b, potential_a, potential_b


def _potential_frames(args, potential_a, potential_b):
    if not args.morph_to:
        yield 0.0, potential_a
        return
    for frame in range(args.morph_frames):
        alpha = frame / (args.morph_frames - 1)
        yield alpha, interpolate_potentials(potential_a, potential_b, alpha, args.interpolation)


def _response_frame(args, operators, potential, force):
    if args.model == "eigenmode":
        values, vectors = solve_modes(operators, potential, args.n_modes)
        return vectors[args.mode_index], f"mode {args.mode_index}, λ={values[args.mode_index]:.4g}", True
    if args.model == "single-frequency":
        response = solve_harmonic_response(
            operators, potential, force, args.omega, args.wave_speed, args.gamma
        )
        return np.abs(response), f"ω={args.omega:g}", False
    response, _ = solve_gaussian_response(
        operators, potential, force, args.omega, args.bandwidth,
        args.frequency_samples, args.wave_speed, args.gamma, args.frequency_span,
    )
    return response, f"ω₀={args.omega:g}, Δω={args.bandwidth:g}", False


def _timestamp() -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%d_%H-%M-%S"), now.isoformat()


def _write_run_parameters(args, run_id: str, started_at: str, output_path: Path) -> Path | None:
    parameters = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    parameters.update(
        {
            "run_id": run_id,
            "started_at": started_at,
            "output_file": str(output_path),
        }
    )
    parameter_path = parameter_output_path(
        args.params_json, output_path.with_name(f"{output_path.stem}_params.json")
    )
    if parameter_path is None:
        return None
    parameter_path.write_text(json.dumps(parameters, indent=2, sort_keys=True) + "\n")
    return parameter_path


def main() -> None:
    args = parse_args_with_params(_parser())
    _validate(args)
    run_id, started_at = _timestamp()
    points, triangles, operators, curve_a, curve_b, potential_a, potential_b = _build_problem(args)
    triangulation = mtri.Triangulation(points[:, 0], points[:, 1], triangles)
    force = assemble_force(
        operators, args.force_profile, args.force_x, args.force_y, args.force_sigma,
        args.force_amplitude, args.force_normalization,
    )
    frames = list(_potential_frames(args, potential_a, potential_b))
    fields = []
    labels = []
    previous = None
    signed = args.model == "eigenmode"
    for alpha, potential in frames:
        field, label, _ = _response_frame(args, operators, potential, force)
        if signed and previous is not None:
            overlap = previous @ (operators.mass @ field)
            if overlap < 0:
                field = -field
        previous = field
        curve = curve_a if not args.morph_to or alpha < 0.5 else curve_b
        fields.append(field)
        labels.append(label)

    color_limit = max(
        float(np.percentile(np.abs(np.asarray(fields)), 99.5)), np.finfo(float).eps
    )

    prefix = f"internal_potential_{args.model}_{args.potential_profile}_{args.boundary_condition}_{args.force_profile}_"
    if not args.morph_to:
        path = (
            args.output_file
            or replay_output_path(args.params_json, ".png")
            or args.output_dir / f"{run_id}_{prefix}static_{args.letter}.png"
        )
        figure, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
        _plot_field(
            axis, triangulation, fields[0], labels[0], curve_a, args.show_curve,
            args.show_nodal_lines, signed, color_limit, args.color_scale, args.color_gamma
        )
        figure.savefig(path, dpi=args.dpi)
        plt.close(figure)
        parameter_path = _write_run_parameters(args, run_id, started_at, path)
        print(f"Saved {path}")
        if parameter_path is not None:
            print(f"Saved {parameter_path}")
        return

    path = (
        args.output_file
        or replay_output_path(args.params_json, ".mp4")
        or args.output_dir / f"{run_id}_{prefix}morph_{args.letter}_to_{args.morph_to}.mp4"
    )
    figure, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)

    def draw(frame: int) -> None:
        axis.clear()
        alpha = frame / (len(fields) - 1)
        curve = curve_a if alpha < 0.5 else curve_b
        _plot_field(
            axis, triangulation, fields[frame], labels[frame], curve, args.show_curve,
            args.show_nodal_lines, signed, color_limit, args.color_scale, args.color_gamma
        )

    animation = FuncAnimation(figure, draw, frames=len(fields), blit=False)
    animation.save(path, writer=FFMpegWriter(fps=args.fps), dpi=args.dpi)
    plt.close(figure)
    parameter_path = _write_run_parameters(args, run_id, started_at, path)
    print(f"Saved {path}")
    if parameter_path is not None:
        print(f"Saved {parameter_path}")


if __name__ == "__main__":
    main()
