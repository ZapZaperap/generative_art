"""Generate a reusable vibration field that morphs through a text string."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
import time

import meshio
import matplotlib.pyplot as plt
from matplotlib import colors as mpl_colors
import matplotlib.tri as mtri
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from chladni_eigenmodes.fem_utils import meshio_to_points_triangles  # noqa: E402
from experiment_config import (  # noqa: E402
    add_params_json_argument,
    parameter_output_path,
    parse_args_with_params,
    replay_output_path,
)
from internal_potential.solver import (  # noqa: E402
    assemble_curve_potential,
    assemble_force,
    build_operators,
    evaluate_potential_values,
    interpolate_potentials,
    solve_gaussian_response,
)
from random_shape import generate_circle_mesh, generate_random_shape_mesh  # noqa: E402
from spectral_reconstruction.stroke_utils import font_letter_outline, font_letter_region  # noqa: E402
from vibration_fields.storage import VibrationFieldWriter  # noqa: E402
from vibration_fields.timeline import build_text_timeline  # noqa: E402
from vibration_fields.normalization import normalize_intensity  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--text", default="GENERATIVE ART", help="Letters to visit in order; whitespace is ignored")
    parser.add_argument("--hold-duration", type=float, default=4.0, help="Time spent holding each letter")
    parser.add_argument("--morph-duration", type=float, default=4.0, help="Time spent morphing between adjacent letters")
    parser.add_argument("--start-at-first", action=argparse.BooleanOptionalAction, default=True,
                        help="Begin at the first letter instead of morphing in from an empty field")
    parser.add_argument("--initial-duration", type=float, default=4.0,
                        help="Duration of the empty-to-first-letter stage when enabled")
    parser.add_argument("--morph-interpolation", choices=("linear", "smoothstep", "sigmoid"), default="smoothstep",
                        help="Weighting curve used during each letter morph")
    parser.add_argument("--font", type=Path, default=None, help="Font file used for glyph outlines")
    parser.add_argument("--boundary-condition", choices=("dirichlet", "neumann"), default="dirichlet",
                        help="Homogeneous membrane boundary condition")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the FEM domain")
    parser.add_argument("--mesh-size", type=float, default=0.05, help="Gmsh characteristic mesh size")
    parser.add_argument("--domain-shape", choices=("random", "circle"), default="random",
                        help="FEM domain shape")
    parser.add_argument("--circle-radius", type=float, default=1.55,
                        help="Radius of the circular FEM domain")
    parser.add_argument("--potential-profile", choices=("outline_gaussian", "filled_plateau"), default="outline_gaussian",
                        help="Letter potential profile")
    parser.add_argument("--kappa", type=float, default=500.0, help="Letter-potential stiffness")
    parser.add_argument("--initial-kappa", type=float, default=0.0, help="Initial potential stiffness")
    parser.add_argument("--sigma", type=float, default=0.04, help="Letter-potential width")
    parser.add_argument("--omega", type=float, default=8.0, help="Driving angular frequency")
    parser.add_argument("--bandwidth", type=float, default=1.0, help="Gaussian response bandwidth")
    parser.add_argument("--frequency-samples", type=int, default=25, help="Frequency samples for Gaussian response")
    parser.add_argument("--frequency-span", type=float, default=4.0, help="Frequency span around the drive")
    parser.add_argument("--wave-speed", type=float, default=1.0, help="Membrane wave speed")
    parser.add_argument("--gamma", type=float, default=0.02, help="Mass-proportional damping")
    parser.add_argument("--force-amplitude", type=float, default=1.0, help="Driving-force amplitude")
    parser.add_argument("--force-x", type=float, default=0.0, help="Driving-force x coordinate")
    parser.add_argument("--force-y", type=float, default=0.0, help="Driving-force y coordinate")
    parser.add_argument("--force-profile", choices=("point", "gaussian", "uniform"), default="point", help="Spatial driving-force profile")
    parser.add_argument("--force-sigma", type=float, default=0.1, help="Gaussian driving-force width")
    parser.add_argument("--force-normalization", choices=("none", "integral", "l2"), default="none", help="Driving-force normalization")
    parser.add_argument("--field-normalization", choices=("none", "max", "integral"), default="none",
                        help="Per-frame normalization of the generated vibration intensity")
    parser.add_argument("--plot-letter-responses", action=argparse.BooleanOptionalAction, default=True,
                        help="Write a diagnostic image with one response and potential pair per letter")
    parser.add_argument("--plot-color-scale", choices=("linear", "log"), default="linear",
                        help="Color scale for the diagnostic letter plots")
    parser.add_argument("--plot-output", type=Path, default=None,
                        help="Diagnostic image path; defaults beside the HDF5 output")
    parser.add_argument("--sample-interval", type=float, default=0.1, help="Time between stored field frames")
    parser.add_argument("--output", type=Path, default=None, help="HDF5 output path; generated automatically when omitted")
    parser.add_argument("--output-dir", type=Path, default=Path("vibration_fields/output"), help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Print progress and timing information")
    add_params_json_argument(parser)
    return parser


def _slug(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return value or "text"


def _plot_normalization(values: np.ndarray, scale: str):
    maximum = max(float(np.max(values)), np.finfo(float).eps)
    if scale == "log":
        return mpl_colors.LogNorm(vmin=max(maximum * 1e-6, np.finfo(float).tiny), vmax=maximum)
    return mpl_colors.Normalize(vmin=0.0, vmax=maximum)


def _plot_letter_diagnostics(
    args: argparse.Namespace,
    points: np.ndarray,
    triangles: np.ndarray,
    operators,
    letters: list[str],
    geometries: dict[str, object],
    potentials: dict[str, object],
    force: np.ndarray,
    output: Path,
) -> Path:
    """Save one response/potential panel pair for every unique letter."""
    response_values = {}
    potential_values = {}
    for letter in letters:
        amplitude, _ = solve_gaussian_response(
            operators, potentials[letter], force, args.omega, args.bandwidth,
            args.frequency_samples, args.wave_speed, args.gamma, args.frequency_span,
        )
        response_values[letter] = normalize_intensity(
            amplitude ** 2, operators.mass, args.field_normalization
        )
        potential_values[letter] = evaluate_potential_values(
            points, geometries[letter], args.kappa, args.sigma, args.potential_profile
        )

    triangulation = mtri.Triangulation(points[:, 0], points[:, 1], triangles)
    figure, axes = plt.subplots(
        2, len(letters), figsize=(5.2 * len(letters), 9.0),
        squeeze=False, constrained_layout=True,
    )
    color_map = plt.get_cmap("magma")
    for column, letter in enumerate(letters):
        outline = font_letter_outline(letter, font=str(args.font) if args.font else None)
        for row, values, title in (
            (0, response_values[letter], f"{letter}: response"),
            (1, potential_values[letter], f"{letter}: internal potential"),
        ):
            axis = axes[row, column]
            image = axis.tripcolor(
                triangulation, values, cmap=color_map,
                norm=_plot_normalization(values, args.plot_color_scale), shading="flat",
            )
            for contour in outline.geoms:
                axis.plot(*contour.xy, color="cyan", linewidth=1.0)
            axis.set_title(title)
            axis.set_aspect("equal")
            axis.set_axis_off()
            figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(
        f"Letter diagnostics: {args.potential_profile}, {args.plot_color_scale} scale",
        fontsize=14,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    # Replace an existing diagnostic explicitly.  This keeps reruns from
    # leaving a stale plot when the output path is supplied by a params file.
    output.unlink(missing_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)
    return output


def generate_text_field(args: argparse.Namespace) -> Path:
    letters = [character for character in args.text.upper() if not character.isspace()]
    if not letters:
        raise ValueError("--text must contain at least one non-whitespace character")
    if any(not character.isalpha() or not character.isascii() for character in letters):
        raise ValueError("--text currently supports ASCII alphabetic letters and whitespace")
    started = time.perf_counter()

    def report(message: str) -> None:
        if args.verbose:
            print(f"[text-field +{time.perf_counter() - started:8.1f}s] {message}", flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    output = args.output or replay_output_path(args.params_json, ".h5") or args.output_dir / (
        f"{run_id}_vibration_field_{_slug(''.join(letters))}_"
        f"{args.potential_profile}_{args.boundary_condition}.h5"
    )
    mesh_suffix = "domain" if args.domain_shape == "random" else "circle"
    mesh_path = args.output_dir / f"vibration_field_{_slug(''.join(letters))}_seed{args.seed}_{args.boundary_condition}_{mesh_suffix}.msh"
    report(f"generating FEM mesh: {mesh_path}")
    step_started = time.perf_counter()
    if args.domain_shape == "circle":
        generate_circle_mesh(mesh_path, radius=args.circle_radius, mesh_char_length=args.mesh_size)
    else:
        generate_random_shape_mesh(
            mesh_path, outer_r_mean=1.55, outer_n_harmonics=7, outer_noise_strength=0.18,
            with_hole=False, mesh_char_length=args.mesh_size, seed=args.seed,
        )
    points, triangles = meshio_to_points_triangles(meshio.read(mesh_path))
    operators = build_operators(points, triangles, boundary_condition=args.boundary_condition)
    report(f"mesh and FEM operators ready in {time.perf_counter() - step_started:.1f}s ({len(points)} vertices, {len(triangles)} triangles)")

    unique_letters = list(dict.fromkeys(letters))
    if args.kappa == 0.0 and args.initial_kappa != 0.0:
        raise ValueError("--initial-kappa must be zero when --kappa is zero")
    report(f"assembling {len(unique_letters)} unique glyph potentials for {''.join(letters)!r}")
    step_started = time.perf_counter()
    geometries = {
        letter: (font_letter_region if args.potential_profile == "filled_plateau" else font_letter_outline)(
            letter, font=str(args.font) if args.font else None
        )
        for letter in unique_letters
    }
    potentials = {
        letter: assemble_curve_potential(
            operators, geometries[letter], args.kappa, args.sigma, args.potential_profile
        )
        for letter in unique_letters
    }
    force = assemble_force(
        operators, args.force_profile, args.force_x, args.force_y, args.force_sigma,
        args.force_amplitude, args.force_normalization,
    )
    zero_potential = potentials[letters[0]] * 0.0
    if args.initial_kappa != 0.0:
        zero_potential = potentials[letters[0]] * (args.initial_kappa / args.kappa)
    report(f"potentials and force ready in {time.perf_counter() - step_started:.1f}s")

    timeline = build_text_timeline(
        len(letters), args.hold_duration, args.morph_duration, args.sample_interval,
        args.start_at_first, args.initial_duration,
    )
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata.update({
        "letters": "".join(letters),
        "ignored_whitespace": args.text != "".join(letters),
        "mesh_file": str(mesh_path),
        "output_file": str(output),
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    with VibrationFieldWriter(output, points, triangles, timeline.times, timeline.morph_parameter, timeline.stages, metadata) as writer:
        total_frames = len(timeline.morph_parameter)
        report(f"computing {total_frames} vibration frames")
        progress_is_tty = sys.stdout.isatty()
        field_started = time.perf_counter()
        intensity_cache = {}
        for index, parameter in enumerate(timeline.morph_parameter):
            parameter = float(parameter)
            if parameter not in intensity_cache:
                if parameter < 0.0:
                    potential = interpolate_potentials(zero_potential, potentials[letters[0]], parameter + 1.0, args.morph_interpolation)
                elif parameter >= len(letters) - 1:
                    potential = potentials[letters[-1]]
                else:
                    lower = int(np.floor(parameter))
                    potential = interpolate_potentials(
                        potentials[letters[lower]], potentials[letters[lower + 1]],
                        parameter - lower, args.morph_interpolation,
                    )
                amplitude, _ = solve_gaussian_response(
                    operators, potential, force, args.omega, args.bandwidth,
                    args.frequency_samples, args.wave_speed, args.gamma, args.frequency_span,
                )
                intensity_cache[parameter] = normalize_intensity(
                    amplitude ** 2, operators.mass, args.field_normalization
                )
            writer.write_frame(index, intensity_cache[parameter])
            if args.verbose and progress_is_tty:
                elapsed = time.perf_counter() - field_started
                average = elapsed / (index + 1)
                message = f"[text-field +{time.perf_counter() - started:8.1f}s] frame {index + 1}/{total_frames}; ETA {average * (total_frames - index - 1):.1f}s"
                sys.stdout.write(f"\r\033[2K{message}")
                sys.stdout.flush()
        if args.verbose and progress_is_tty:
            print(flush=True)
    parameter_path = parameter_output_path(
        args.params_json, output.with_name(f"{output.stem}_params.json")
    )
    if parameter_path is not None:
        parameter_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    if args.plot_letter_responses:
        plot_output = (
            args.plot_output
            or replay_output_path(args.params_json, "_letter_diagnostics.png")
            or output.with_name(f"{output.stem}_letter_diagnostics.png")
        )
        _plot_letter_diagnostics(
            args, points, triangles, operators, unique_letters, geometries,
            potentials, force, plot_output,
        )
        report(f"saved letter diagnostics: {plot_output}")
    report(f"saved field: {output}")
    if parameter_path is not None:
        report(f"saved parameters: {parameter_path}")
    report(f"total field-generation time: {time.perf_counter() - started:.1f}s")
    if not args.verbose:
        print(f"Saved {output}")
        if parameter_path is not None:
            print(f"Saved {parameter_path}")
    return output


def main() -> None:
    generate_text_field(parse_args_with_params(_parser()))


if __name__ == "__main__":
    main()
