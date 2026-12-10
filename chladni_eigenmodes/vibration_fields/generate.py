"""Generate a reusable Gaussian-frequency vibration field."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import meshio
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from random_shape import generate_random_shape_mesh  # noqa: E402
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
    interpolate_potentials,
    solve_gaussian_response,
)
from spectral_reconstruction.stroke_utils import single_stroke_letter  # noqa: E402
from shapely.affinity import translate  # noqa: E402

from vibration_fields.storage import VibrationFieldWriter  # noqa: E402
from vibration_fields.timeline import build_timeline  # noqa: E402
from vibration_fields.normalization import normalize_intensity  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--letter-s", default="S", help="Starting letter for the field timeline")
    parser.add_argument("--letter-c", default="C", help="Ending letter for the field timeline")
    parser.add_argument("--boundary-condition", choices=("dirichlet", "neumann"), default="dirichlet",
                        help="Homogeneous membrane boundary condition")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the FEM domain")
    parser.add_argument("--mesh-size", type=float, default=0.05, help="Gmsh characteristic mesh size")
    parser.add_argument("--potential-profile", choices=("outline_gaussian", "filled_plateau"), default="outline_gaussian",
                        help="Letter potential profile")
    parser.add_argument("--kappa", type=float, default=500.0, help="Letter-potential stiffness")
    parser.add_argument("--initial-kappa", type=float, default=0.0, help="Initial potential stiffness before the letter is applied")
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
    parser.add_argument("--morph-duration", type=float, default=4.0, help="Duration of the S-to-C morph")
    parser.add_argument("--hold-s-duration", type=float, default=4.0, help="Initial duration holding the starting letter")
    parser.add_argument("--morph-sc-duration", type=float, default=4.0, help="Duration of the S-to-C transition")
    parser.add_argument("--hold-c-duration", type=float, default=4.0, help="Final duration holding the ending letter")
    parser.add_argument("--start-at-s", action="store_true", help="Start immediately at S instead of morphing from the initial state")
    parser.add_argument("--morph-interpolation", choices=("linear", "smoothstep", "sigmoid"), default="smoothstep",
                        help="Weighting curve used during potential morphs")
    parser.add_argument("--sample-interval", type=float, default=0.1, help="Time between stored field frames")
    parser.add_argument("--output", type=Path, default=None, help="HDF5 output path; generated automatically when omitted")
    parser.add_argument("--output-dir", type=Path, default=Path("vibration_fields/output"), help="Output directory")
    parser.add_argument("--verbose", action="store_true",
                        help="Print progress and timing information")
    add_params_json_argument(parser)
    return parser


def _curve(letter: str):
    return translate(single_stroke_letter(letter), xoff=0.0, yoff=0.0)


def _potential_for_parameter(initial, potential_s, potential_c, parameter: float, interpolation: str):
    if parameter <= 1.0:
        return interpolate_potentials(initial, potential_s, parameter, interpolation)
    return interpolate_potentials(potential_s, potential_c, parameter - 1.0, interpolation)


def generate_field(args: argparse.Namespace) -> Path:
    verbose = bool(getattr(args, "verbose", False))
    started = time.perf_counter()

    def report(message: str) -> None:
        if verbose:
            elapsed = time.perf_counter() - started
            print(f"[vibration-field +{elapsed:8.1f}s] {message}", flush=True)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    output = args.output or replay_output_path(args.params_json, ".h5") or output_dir / (
        f"{run_id}_vibration_field_{args.letter_s}_to_{args.letter_c}_"
        f"{getattr(args, 'potential_profile', 'outline_gaussian')}_"
        f"{getattr(args, 'boundary_condition', 'dirichlet')}.h5"
    )
    mesh_path = output_dir / (
        f"vibration_field_{args.letter_s}_seed{args.seed}_"
        f"{getattr(args, 'boundary_condition', 'dirichlet')}_domain.msh"
    )
    report(f"generating FEM mesh: {mesh_path}")
    step_started = time.perf_counter()
    generate_random_shape_mesh(
        mesh_path, outer_r_mean=1.55, outer_n_harmonics=7, outer_noise_strength=0.18,
        with_hole=False, mesh_char_length=args.mesh_size, seed=args.seed,
    )
    points, triangles = meshio_to_points_triangles(meshio.read(mesh_path))
    operators = build_operators(
        points, triangles, boundary_condition=getattr(args, "boundary_condition", "dirichlet")
    )
    report(f"mesh and FEM operators ready in {time.perf_counter() - step_started:.1f}s "
           f"({len(points)} vertices, {len(triangles)} triangles)")
    report(f"assembling {args.letter_s} and {args.letter_c} potential matrices")
    step_started = time.perf_counter()
    potential_s = assemble_curve_potential(operators, _curve(args.letter_s), args.kappa, args.sigma, args.potential_profile)
    potential_c = assemble_curve_potential(operators, _curve(args.letter_c), args.kappa, args.sigma, args.potential_profile)
    if args.kappa == 0:
        initial = potential_s * 0.0
    else:
        initial = potential_s * (args.initial_kappa / args.kappa)
    force = assemble_force(
        operators, args.force_profile, args.force_x, args.force_y, args.force_sigma,
        args.force_amplitude, args.force_normalization,
    )
    report(f"potential matrices ready in {time.perf_counter() - step_started:.1f}s")
    timeline = build_timeline(
        args.morph_duration, args.hold_s_duration, args.morph_sc_duration,
        args.hold_c_duration, args.sample_interval, args.start_at_s,
    )
    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    metadata.setdefault("boundary_condition", getattr(args, "boundary_condition", "dirichlet"))
    metadata.update({
        "mesh_file": str(mesh_path), "output_file": str(output),
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    with VibrationFieldWriter(
        output, points, triangles, timeline.times, timeline.morph_parameter,
        timeline.stages, metadata,
    ) as writer:
        field_started = time.perf_counter()
        total_frames = len(timeline.morph_parameter)
        report(f"computing {total_frames} vibration frames")
        progress_is_tty = sys.stdout.isatty()
        for index, parameter in enumerate(timeline.morph_parameter):
            frame_started = time.perf_counter()
            potential = _potential_for_parameter(
                initial, potential_s, potential_c, float(parameter), args.morph_interpolation
            )
            amplitude, _ = solve_gaussian_response(
                operators, potential, force, args.omega, args.bandwidth,
                args.frequency_samples, args.wave_speed, args.gamma, args.frequency_span,
            )
            writer.write_frame(
                index, normalize_intensity(amplitude ** 2, operators.mass, args.field_normalization)
            )
            if verbose and progress_is_tty:
                frame_elapsed = time.perf_counter() - frame_started
                field_elapsed = time.perf_counter() - field_started
                average = field_elapsed / (index + 1)
                remaining = average * (total_frames - index - 1)
                message = (
                    f"[vibration-field +{time.perf_counter() - started:8.1f}s] "
                    f"frame {index + 1}/{total_frames} done in {frame_elapsed:.1f}s; "
                    f"ETA {remaining:.1f}s"
                )
                sys.stdout.write(f"\r\033[2K{message}")
                sys.stdout.flush()
        if verbose and progress_is_tty:
            print(flush=True)
    parameter_path = parameter_output_path(
        args.params_json, output.with_name(f"{output.stem}_params.json")
    )
    if parameter_path is not None:
        parameter_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    report(f"saved field: {output}")
    if parameter_path is not None:
        report(f"saved parameters: {parameter_path}")
    report(f"total field-generation time: {time.perf_counter() - started:.1f}s")
    if not verbose:
        print(f"Saved {output}")
        if parameter_path is not None:
            print(f"Saved {parameter_path}")
    return output


def generate_static_field(args: argparse.Namespace, output: str | Path,
                          duration: float, verbose: bool = False) -> Path:
    """Generate one time-independent Gaussian-response field.

    The HDF5 file contains only two identical frames at ``t=0`` and
    ``t=duration``. This preserves the normal field-evaluator interface while
    avoiding repeated response solves for a field that cannot change.
    """
    if duration <= 0 or not np.isfinite(duration):
        raise ValueError("duration must be finite and positive")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    def report(message: str) -> None:
        if verbose:
            print(f"[static-field +{time.perf_counter() - started:8.1f}s] {message}", flush=True)

    mesh_path = output.with_name(f"{output.stem}_domain.msh")
    report(f"generating FEM mesh: {mesh_path}")
    step_started = time.perf_counter()
    generate_random_shape_mesh(
        mesh_path, outer_r_mean=1.55, outer_n_harmonics=7, outer_noise_strength=0.18,
        with_hole=False, mesh_char_length=args.mesh_size, seed=args.seed,
    )
    points, triangles = meshio_to_points_triangles(meshio.read(mesh_path))
    operators = build_operators(
        points, triangles, boundary_condition=getattr(args, "boundary_condition", "dirichlet")
    )
    report(f"mesh and FEM operators ready in {time.perf_counter() - step_started:.1f}s "
           f"({len(points)} vertices, {len(triangles)} triangles)")

    report("assembling the fixed letter potential")
    step_started = time.perf_counter()
    potential = assemble_curve_potential(
        operators, _curve(args.letter_s), args.kappa, args.sigma,
        getattr(args, "potential_profile", "outline_gaussian")
    )
    force = assemble_force(
        operators,
        getattr(args, "force_profile", "point"),
        getattr(args, "force_x", 0.0), getattr(args, "force_y", 0.0),
        getattr(args, "force_sigma", 0.1), getattr(args, "force_amplitude", 1.0),
        getattr(args, "force_normalization", "none"),
    )
    report(f"potential matrix ready in {time.perf_counter() - step_started:.1f}s")

    report(f"solving one {args.frequency_samples}-frequency Gaussian response")
    step_started = time.perf_counter()
    amplitude, _ = solve_gaussian_response(
        operators, potential, force, args.omega, args.bandwidth,
        args.frequency_samples, getattr(args, "wave_speed", 1.0), args.gamma,
        args.frequency_span,
    )
    intensity = normalize_intensity(amplitude ** 2, operators.mass, getattr(args, "field_normalization", "none"))
    report(f"response ready in {time.perf_counter() - step_started:.1f}s")

    metadata = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    metadata.setdefault("boundary_condition", getattr(args, "boundary_condition", "dirichlet"))
    metadata.update({
        "static": True,
        "duration": duration,
        "mesh_file": str(mesh_path),
        "output_file": str(output),
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    with VibrationFieldWriter(
        output, points, triangles, [0.0, duration], [0.0, 0.0],
        ["static", "static"], metadata,
    ) as writer:
        writer.write_frame(0, intensity)
        writer.write_frame(1, intensity)
    parameter_path = output.with_name(f"{output.stem}_params.json")
    parameter_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    report(f"saved field: {output}")
    report(f"total static-field time: {time.perf_counter() - started:.1f}s")
    return output


def main() -> None:
    args = parse_args_with_params(_parser())
    generate_field(args)


if __name__ == "__main__":
    main()
