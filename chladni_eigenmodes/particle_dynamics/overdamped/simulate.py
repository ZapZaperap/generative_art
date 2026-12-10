"""Run an overdamped particle simulation using a stored vibration field."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

from particle_dynamics.overdamped.model import ParticleParameters, simulate
from particle_dynamics.overdamped.profiling import profile_simulation
from particle_dynamics.overdamped.visualize import render_movie
from experiment_config import (
    add_params_json_argument,
    parameter_output_path,
    parse_args_with_params,
    replay_output_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("field", type=Path, nargs="?", help="Existing vibration-field HDF5 file")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--n-particles", type=int, default=2000, help="Number of simulated particles")
    parser.add_argument("--mobility", type=float, default=1.0, help="Particle mobility multiplying deterministic force")
    parser.add_argument("--attraction", type=float, default=0.9, help="Attraction toward low-intensity field regions")
    parser.add_argument("--noise-model", choices=("none", "brownian"), default="brownian", help="Particle noise model")
    parser.add_argument("--diffusion-coefficient", type=float, default=0.0005, help="Brownian diffusion coefficient")
    parser.add_argument("--noise-seed", type=int, default=42, help="Optional seed for Brownian noise")
    parser.add_argument("--diffusion", type=float, default=None,
                        help="Legacy alias; positive values select Brownian noise")
    parser.add_argument("--particle-radius", type=float, default=0.015, help="Particle radius")
    parser.add_argument("--avoid-initial-overlap", action="store_true", help="Reject overlapping initial particles")
    parser.add_argument("--strict-boundary-path", action="store_true",
                        help="Use expensive path checks for all proposals")
    parser.add_argument("--boundary-confinement", choices=("full", "endpoint"), default="endpoint",
                        help="Boundary handling mode; full preserves segment safety")
    parser.add_argument("--initial-positions", type=Path, default=None,
                        help="Optional .npy file with an (n_particles, 2) array")
    parser.add_argument("--interaction", choices=("none", "soft_repulsion"), default="none", help="Particle interaction model")
    parser.add_argument("--repulsion-strength", type=float, default=1.0, help="Soft-repulsion strength")
    parser.add_argument("--boundary", choices=("hard", "soft"), default="hard", help="Boundary force model")
    parser.add_argument("--wall-strength", type=float, default=1.0, help="Soft-wall force strength")
    parser.add_argument("--wall-range", type=float, default=0.05, help="Range of the soft-wall force")
    parser.add_argument("--dt", type=float, default=0.02, help="Integration timestep")
    parser.add_argument("--output-interval", type=float, default=0.1, help="Time between stored particle frames")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for particle initialization")
    parser.add_argument("--fps", type=int, default=18, help="Movie playback frame rate")
    parser.add_argument("--trajectory-file", type=Path, default=None,
                        help="Trajectory output path; defaults to a timestamped path")
    parser.add_argument("--movie-file", type=Path, default=None,
                        help="Movie output path; defaults to a timestamped path")
    parser.add_argument("--parameter-file", type=Path, default=None,
                        help="Parameter JSON output path; defaults to a timestamped path")
    parser.add_argument("--plain-background", action="store_true", help="Omit the vibration-field background")
    parser.add_argument("--clean", action=argparse.BooleanOptionalAction, default=False,
                        help="Render artwork without titles, axes, annotations, or colorbars")
    parser.add_argument("--field-colormap", default="magma",
                        help="Matplotlib colormap for the vibration-field background")
    parser.add_argument("--particle-color", default="white",
                        help="Matplotlib color for particles and trails")
    parser.add_argument("--transparent-background", action=argparse.BooleanOptionalAction, default=None,
                        help="Use a transparent figure background; implied by --clean")
    parser.add_argument("--per-frame-color-scale", action=argparse.BooleanOptionalAction, default=False,
                        help="Scale the vibration-field colorbar independently for each animation frame")
    parser.add_argument("--color-scale", choices=("linear", "log"), default="linear",
                        help="Colorbar scale for the vibration-field background")
    parser.add_argument("--trails", action="store_true", help="Render particle trails")
    parser.add_argument("--trail-duration", type=float, default=None,
                        help="Visible trail age in seconds; omit for the full history")
    parser.add_argument("--trail-alpha", type=float, default=0.12,
                        help="Maximum trail opacity")
    parser.add_argument("--trail-width", type=float, default=0.4,
                        help="Trail line width")
    parser.add_argument("--trail-fade-power", type=float, default=1.0,
                        help="Trail opacity falloff power over trail duration")
    parser.add_argument("--profile", action="store_true",
                        help="Profile only particle integration with cProfile")
    add_params_json_argument(parser)
    args = parse_args_with_params(parser)
    if args.field is None:
        parser.error("field is required unless supplied by --params-json")
    if args.diffusion is not None:
        if args.diffusion_coefficient != 0.0:
            parser.error("use either --diffusion or --diffusion-coefficient, not both")
        args.diffusion_coefficient = args.diffusion
        if args.diffusion > 0.0:
            args.noise_model = "brownian"
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    stem = f"{run_id}_overdamped_particles_{args.interaction}"
    parameters = ParticleParameters(
        n_particles=args.n_particles, mobility=args.mobility, attraction=args.attraction,
        noise_model=args.noise_model, diffusion_coefficient=args.diffusion_coefficient,
        noise_seed=args.noise_seed, particle_radius=args.particle_radius,
        interaction=args.interaction, repulsion_strength=args.repulsion_strength,
        boundary=args.boundary, wall_strength=args.wall_strength, wall_range=args.wall_range,
        dt=args.dt, output_interval=args.output_interval, seed=args.seed,
        avoid_initial_overlap=args.avoid_initial_overlap,
        strict_boundary_path=args.strict_boundary_path,
        boundary_confinement=args.boundary_confinement,
    )
    initial_positions = None if args.initial_positions is None else np.load(args.initial_positions)
    trajectory_path = (
        args.trajectory_file
        or replay_output_path(args.params_json, "_trajectories.h5")
        or args.output_dir / f"{stem}_trajectories.h5"
    )
    simulation_args = (
        args.field, parameters, trajectory_path,
        initial_positions,
    )
    if args.profile:
        trajectory, profile_path, report_path = profile_simulation(
            simulate, simulation_args, {"progress": True}, args.output_dir, run_id,
        )
        print(f"Saved profile: {profile_path}")
        print(f"Saved profile report: {report_path}")
    else:
        trajectory = simulate(*simulation_args, progress=True)
    default_movie_suffix = ".webp" if args.clean or args.transparent_background else ".mp4"
    movie_path = (
        args.movie_file
        or replay_output_path(args.params_json, default_movie_suffix)
        or args.output_dir / f"{stem}{default_movie_suffix}"
    )
    movie = render_movie(args.field, trajectory, movie_path,
                         fps=args.fps, plain_background=args.plain_background,
                         trails=args.trails, progress=True,
                         per_frame_color_scale=args.per_frame_color_scale,
                         color_scale=args.color_scale,
                         trail_duration=args.trail_duration,
                         trail_alpha=args.trail_alpha,
                         trail_width=args.trail_width,
                         trail_fade_power=args.trail_fade_power,
                         clean=args.clean,
                         field_colormap=args.field_colormap,
                         particle_color=args.particle_color,
                         transparent_background=args.transparent_background)
    parameter_path = parameter_output_path(
        args.params_json,
        args.output_dir / f"{stem}_params.json",
        args.parameter_file,
    )
    if parameter_path is not None:
        parameter_path.write_text(json.dumps({**vars(args), **parameters.__dict__,
                                              "field": str(args.field), "trajectory_file": str(trajectory),
                                              "movie_file": str(movie)}, default=str, indent=2, sort_keys=True) + "\n")
    print(f"Saved {trajectory}")
    print(f"Saved {movie}")
    if parameter_path is not None:
        print(f"Saved {parameter_path}")


if __name__ == "__main__":
    main()
