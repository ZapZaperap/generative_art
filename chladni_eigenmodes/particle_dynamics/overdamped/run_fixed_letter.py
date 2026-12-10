"""Generate a fixed-letter vibration field and visualize particle convergence."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

from vibration_fields.generate import generate_static_field  # noqa: E402
from particle_dynamics.overdamped.model import ParticleParameters, simulate  # noqa: E402
from particle_dynamics.overdamped.profiling import profile_simulation  # noqa: E402
from particle_dynamics.overdamped.visualize import render_movie  # noqa: E402
from experiment_config import (  # noqa: E402
    add_params_json_argument,
    parameter_output_path,
    parse_args_with_params,
    replay_output_path,
)


def main() -> None:
    total_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--letter", default="S", help="Fixed target letter")
    parser.add_argument("--boundary-condition", choices=("dirichlet", "neumann"), default="dirichlet",
                        help="Boundary condition used when generating the vibration field")
    parser.add_argument("--boundary-confinement", choices=("full", "endpoint"), default="full",
                        help="Particle boundary mode; full preserves segment safety")
    parser.add_argument("--duration", type=float, default=24.0,
                        help="Physical settling time in seconds")
    parser.add_argument("--sample-interval", type=float, default=0.1, help="Time between stored particle frames")
    parser.add_argument("--n-particles", type=int, default=250, help="Number of simulated particles")
    parser.add_argument("--attraction", type=float, default=0.25,
                        help="Strength of attraction toward low-intensity regions")
    parser.add_argument("--noise-model", choices=("none", "brownian"), default="none", help="Particle noise model")
    parser.add_argument("--diffusion-coefficient", type=float, default=0.0, help="Brownian diffusion coefficient")
    parser.add_argument("--noise-seed", type=int, default=None, help="Optional seed for Brownian noise")
    parser.add_argument("--interaction", choices=("none", "soft_repulsion"), default="soft_repulsion", help="Particle interaction model")
    parser.add_argument("--particle-radius", type=float, default=0.015, help="Particle radius")
    parser.add_argument("--repulsion-strength", type=float, default=1.0, help="Soft-repulsion strength")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for initial particles and domain")
    parser.add_argument("--kappa", type=float, default=500.0, help="Letter-potential stiffness")
    parser.add_argument("--sigma", type=float, default=0.04, help="Letter-potential width")
    parser.add_argument("--potential-profile", choices=("outline_gaussian", "filled_plateau"), default="outline_gaussian",
                        help="Letter potential profile")
    parser.add_argument("--omega", type=float, default=8.0, help="Driving angular frequency")
    parser.add_argument("--bandwidth", type=float, default=1.0, help="Gaussian response bandwidth")
    parser.add_argument("--frequency-samples", type=int, default=25, help="Frequency samples for Gaussian response")
    parser.add_argument("--frequency-span", type=float, default=4.0, help="Frequency span around the drive")
    parser.add_argument("--gamma", type=float, default=0.02, help="Mass-proportional damping")
    parser.add_argument("--force-amplitude", type=float, default=1.0, help="Driving-force amplitude")
    parser.add_argument("--force-x", type=float, default=0.0, help="Driving-force x coordinate")
    parser.add_argument("--force-y", type=float, default=0.0, help="Driving-force y coordinate")
    parser.add_argument("--force-profile", choices=("point", "gaussian", "uniform"), default="point", help="Spatial driving-force profile")
    parser.add_argument("--force-sigma", type=float, default=0.1, help="Gaussian driving-force width")
    parser.add_argument("--force-normalization", choices=("none", "integral", "l2"), default="none", help="Driving-force normalization")
    parser.add_argument("--mesh-size", type=float, default=0.05, help="Gmsh characteristic mesh size")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--field-file", type=Path, default=None,
                        help="Generated vibration-field path; inferred from --json-params when omitted")
    parser.add_argument("--trajectory-file", type=Path, default=None,
                        help="Trajectory output path; inferred from --json-params when omitted")
    parser.add_argument("--movie-file", type=Path, default=None,
                        help="Movie output path; inferred from --json-params when omitted")
    parser.add_argument("--parameter-file", type=Path, default=None,
                        help="Parameter JSON output path; never overwrites the input JSON")
    parser.add_argument("--fps", type=int, default=12, help="Movie playback frame rate")
    parser.add_argument("--trails", action="store_true",
                        help="Render full particle trajectories as trails")
    parser.add_argument("--per-frame-color-scale", action=argparse.BooleanOptionalAction, default=False,
                        help="Scale the vibration-field colorbar independently for each animation frame")
    parser.add_argument("--color-scale", choices=("linear", "log"), default="linear",
                        help="Colorbar scale for the vibration-field background")
    parser.add_argument("--profile", action="store_true",
                        help="Profile only particle integration with cProfile")
    add_params_json_argument(parser)
    args = parse_args_with_params(parser)

    if args.duration <= 0 or args.sample_interval <= 0:
        parser.error("duration and sample-interval must be positive")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    stem = f"{run_id}_fixed_{args.letter}_particles_{args.interaction}_{args.boundary_condition}_{args.force_profile}"
    field_path = (
        args.field_file
        or replay_output_path(args.params_json, "_vibration_field.h5")
        or args.output_dir / (
            f"{run_id}_fixed_{args.letter}_vibration_field_{args.boundary_condition}_"
            f"{args.force_profile}.h5"
        )
    )

    def report(step: str, message: str, started: float) -> None:
        print(f"[{step}] {message} ({time.perf_counter() - started:.1f}s)", flush=True)

    print(f"Experiment started: fixed {args.letter} convergence", flush=True)
    print(f"Output directory: {args.output_dir}", flush=True)

    field_started = time.perf_counter()
    print("[1/3] Generating fixed vibration field", flush=True)
    field_args = argparse.Namespace(
        letter_s=args.letter,
        boundary_condition=args.boundary_condition,
        force_profile=args.force_profile,
        force_x=args.force_x,
        force_y=args.force_y,
        force_sigma=args.force_sigma,
        force_amplitude=args.force_amplitude,
        force_normalization=args.force_normalization,
        seed=args.seed,
        mesh_size=args.mesh_size,
        kappa=args.kappa,
        sigma=args.sigma,
        potential_profile=args.potential_profile,
        omega=args.omega,
        bandwidth=args.bandwidth,
        frequency_samples=args.frequency_samples,
        frequency_span=args.frequency_span,
        gamma=args.gamma,
        output_dir=args.output_dir,
    )
    generated_field = generate_static_field(field_args, field_path, args.duration, verbose=True)
    report("1/3", f"vibration field complete: {generated_field}", field_started)

    parameters = ParticleParameters(
        n_particles=args.n_particles,
        attraction=args.attraction,
        particle_radius=args.particle_radius,
        interaction=args.interaction,
        repulsion_strength=args.repulsion_strength,
        dt=0.02,
        output_interval=args.sample_interval,
        seed=args.seed,
        diffusion=0.0,
        noise_model=args.noise_model,
        diffusion_coefficient=args.diffusion_coefficient,
        noise_seed=args.noise_seed,
        boundary_confinement=args.boundary_confinement,
    )
    trajectory_path = (
        args.trajectory_file
        or replay_output_path(args.params_json, "_trajectories.h5")
        or args.output_dir / f"{stem}_trajectories.h5"
    )
    simulation_started = time.perf_counter()
    print("[2/3] Simulating particle trajectories", flush=True)
    if args.profile:
        trajectory, profile_path, report_path = profile_simulation(
            simulate,
            (generated_field, parameters, trajectory_path),
            {"progress": True},
            args.output_dir,
            run_id,
        )
        print(f"Saved profile: {profile_path}", flush=True)
        print(f"Saved profile report: {report_path}", flush=True)
    else:
        trajectory = simulate(generated_field, parameters, trajectory_path, progress=True)
    report("2/3", f"particle simulation complete: {trajectory}", simulation_started)
    render_started = time.perf_counter()
    print(f"[3/3] Rendering MP4 (trails={'on' if args.trails else 'off'})", flush=True)
    movie_path = (
        args.movie_file
        or replay_output_path(args.params_json, ".mp4")
        or args.output_dir / f"{stem}.mp4"
    )
    movie = render_movie(
        generated_field, trajectory, movie_path,
        fps=args.fps, trails=args.trails, progress=True,
        per_frame_color_scale=args.per_frame_color_scale,
        color_scale=args.color_scale,
    )
    report("3/3", f"movie rendering complete: {movie}", render_started)
    parameter_path = parameter_output_path(
        args.params_json,
        args.output_dir / f"{stem}_params.json",
        args.parameter_file,
    )
    if parameter_path is not None:
        parameter_path.write_text(json.dumps({
            **vars(args),
            **parameters.__dict__,
            "field_file": str(generated_field),
            "trajectory_file": str(trajectory),
            "movie_file": str(movie),
        }, default=str, indent=2, sort_keys=True) + "\n")
        print(f"Saved parameters: {parameter_path}", flush=True)
    print(f"Total experiment time: {time.perf_counter() - total_started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
