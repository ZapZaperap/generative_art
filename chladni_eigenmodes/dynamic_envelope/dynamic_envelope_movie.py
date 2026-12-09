"""Animate the first-order dynamic complex-envelope model."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from chladni_eigenmodes.harmonic_response import (
    ellipse_path,
    integrate_envelope,
    line_path,
    load_modal_system,
    save_complex_amplitude_animation,
    spatial_amplitude_fields,
    stationary_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Animate the first-order dynamic complex-envelope response.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example:\n"
            "  python dynamic_envelope_movie.py shape_fem.h5 --n-modes 30 "
            "--drive-mode 20 --trajectory ellipse --center 0 0 "
            "--radii 0.2 0.2\n\n"
            "The envelope equation is integrated between output samples. "
            "Use --integration-dt to limit the numerical solver step; it is "
            "independent of the movie frame rate."
        ),
    )
    input_group = parser.add_argument_group("input and modal expansion")
    input_group.add_argument("fem_file", type=Path, help="HDF5 FEM result containing mesh and eigenmodes")
    input_group.add_argument(
        "--n-modes", type=int, default=30,
        help=("Number of lowest-index FEM eigenmodes retained in the complex "
              "modal expansion (default: 30). Indices are zero-based; this "
              "sets the approximation size and limits --drive-mode."),
    )
    input_group.add_argument("--wave-speed", type=float, default=1.0, help="Wave speed c in omega_n = c*sqrt(lambda_n) (default: 1.0)")
    input_group.add_argument("--drive-mode", type=int, default=10, help="Zero-based retained mode whose frequency sets the drive by default (default: 10)")
    input_group.add_argument("--drive-frequency", type=float, help="Driving angular frequency; overrides --drive-mode frequency")
    input_group.add_argument("--damping", type=float, default=0.1, help="Modal damping coefficient gamma (default: 0.1)")
    input_group.add_argument("--force-amplitude", type=float, default=1.0, help="Amplitude F0 of the moving point force (default: 1.0)")

    trajectory_group = parser.add_argument_group("excitation trajectory")
    trajectory_group.add_argument("--trajectory", choices=("stationary", "line", "ellipse"), default="ellipse", help="Point path type (default: ellipse); all points are validated inside the FEM domain")
    trajectory_group.add_argument("--point", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"), help="Stationary point coordinates")
    trajectory_group.add_argument("--start", nargs=2, type=float, default=None, metavar=("X", "Y"), help="Line-path start coordinates")
    trajectory_group.add_argument("--end", nargs=2, type=float, default=None, metavar=("X", "Y"), help="Line-path end coordinates")
    trajectory_group.add_argument("--center", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"), help="Ellipse center coordinates")
    trajectory_group.add_argument("--radii", nargs=2, type=float, default=(0.25, 0.15), metavar=("RX", "RY"), help="Ellipse radii; use equal values for a circle")
    trajectory_group.add_argument("--movement-duration", type=float, default=8.0, help="Duration of movement before staying at the endpoint (default: 8 s)")
    trajectory_group.add_argument("--movement-start", type=float, default=2.0, help="Initial stationary time before movement (default: 2 s)")
    trajectory_group.add_argument("--revolutions", type=float, default=1.0, help="Ellipse revolutions during movement (default: 1)")

    integration_group = parser.add_argument_group("integration and output")
    integration_group.add_argument("--total-time", type=float, default=20.0, help="Simulated duration in seconds (default: 20)")
    integration_group.add_argument("--integration-dt", type=float, default=None, help="Maximum solve_ivp step in seconds; smaller values improve accuracy")
    integration_group.add_argument("--samples", type=int, default=480, help="Number of high-resolution envelope samples; also the number of movie frames (default: 480)")
    integration_group.add_argument("--rtol", type=float, default=1e-7, help="Relative solve_ivp tolerance (default: 1e-7)")
    integration_group.add_argument("--atol", type=float, default=1e-9, help="Absolute solve_ivp tolerance (default: 1e-9)")
    integration_group.add_argument("--fps", type=int, default=24, help="Movie playback frame rate (default: 24)")
    integration_group.add_argument("--output", type=Path, default=Path("dynamic_envelope/output/dynamic_envelope_ellipse.mp4"), help="Output .mp4 or .gif path")
    integration_group.add_argument("--colormap", default="magma", help="Matplotlib colormap (default: magma)")
    integration_group.add_argument("--color-scale", choices=("linear", "log", "gamma"), default="linear", help="Field display scaling (default: linear)")
    integration_group.add_argument("--gamma", type=float, default=0.5, help="Exponent for gamma scaling (default: 0.5)")
    integration_group.add_argument("--no-trajectory", action="store_true", help="Do not draw the path already traveled")
    args = parser.parse_args()
    if args.n_modes < 1 or args.samples < 2 or args.total_time <= 0:
        parser.error("n-modes must be positive, samples at least 2, and total-time positive")
    system = load_modal_system(args.fem_file, args.n_modes, args.wave_speed)
    if args.drive_mode < 0 or args.drive_mode >= args.n_modes:
        parser.error("drive-mode must be within the retained mode range")
    if args.trajectory == "stationary":
        path = stationary_path(args.point)
    elif args.trajectory == "line":
        if args.start is None or args.end is None:
            parser.error("line trajectory requires --start and --end")
        path = line_path(args.start, args.end, args.movement_duration, args.movement_start)
    else:
        path = ellipse_path(args.center, args.radii, args.movement_duration, args.revolutions, args.movement_start)
    drive = system.frequencies[args.drive_mode] if args.drive_frequency is None else args.drive_frequency
    response = integrate_envelope(
        system, path, args.force_amplitude, drive, args.damping, args.total_time,
        samples=args.samples, integration_dt=args.integration_dt, rtol=args.rtol, atol=args.atol,
    )
    fields = spatial_amplitude_fields(system, response)
    save_complex_amplitude_animation(
        system, response.times, fields, path, args.output, fps=args.fps, colormap=args.colormap,
        color_scale=args.color_scale, gamma=args.gamma, show_trajectory=not args.no_trajectory,
    )
    print(f"Saved dynamic-envelope animation to {args.output}")


if __name__ == "__main__":
    main()
