"""Animate the instantaneous harmonic steady-state response."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from chladni_eigenmodes.harmonic_response import (
    ellipse_path,
    line_path,
    load_modal_system,
    quasistatic_amplitudes,
    save_complex_amplitude_animation,
    spatial_amplitude_fields,
    stationary_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Animate the instantaneous harmonic steady-state response.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example:\n"
            "  python quasistatic_movie.py shape_fem.h5 --n-modes 30 "
            "--drive-mode 20 --trajectory ellipse --center 0 0 "
            "--radii 0.2 0.2\n\n"
            "The FEM file must already contain the eigenmodes. This model "
            "calculates each frame independently; it has no transient memory."
        ),
    )
    input_group = parser.add_argument_group("input and modal expansion")
    input_group.add_argument("fem_file", type=Path, help="HDF5 FEM result containing mesh and eigenmodes")
    input_group.add_argument(
        "--n-modes", type=int, default=30,
        help=("Number of lowest-index FEM eigenmodes retained in the spatial "
              "expansion (default: 30). Mode indices are zero-based; this "
              "also limits the valid --drive-mode and affects speed/accuracy."),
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

    output_group = parser.add_argument_group("sampling, visualization, and output")
    output_group.add_argument("--total-time", type=float, default=20.0, help="Simulated/animated duration in seconds (default: 20)")
    output_group.add_argument("--frames", type=int, default=240, help="Number of independently evaluated animation frames (default: 240)")
    output_group.add_argument("--fps", type=int, default=24, help="Movie playback frame rate (default: 24)")
    output_group.add_argument("--output", type=Path, default=Path("quasistatic_response/output/quasistatic_response_ellipse.mp4"), help="Output .mp4 or .gif path")
    output_group.add_argument("--colormap", default="magma", help="Matplotlib colormap (default: magma)")
    output_group.add_argument("--color-scale", choices=("linear", "log", "gamma"), default="linear", help="Field display scaling (default: linear)")
    output_group.add_argument("--gamma", type=float, default=0.5, help="Exponent for gamma scaling (default: 0.5)")
    output_group.add_argument("--no-trajectory", action="store_true", help="Do not draw the path already traveled")
    args = parser.parse_args()
    if args.n_modes < 1 or args.frames < 2 or args.total_time <= 0:
        parser.error("n-modes must be positive, frames at least 2, and total-time positive")
    system = load_modal_system(args.fem_file, args.n_modes, args.wave_speed)
    if args.drive_mode < 0 or args.drive_mode >= args.n_modes:
        parser.error("drive-mode must be within the retained mode range")
    point = np.asarray(args.point, dtype=float)
    if args.trajectory == "stationary":
        path = stationary_path(point)
    elif args.trajectory == "line":
        if args.start is None or args.end is None:
            parser.error("line trajectory requires --start and --end")
        path = line_path(args.start, args.end, args.movement_duration, args.movement_start)
    else:
        path = ellipse_path(args.center, args.radii, args.movement_duration, args.revolutions, args.movement_start)
    drive = system.frequencies[args.drive_mode] if args.drive_frequency is None else args.drive_frequency
    times = np.linspace(0.0, args.total_time, args.frames)
    response = quasistatic_amplitudes(system, path, args.force_amplitude, drive, args.damping, times)
    fields = spatial_amplitude_fields(system, response)
    save_complex_amplitude_animation(
        system, times, fields, path, args.output, fps=args.fps, colormap=args.colormap,
        color_scale=args.color_scale, gamma=args.gamma, show_trajectory=not args.no_trajectory,
    )
    print(f"Saved quasistatic animation to {args.output}")


if __name__ == "__main__":
    main()
