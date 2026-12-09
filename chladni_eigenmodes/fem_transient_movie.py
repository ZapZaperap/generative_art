"""Animate cycle-averaged RMS response of a point-driven FEM membrane.

Example using the existing FEM result with a circular/irregular hole::

    python fem_transient_movie.py output/generative_art_fem.h5 \
        --n-modes 30 --drive-mode 5 --trajectory ellipse \
        --center 0.0 0.0 --radii 0.25 0.15 --movement-duration 8 \
        --total-time 20 --output output/transient_rms.mp4

The CLI supplies common paths. For an arbitrary user-defined trajectory, use
the reusable functions in ``chladni_eigenmodes.transient_dynamics`` and pass a
callable to ``integrate_modal_response``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from chladni_eigenmodes.transient_dynamics import (
    ellipse_path,
    cycle_averaged_rms,
    integrate_modal_response,
    line_path,
    load_modal_system,
    save_rms_animation,
    stationary_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate cycle-averaged RMS response of a point-driven FEM membrane.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("fem_file", type=Path, help="FEM solution HDF5 file")
    parser.add_argument("--n-modes", type=int, default=30, help="Number of modes to retain")
    parser.add_argument("--wave-speed", type=float, default=1.0, help="Membrane wave speed")
    parser.add_argument("--drive-mode", type=int, default=5, help="Mode whose frequency drives the force")
    parser.add_argument("--drive-frequency", type=float, default=None, help="Driving angular frequency; defaults to drive-mode frequency")
    parser.add_argument("--damping", type=float, default=0.1, help="Shared modal damping coefficient")
    parser.add_argument("--force-amplitude", type=float, default=1.0, help="Point-force amplitude")
    parser.add_argument("--total-time", type=float, default=20.0, help="Total simulated time")
    parser.add_argument("--integration-dt", type=float, default=None, help="Maximum integration step")
    parser.add_argument("--samples-per-cycle", type=int, default=32, help="Integration samples per drive cycle")
    parser.add_argument("--rtol", type=float, default=1e-7, help="solve_ivp relative tolerance")
    parser.add_argument("--atol", type=float, default=1e-9, help="solve_ivp absolute tolerance")
    parser.add_argument("--trajectory", choices=("stationary", "line", "ellipse"), default="stationary", help="Excitation path used for the moving force")
    parser.add_argument("--point", nargs=2, type=float, default=None, metavar=("X", "Y"), help="Stationary point; defaults to an interior triangle centroid")
    parser.add_argument("--start", nargs=2, type=float, default=None, metavar=("X", "Y"), help="Line-path start")
    parser.add_argument("--end", nargs=2, type=float, default=None, metavar=("X", "Y"), help="Line-path end")
    parser.add_argument("--center", nargs=2, type=float, default=None, metavar=("X", "Y"), help="Ellipse center")
    parser.add_argument("--radii", nargs=2, type=float, default=None, metavar=("RX", "RY"), help="Ellipse radii")
    parser.add_argument("--movement-duration", type=float, default=8.0, help="Path duration; the point then remains at its endpoint")
    parser.add_argument("--movement-start", type=float, default=0.0, help="Initial stationary interval before movement")
    parser.add_argument("--revolutions", type=float, default=1.0, help="Ellipse revolutions during movement")
    parser.add_argument("--path-samples", type=int, default=1000, help="Samples used to validate the entire trajectory")
    parser.add_argument("--frames", type=int, default=None, help="Number of animation frames")
    parser.add_argument("--fps", type=int, default=24, help="Animation frame rate")
    parser.add_argument("--window-cycles", type=float, default=1.0, help="RMS averaging-window length in drive cycles")
    parser.add_argument("--output", type=Path, default=Path("output/transient_rms.mp4"), help="MP4 or GIF output path")
    parser.add_argument("--colormap", default="magma", help="Matplotlib colormap for the response")
    parser.add_argument("--color-scale", choices=("linear", "log", "gamma"), default="linear", help="Response color scaling")
    parser.add_argument("--gamma", type=float, default=0.5, help="Exponent for gamma color scaling")
    parser.add_argument("--no-trajectory", action="store_true", help="Hide the excitation path")
    parser.add_argument("--no-time", action="store_true", help="Hide the time annotation")
    parser.add_argument("--dpi", type=int, default=140, help="Movie resolution")
    args = parser.parse_args()
    if args.n_modes < 1 or args.drive_mode < 0 or args.drive_mode >= args.n_modes:
        parser.error("drive-mode must be within the retained mode range")
    if args.frames is not None and args.frames < 2:
        parser.error("frames must be at least 2")
    if args.fps < 1 or args.path_samples < 2:
        parser.error("fps and path-samples must be positive")
    if args.movement_duration <= 0 or args.total_time <= 0 or args.movement_start < 0:
        parser.error("movement-duration and total-time must be positive; movement-start must be non-negative")
    return args


def make_path(args: argparse.Namespace, default_point: np.ndarray):
    if args.trajectory == "stationary":
        return stationary_path(default_point if args.point is None else args.point)
    if args.trajectory == "line":
        if args.start is None or args.end is None:
            raise ValueError("line trajectory requires --start and --end")
        return line_path(args.start, args.end, args.movement_duration, args.movement_start)
    if args.center is None or args.radii is None:
        raise ValueError("ellipse trajectory requires --center and --radii")
    return ellipse_path(
        args.center,
        args.radii,
        args.movement_duration,
        args.revolutions,
        args.movement_start,
    )


def main() -> None:
    args = parse_args()
    system = load_modal_system(args.fem_file, args.n_modes, args.wave_speed)
    default_point = system.points[system.triangles[0]].mean(axis=0)
    try:
        path = make_path(args, default_point)
        drive_frequency = (
            system.frequencies[args.drive_mode]
            if args.drive_frequency is None
            else args.drive_frequency
        )
        response = integrate_modal_response(
            system,
            path,
            force_amplitude=args.force_amplitude,
            drive_frequency=drive_frequency,
            damping=args.damping,
            total_time=args.total_time,
            integration_dt=args.integration_dt,
            samples_per_cycle=args.samples_per_cycle,
            rtol=args.rtol,
            atol=args.atol,
        )
    except ValueError as error:
        raise SystemExit(f"Input validation failed: {error}") from error

    frame_count = args.frames or int(np.ceil(args.total_time * args.fps)) + 1
    frame_times = np.linspace(0.0, args.total_time, frame_count)
    rms_fields = cycle_averaged_rms(
        system,
        response,
        drive_frequency,
        frame_times,
        window_cycles=args.window_cycles,
    )
    save_rms_animation(
        system,
        frame_times,
        rms_fields,
        path,
        args.output,
        fps=args.fps,
        colormap=args.colormap,
        color_scale=args.color_scale,
        gamma=args.gamma,
        show_trajectory=not args.no_trajectory,
        show_time=not args.no_time,
        dpi=args.dpi,
    )
    print(f"Using {args.n_modes} mass-normalized modes")
    print(f"Driving angular frequency: {drive_frequency:.8g}")
    print(f"Saved RMS animation to {args.output}")


if __name__ == "__main__":
    main()
