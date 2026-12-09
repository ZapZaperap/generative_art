"""Generate a continuously evolving sequence of meshes with one hole.

The default boundary motion is a correlated random walk in Fourier-coefficient
space. The optional harmonic mode instead gives each coefficient a smooth
sinusoidal trajectory with randomized amplitude, phase, and frequency. Neither
mode interpolates between two independently generated endpoint shapes. Every
internal substep is checked with Shapely so the hole remains strictly inside
the outer boundary throughout the generated path.

Example
-------
    python shape_evolution.py --steps 120 --speed 0.08 --output-dir output/evolution
    python shape_evolution.py --steps 120 --video output/evolution.mp4
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import gmsh
import numpy as np
from shapely.geometry import Polygon


def evaluate_curve(
    coefficients: np.ndarray,
    center: np.ndarray,
    mean_radius: float,
    n_points: int,
) -> np.ndarray:
    """Evaluate a closed polar Fourier curve with harmonics 2, 3, ... ."""
    theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    radius = np.full(n_points, mean_radius, dtype=float)
    for harmonic_index, (cosine, sine) in enumerate(coefficients):
        harmonic = harmonic_index + 2
        radius += cosine * np.cos(harmonic * theta)
        radius += sine * np.sin(harmonic * theta)
    return center + radius[:, None] * np.column_stack((np.cos(theta), np.sin(theta)))


def damp_coefficients(coefficients: np.ndarray, mean_radius: float, fraction: float) -> np.ndarray:
    """Keep a polar curve positive, with a conservative radial lower bound."""
    allowed_variation = mean_radius * (1.0 - fraction)
    variation_bound = np.sum(np.linalg.norm(coefficients, axis=1))
    if variation_bound > allowed_variation and variation_bound > 0.0:
        coefficients = coefficients * (allowed_variation / variation_bound)
    return coefficients


def valid_geometry(outer: np.ndarray, inner: np.ndarray, clearance: float) -> bool:
    """Return true only for a valid outer polygon containing the hole polygon."""
    outer_polygon = Polygon(outer)
    inner_polygon = Polygon(inner)
    if not outer_polygon.is_valid or not inner_polygon.is_valid:
        return False
    return outer_polygon.buffer(-clearance).contains(inner_polygon)


@dataclass
class ShapeState:
    outer_coefficients: np.ndarray
    inner_coefficients: np.ndarray
    inner_center: np.ndarray


@dataclass
class HarmonicMotion:
    """Randomized amplitudes, phases, and frequencies for smooth motion."""

    outer_amplitudes: np.ndarray
    inner_amplitudes: np.ndarray
    outer_phases: np.ndarray
    inner_phases: np.ndarray
    outer_frequencies: np.ndarray
    inner_frequencies: np.ndarray


def _bounded_amplitudes(
    rng: np.random.Generator,
    n_harmonics: int,
    maximum_variation: float,
) -> np.ndarray:
    """Generate coefficient amplitudes whose conservative sum is bounded."""
    raw = rng.uniform(0.35, 1.0, size=(n_harmonics, 2))
    norm_sum = np.linalg.norm(raw, axis=1).sum()
    return raw * (maximum_variation / norm_sum)


def create_harmonic_motion(args: argparse.Namespace, rng: np.random.Generator) -> HarmonicMotion:
    """Create bounded sinusoidal coefficient trajectories over progress 0..1."""
    outer_variation = args.outer_radius * (1.0 - args.outer_fraction)
    inner_variation = args.inner_radius * (1.0 - args.inner_fraction)
    outer_amplitudes = _bounded_amplitudes(
        rng, args.outer_harmonics, outer_variation * args.harmonic_amplitude
    )
    inner_amplitudes = _bounded_amplitudes(
        rng, args.inner_harmonics, inner_variation * args.harmonic_amplitude
    )

    return HarmonicMotion(
        outer_amplitudes=outer_amplitudes,
        inner_amplitudes=inner_amplitudes,
        outer_phases=rng.uniform(0.0, 2.0 * np.pi, size=(args.outer_harmonics, 2)),
        inner_phases=rng.uniform(0.0, 2.0 * np.pi, size=(args.inner_harmonics, 2)),
        outer_frequencies=args.harmonic_cycles * rng.uniform(
            0.6, 1.4, size=args.outer_harmonics
        ),
        inner_frequencies=args.harmonic_cycles * rng.uniform(
            0.6, 1.4, size=args.inner_harmonics
        ),
    )


def harmonic_state_at(motion: HarmonicMotion, progress: float) -> ShapeState:
    """Evaluate sinusoidal Fourier coefficients at normalized time progress."""
    outer_phase = 2.0 * np.pi * motion.outer_frequencies * progress
    inner_phase = 2.0 * np.pi * motion.inner_frequencies * progress
    outer_coefficients = motion.outer_amplitudes * np.column_stack(
        (
            np.cos(outer_phase + motion.outer_phases[:, 0]),
            np.sin(outer_phase + motion.outer_phases[:, 1]),
        )
    )
    inner_coefficients = motion.inner_amplitudes * np.column_stack(
        (
            np.cos(inner_phase + motion.inner_phases[:, 0]),
            np.sin(inner_phase + motion.inner_phases[:, 1]),
        )
    )
    return ShapeState(outer_coefficients, inner_coefficients, np.zeros(2))


def propose_state(
    state: ShapeState,
    rng: np.random.Generator,
    speed: float,
    outer_radius: float,
    inner_radius: float,
    outer_fraction: float,
    inner_fraction: float,
    outer_harmonics: int,
    inner_harmonics: int,
) -> ShapeState:
    """Take one correlated random-walk step; no endpoint is sampled."""
    outer = state.outer_coefficients + speed * outer_radius * rng.normal(
        0.0, 0.055, size=(outer_harmonics, 2)
    )
    inner = state.inner_coefficients + speed * inner_radius * rng.normal(
        0.0, 0.070, size=(inner_harmonics, 2)
    )
    outer = damp_coefficients(outer, outer_radius, outer_fraction)
    inner = damp_coefficients(inner, inner_radius, inner_fraction)

    return ShapeState(outer, inner, state.inner_center.copy())


def write_mesh(
    path: Path,
    state: ShapeState,
    args: argparse.Namespace,
) -> None:
    """Create one Gmsh plane surface and write its 2-D mesh."""
    outer = evaluate_curve(
        state.outer_coefficients, np.zeros(2), args.outer_radius, args.curve_points
    )
    inner = evaluate_curve(
        state.inner_coefficients, state.inner_center, args.inner_radius, args.curve_points
    )

    gmsh.model.add(path.stem)
    occ = gmsh.model.occ
    outer_points = [occ.addPoint(float(x), float(y), 0.0, args.boundary_lc) for x, y in outer]
    inner_points = [occ.addPoint(float(x), float(y), 0.0, args.boundary_lc) for x, y in inner]
    outer_curve = occ.addBSpline(outer_points + [outer_points[0]])
    inner_curve = occ.addBSpline(inner_points + [inner_points[0]])
    outer_loop = occ.addCurveLoop([outer_curve])
    inner_loop = occ.addCurveLoop([inner_curve])
    occ.addPlaneSurface([outer_loop, inner_loop])
    occ.synchronize()
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", args.mesh_size)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", args.mesh_size)
    gmsh.model.mesh.generate(2)
    gmsh.write(str(path))
    gmsh.model.remove()


def write_video(
    frames: list[tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    args: argparse.Namespace,
) -> None:
    """Render boundary curves to an MP4 using Matplotlib and FFmpeg."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 6))
    extent = args.outer_radius * 1.4
    writer = FFMpegWriter(
        fps=args.video_fps,
        metadata={"title": "Evolving random shape", "artist": "shape_evolution.py"},
    )

    with writer.saving(figure, str(output_path), dpi=args.video_dpi):
        for frame_number, (outer, inner) in enumerate(frames):
            axis.clear()
            axis.fill(outer[:, 0], outer[:, 1], color="#dbeafe", zorder=1)
            axis.fill(inner[:, 0], inner[:, 1], color="white", zorder=2)
            axis.plot(outer[:, 0], outer[:, 1], color="#1d4ed8", lw=2.0, zorder=3)
            axis.plot(inner[:, 0], inner[:, 1], color="#b45309", lw=2.0, zorder=4)
            axis.set_aspect("equal")
            axis.set_xlim(-extent, extent)
            axis.set_ylim(-extent, extent)
            axis.set_xlabel("x")
            axis.set_ylabel("y")
            axis.set_title(f"Random shape evolution — step {frame_number + 1}/{len(frames)}")
            axis.grid(alpha=0.2)
            writer.grab_frame()

    plt.close(figure)


def initial_state(args: argparse.Namespace, rng: np.random.Generator) -> ShapeState:
    """Create a valid initial state using small random Fourier coefficients."""
    state = ShapeState(
        outer_coefficients=rng.normal(
            0.0, args.outer_radius * 0.035, size=(args.outer_harmonics, 2)
        ),
        inner_coefficients=rng.normal(
            0.0, args.inner_radius * 0.045, size=(args.inner_harmonics, 2)
        ),
        inner_center=rng.normal(0.0, args.outer_radius * 0.04, 2),
    )
    state.outer_coefficients = damp_coefficients(
        state.outer_coefficients, args.outer_radius, args.outer_fraction
    )
    state.inner_coefficients = damp_coefficients(
        state.inner_coefficients, args.inner_radius, args.inner_fraction
    )
    return state


def evolve(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    motion = None
    if args.motion_mode == "harmonic":
        motion = create_harmonic_motion(args, rng)
        state = harmonic_state_at(motion, 0.0)
    else:
        state = initial_state(args, rng)
    frames: list[tuple[np.ndarray, np.ndarray]] = []

    gmsh.initialize()
    try:
        for step in range(args.steps):
            if args.motion_mode == "harmonic" and step > 0:
                assert motion is not None
                if args.steps > 1:
                    for microstep in range(1, args.substeps + 1):
                        progress = (step - 1 + microstep / args.substeps) / (args.steps - 1)
                        state = harmonic_state_at(motion, progress)
                        outer = evaluate_curve(
                            state.outer_coefficients, np.zeros(2), args.outer_radius,
                            args.curve_points,
                        )
                        inner = evaluate_curve(
                            state.inner_coefficients, state.inner_center,
                            args.inner_radius, args.curve_points,
                        )
                        if not valid_geometry(outer, inner, args.clearance):
                            raise RuntimeError(
                                "The harmonic path violated the containment constraint; "
                                "reduce --harmonic-amplitude or increase --substeps."
                            )
            elif args.motion_mode == "random-walk" and step > 0:
                # The output step is itself composed of accepted microsteps.
                # This checks the path, not only its endpoints.
                for _ in range(args.substeps):
                    accepted = False
                    for _ in range(args.max_retries):
                        candidate = propose_state(
                            state, rng, args.speed / args.substeps, args.outer_radius,
                            args.inner_radius, args.outer_fraction, args.inner_fraction,
                            args.outer_harmonics, args.inner_harmonics,
                        )
                        outer = evaluate_curve(
                            candidate.outer_coefficients, np.zeros(2), args.outer_radius,
                            args.curve_points,
                        )
                        inner = evaluate_curve(
                            candidate.inner_coefficients, candidate.inner_center,
                            args.inner_radius, args.curve_points,
                        )
                        if valid_geometry(outer, inner, args.clearance):
                            state = candidate
                            accepted = True
                            break
                    if not accepted:
                        raise RuntimeError(
                            "Could not find a valid evolution step; reduce --speed or increase "
                            "--clearance/--max-retries."
                        )

            # Validate the actual output geometry before handing it to Gmsh.
            outer = evaluate_curve(
                state.outer_coefficients, np.zeros(2), args.outer_radius, args.curve_points
            )
            inner = evaluate_curve(
                state.inner_coefficients, state.inner_center, args.inner_radius, args.curve_points
            )
            if not valid_geometry(outer, inner, args.clearance):
                raise RuntimeError(f"Internal error: invalid geometry at step {step}.")
            if args.video is not None:
                frames.append((outer.copy(), inner.copy()))
            write_mesh(output_dir / f"shape_{step:05d}.msh", state, args)
            if step % max(1, args.steps // 10) == 0 or step == args.steps - 1:
                print(f"[{step + 1}/{args.steps}] {output_dir / f'shape_{step:05d}.msh'}")
    finally:
        gmsh.finalize()
    if args.video is not None:
        write_video(frames, args.video, args)
        print(f"Video saved to {args.video}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--motion-mode",
        choices=("random-walk", "harmonic"),
        default="random-walk",
        help="Evolution model; random-walk preserves the original behavior.",
    )
    parser.add_argument("--steps", type=int, default=100, help="Number of mesh files to write.")
    parser.add_argument("--speed", type=float, default=0.08, help="Random-walk amplitude per output step (positive; ignored in harmonic mode).")
    parser.add_argument("--substeps", type=int, default=4, help="Internal accepted steps per output step.")
    parser.add_argument("--output-dir", type=Path, default=Path("output/shape_evolution"), help="Directory for generated meshes")
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional MP4 path for an animation of the generated evolution.",
    )
    parser.add_argument("--video-fps", type=int, default=24, help="Frames per second for --video.")
    parser.add_argument("--video-dpi", type=int, default=120, help="Resolution of --video frames.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed; omit for nondeterministic evolution")
    parser.add_argument("--outer-radius", type=float, default=1.0, help="Mean radius of the outer boundary")
    parser.add_argument("--inner-radius", type=float, default=0.32, help="Mean radius of the inner curve")
    parser.add_argument("--outer-harmonics", type=int, default=7, help="Fourier harmonics for the outer boundary")
    parser.add_argument("--inner-harmonics", type=int, default=5, help="Fourier harmonics for the inner curve")
    parser.add_argument(
        "--harmonic-cycles",
        type=float,
        default=2.0,
        help="Approximate number of sinusoidal cycles over the complete evolution.",
    )
    parser.add_argument(
        "--harmonic-amplitude",
        type=float,
        default=0.9,
        help="Fraction of the allowed radial variation used by harmonic motion.",
    )
    parser.add_argument("--outer-fraction", type=float, default=0.60, help="Minimum outer radius as a fraction of its mean radius.")
    parser.add_argument("--inner-fraction", type=float, default=0.60, help="Minimum inner radius as a fraction of its mean radius.")
    parser.add_argument("--curve-points", type=int, default=320, help="Samples used for each generated curve")
    parser.add_argument("--clearance", type=float, default=0.025, help="Required geometric gap between the curves.")
    parser.add_argument("--boundary-lc", type=float, default=0.04, help="Gmsh boundary characteristic length")
    parser.add_argument("--mesh-size", type=float, default=0.035, help="Gmsh interior characteristic length")
    parser.add_argument("--max-retries", type=int, default=100, help="Maximum attempts to generate a valid shape")
    args = parser.parse_args()
    if args.steps < 1 or args.speed <= 0 or args.substeps < 1:
        parser.error("--steps, --speed, and --substeps must be positive")
    if args.video_fps < 1 or args.video_dpi < 1:
        parser.error("--video-fps and --video-dpi must be positive")
    if args.harmonic_cycles <= 0:
        parser.error("--harmonic-cycles must be positive")
    if not 0 < args.harmonic_amplitude <= 1:
        parser.error("--harmonic-amplitude must be in (0, 1]")
    if not 0 < args.outer_fraction < 1 or not 0 < args.inner_fraction < 1:
        parser.error("--outer-fraction and --inner-fraction must be between 0 and 1")
    return args


if __name__ == "__main__":
    evolve(parse_args())
