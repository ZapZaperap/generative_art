"""Reconstruct a font glyph from Laplacian eigenmodes of a random domain."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
from shapely.affinity import scale as scale_geometry
from shapely.affinity import translate
from shapely.geometry import LineString, MultiPolygon, Polygon

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fem_solver import solve_mesh_file  # noqa: E402
from random_shape import generate_random_shape_mesh  # noqa: E402
from chladni_eigenmodes.font_utils import text_to_shapely  # noqa: E402
from chladni_eigenmodes.fem_utils import load_fem_solution_hdf5  # noqa: E402
from chladni_eigenmodes.spectral_reconstruction import (  # noqa: E402
    assemble_mass_matrix,
    area_weighted_iou,
    project_field,
    reconstruction_errors,
    reconstruct_field,
    signed_distance_to_geometry,
    solve_weighted_background_reconstruction,
    tanh_distance,
)
from chladni_eigenmodes.transient_dynamics import PointLoadEvaluator, load_modal_system  # noqa: E402
from methods.glyph_nullspace import project_background as project_glyph_background  # noqa: E402
from methods.stroke_nullspace import project_background_to_nullspace, stroke_constraint_matrix  # noqa: E402
from methods.spectral_projection import reconstruct_projection  # noqa: E402
from methods.weighted_background import reconstruct_weighted_background  # noqa: E402
from stroke_utils import sample_stroke, single_stroke_letter  # noqa: E402


def _add_geometry_outline(axis, geometry, **kwargs) -> None:
    if isinstance(geometry, LineString):
        x, y = geometry.xy
        axis.plot(x, y, **kwargs)
        return
    polygons = [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)
    for polygon in polygons:
        x, y = polygon.exterior.xy
        axis.plot(x, y, **kwargs)
        for interior in polygon.interiors:
            x, y = interior.xy
            axis.plot(x, y, **kwargs)


def _parse_counts(text: str, available: int) -> list[int]:
    try:
        counts = sorted({int(value.strip()) for value in text.split(",")})
    except ValueError as error:
        raise ValueError("--mode-counts must be a comma-separated list of integers") from error
    if not counts or any(count < 1 or count > available for count in counts):
        raise ValueError(f"mode counts must lie between 1 and {available}")
    return counts


def _parse_positive_floats(text: str, option_name: str) -> list[float]:
    try:
        values = [float(value.strip()) for value in text.split(",")]
    except ValueError as error:
        raise ValueError(f"{option_name} must be a comma-separated list of numbers") from error
    if not values or any(value <= 0 or not np.isfinite(value) for value in values):
        raise ValueError(f"{option_name} must contain only positive finite values")
    return values


def _output_stem(args: argparse.Namespace) -> str:
    """Return a descriptive stem for one reconstruction attempt."""
    target = "stroke" if args.reconstruction_method == "stroke_nullspace" else args.target_type
    return (
        f"{args.reconstruction_method}_{target}"
        f"_seed{args.seed}_modes{args.n_modes}"
    )


def _visualize_field(field: np.ndarray, visualization: str, silhouette_scale: float) -> np.ndarray:
    """Map a signed reconstruction to the selected artistic display style."""
    values = np.asarray(field, dtype=float)
    if visualization == "continuous":
        return values
    if visualization == "binary":
        return np.where(values < 0, -1.0, 1.0)
    if visualization == "silhouette":
        return np.tanh(values / silhouette_scale)
    raise ValueError(f"unknown visualization mode: {visualization}")


def _iter_polygons(geometry) -> list[Polygon]:
    return [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)


def _sample_boundary_points(geometry, count: int) -> np.ndarray:
    """Sample approximately uniformly in arc length over all glyph contours."""
    if count < 1:
        raise ValueError("boundary sample count must be positive")
    lines = []
    for polygon in _iter_polygons(geometry):
        lines.append(LineString(polygon.exterior.coords))
        lines.extend(LineString(interior.coords) for interior in polygon.interiors)
    lengths = np.asarray([line.length for line in lines], dtype=float)
    if not len(lines) or np.sum(lengths) <= 0:
        raise ValueError("glyph has no measurable boundary")
    allocations = np.maximum(2, np.rint(count * lengths / np.sum(lengths)).astype(int))
    samples = []
    for line, allocation in zip(lines, allocations):
        samples.extend(
            np.asarray(line.interpolate(index * line.length / allocation).coords[0])
            for index in range(int(allocation))
        )
    return np.asarray(samples, dtype=float)


def _nullspace_field(
    system,
    evaluator: PointLoadEvaluator,
    glyph,
    mode_count: int,
    constraint_points: int,
    tolerance: float,
    background_coefficients: np.ndarray,
    amplitude: float,
):
    points = _sample_boundary_points(glyph, constraint_points)
    constraint_matrix = np.vstack(
        [evaluator.modal_values(point, system.eigenvectors[:mode_count]) for point in points]
    )
    coefficients, field, _, singular_values = project_glyph_background(
        constraint_matrix,
        system.eigenvectors[:mode_count],
        background_coefficients,
        tolerance=tolerance,
        amplitude=amplitude,
    )
    scale = max(float(singular_values[0]), np.finfo(float).eps) if len(singular_values) else 1.0
    rank = int(np.count_nonzero(singular_values > tolerance * scale))
    nullity = mode_count - rank
    residual = float(np.max(np.abs(constraint_matrix @ coefficients)))
    dense_points = _sample_boundary_points(glyph, max(100, 4 * constraint_points))
    dense_matrix = np.vstack(
        [evaluator.modal_values(point, system.eigenvectors[:mode_count]) for point in dense_points]
    )
    dense_residual = float(np.max(np.abs(dense_matrix @ coefficients)))
    return field, coefficients, nullity, singular_values, residual, dense_residual


def _stroke_nullspace_field(
    system,
    stroke: LineString,
    mode_count: int,
    constraint_points: int,
    tolerance: float,
    background_coefficients: np.ndarray,
    amplitude: float,
):
    evaluator = PointLoadEvaluator(system.points, system.triangles)
    sampled_points = sample_stroke(stroke, constraint_points)
    matrix = stroke_constraint_matrix(
        evaluator, sampled_points, system.eigenvectors[:mode_count]
    )
    result = project_background_to_nullspace(
        matrix,
        system.eigenvectors[:mode_count],
        background_coefficients[:mode_count],
        tolerance=tolerance,
        amplitude=amplitude,
    )
    dense_points = sample_stroke(stroke, max(100, 4 * constraint_points))
    dense_matrix = stroke_constraint_matrix(
        evaluator, dense_points, system.eigenvectors[:mode_count]
    )
    result["dense_residual"] = float(np.max(np.abs(dense_matrix @ result["coefficients"])))
    result["constraint_points"] = sampled_points
    return result


def _boundary_coordinates(geometry) -> np.ndarray:
    polygons = [geometry] if isinstance(geometry, Polygon) else list(geometry.geoms)
    coordinates: list[tuple[float, float]] = []
    for polygon in polygons:
        coordinates.extend((float(x), float(y)) for x, y in polygon.exterior.coords)
        for interior in polygon.interiors:
            coordinates.extend((float(x), float(y)) for x, y in interior.coords)
    return np.asarray(coordinates, dtype=float)


def _place_glyph_in_domain(geometry, system, requested_center, requested_size):
    """Place a glyph without putting its boundary outside the FEM triangles."""
    min_x, min_y, max_x, max_y = geometry.bounds
    base_size = max(max_x - min_x, max_y - min_y)
    normalized = scale_geometry(
        geometry,
        xfact=requested_size / base_size,
        yfact=requested_size / base_size,
        origin=(0, 0),
    )
    normalized = translate(
        normalized,
        xoff=-normalized.centroid.x,
        yoff=-normalized.centroid.y,
    )
    boundary = PointLoadEvaluator(system.points, system.triangles)
    requested = np.asarray(requested_center, dtype=float)
    # Mesh vertices are reliable candidate centers and are sorted by proximity
    # so a fallback stays close to the user's requested position.
    candidate_centers = np.asarray(system.points)[:: max(1, len(system.points) // 4000)]
    candidate_centers = np.vstack((requested, candidate_centers))
    candidate_centers = candidate_centers[np.argsort(np.linalg.norm(candidate_centers - requested, axis=1))]
    for fraction in np.linspace(1.0, 0.45, 12):
        candidate = scale_geometry(normalized, xfact=fraction, yfact=fraction, origin=(0, 0))
        for center in candidate_centers:
            placed = translate(candidate, xoff=center[0], yoff=center[1])
            if all(
                _point_is_inside_fem(boundary, coordinate)
                for coordinate in _boundary_coordinates(placed)
            ):
                if not np.allclose(center, requested) or fraction < 0.999:
                    print(
                        "Adjusted glyph placement to remain inside the FEM domain: "
                        f"center=({center[0]:.4g}, {center[1]:.4g}), "
                        f"size={requested_size * fraction:.4g}"
                    )
                return placed
    raise ValueError(
        "Could not place the glyph fully inside the generated FEM domain. "
        "Try a smaller --letter-size or a different --letter-center/--seed."
    )


def _place_stroke_in_domain(stroke: LineString, system, requested_center) -> LineString:
    """Center a stroke and reduce it if necessary to fit inside the FEM mesh."""
    normalized = translate(
        stroke,
        xoff=-stroke.centroid.x,
        yoff=-stroke.centroid.y,
    )
    evaluator = PointLoadEvaluator(system.points, system.triangles)
    requested = np.asarray(requested_center, dtype=float)
    for fraction in np.linspace(1.0, 0.45, 12):
        candidate = scale_geometry(normalized, xfact=fraction, yfact=fraction, origin=(0, 0))
        placed = translate(candidate, xoff=requested[0], yoff=requested[1])
        if all(_point_is_inside_fem(evaluator, coordinate) for coordinate in placed.coords):
            if fraction < 0.999:
                print(f"Adjusted stroke scale to remain inside the FEM domain: factor={fraction:.3g}")
            return placed
    raise ValueError("Could not place the single-stroke letter inside the FEM domain")


def _point_is_inside_fem(evaluator: PointLoadEvaluator, coordinate: tuple[float, float]) -> bool:
    try:
        evaluator.barycentric_weights(np.asarray(coordinate, dtype=float))
    except ValueError:
        return False
    return True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example:\n"
            "  python main.py --letter S --seed 42 --n-modes 120 "
            "--mode-counts 5,10,20,40,80,120\n\n"
            "The letter is a target scalar field, not a hole in the FEM domain. "
            "The FEM boundary is the random shape generated for this run."
        ),
    )
    domain = parser.add_argument_group("random FEM domain")
    domain.add_argument("--seed", type=int, default=42, help="Random seed for reproducible outer boundary")
    domain.add_argument("--mesh-size", type=float, default=0.06, help="Gmsh characteristic mesh size")
    domain.add_argument("--outer-radius", type=float, default=1.0, help="Mean radius of the random outer boundary")
    domain.add_argument("--domain-scale", type=float, default=1.5, help="Scale the random FEM domain relative to the target glyph")
    domain.add_argument("--outer-harmonics", type=int, default=7, help="Number of outer-boundary Fourier harmonics")
    domain.add_argument("--outer-noise", type=float, default=0.25, help="Relative outer-boundary harmonic amplitude")
    domain.add_argument("--with-hole", action="store_true", help="Add the optional central random hole")
    domain.add_argument("--hole-min-radius", type=float, default=0.25, help="Minimum optional hole radius")
    domain.add_argument("--hole-max-radius", type=float, default=0.40, help="Maximum optional hole radius")

    glyph = parser.add_argument_group("target glyph")
    glyph.add_argument("--letter", default="S", help="Uppercase or arbitrary glyph/text to reconstruct")
    glyph.add_argument("--font", default=None, help="Matplotlib font family or path to a font file")
    glyph.add_argument("--letter-size", type=float, default=1.1, help="Maximum glyph dimension after scaling")
    glyph.add_argument("--letter-center", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"), help="Glyph center in domain coordinates")
    glyph.add_argument("--x-scale", type=float, default=1.0, help="Horizontal glyph advance scale")

    spectral = parser.add_argument_group("spectral reconstruction")
    spectral.add_argument("--n-modes", type=int, default=120, help="Number of FEM eigenmodes to compute and retain")
    spectral.add_argument("--mode-counts", default="5,10,20,40,80,120", help="Comma-separated mode counts for the comparison figure")
    spectral.add_argument("--modes-per-frame", type=int, default=5, help="Modes added between successive animation frames")
    spectral.add_argument("--target-type", choices=("signed_distance", "tanh_distance"), default="tanh_distance", help="Target field used for spectral projection")
    spectral.add_argument("--transition-alpha", type=float, default=0.1, help="Tanh transition width as a fraction of letter height")
    spectral.add_argument("--transition-alphas", default="0.05,0.1,0.2", help="Transition widths for the fixed-mode comparison")
    spectral.add_argument("--transition-comparison-modes", type=int, default=None, help="Mode count for the transition-width comparison; defaults to the largest --mode-counts value")
    spectral.add_argument("--visualization", choices=("continuous", "binary", "silhouette"), default="silhouette", help="Reconstruction display style")
    spectral.add_argument("--silhouette-scale", type=float, default=0.2, help="Scale of the smooth silhouette mapping")
    spectral.add_argument("--reconstruction-method", choices=("projection", "random_background", "nullspace", "stroke_nullspace"), default="projection", help="Spectral reconstruction method")
    spectral.add_argument("--background-sigma", type=float, default=0.15, help="Letter-height fraction controlling the boundary weight width")
    spectral.add_argument("--background-lambda", type=float, default=1.0, help="Background penalty for the optimized field")
    spectral.add_argument("--background-amplitude", type=float, default=0.5, help="Peak amplitude of the random eigenmode background")
    spectral.add_argument("--background-seed", type=int, default=None, help="Seed for random background coefficients; defaults to --seed")
    spectral.add_argument("--lambda-start", type=float, default=10.0, help="Starting lambda for the random-background animation")
    spectral.add_argument("--lambda-end", type=float, default=0.05, help="Ending lambda for the random-background animation")
    spectral.add_argument("--regularization", type=float, default=1e-10, help="Normal-equation regularization for random-background reconstruction")
    spectral.add_argument("--nullspace-constraint-points", type=int, default=24, help="Boundary samples used for nullspace constraints")
    spectral.add_argument("--nullspace-tolerance", type=float, default=1e-8, help="Relative SVD tolerance for nullspace rank")
    spectral.add_argument("--constraint-point-counts", default="8,16,32,64", help="Constraint counts for the nullspace comparison")
    spectral.add_argument("--constraint-comparison-modes", type=int, default=None, help="Mode count for the nullspace constraint comparison")
    spectral.add_argument("--stroke-letter", default="S", help="Single-stroke letter; initially only S is supported")
    spectral.add_argument("--stroke-scale", type=float, default=1.0, help="Scale of the single-stroke letter path")
    spectral.add_argument("--stroke-width", type=float, default=0.035, help="Width of the auxiliary filled target used for diagnostics")
    spectral.add_argument("--stroke-constraint-points", type=int, default=24, help="Number of single-stroke constraint points")
    spectral.add_argument("--stroke-background-seed", type=int, default=None, help="Seed for the single-stroke background")
    spectral.add_argument("--stroke-background-amplitude", type=float, default=0.5, help="Amplitude of the single-stroke background")
    spectral.add_argument("--stroke-constraint-tolerance", type=float, default=1e-8, help="SVD tolerance for single-stroke constraints")
    spectral.add_argument("--stroke-background-variation", action="store_true", help="Vary the random background while retaining stroke constraints")

    output = parser.add_argument_group("output")
    output.add_argument("--output-dir", type=Path, default=Path("spectral_reconstruction/output"), help="Directory for all generated files")
    output.add_argument("--video", type=Path, default=None, help="Animation path; defaults to a method-labelled filename")
    output.add_argument("--comparison", type=Path, default=None, help="Comparison figure path; defaults to a method-labelled filename")
    output.add_argument("--error-plot", type=Path, default=None, help="Relative L2 error plot path; defaults to a method-labelled filename")
    output.add_argument("--quality-plot", type=Path, default=None, help="L2 error and IoU quality plot path; defaults to a method-labelled filename")
    output.add_argument("--transition-comparison", type=Path, default=None, help="Transition-width comparison figure path; defaults to a method-labelled filename")
    output.add_argument("--constraint-comparison", type=Path, default=None, help="Nullspace constraint-count comparison figure path; defaults to a method-labelled filename")
    output.add_argument("--fps", type=int, default=12, help="Animation frame rate")
    output.add_argument("--dpi", type=int, default=140, help="Figure and animation resolution")
    output.add_argument("--colormap", default="RdBu_r", help="Diverging Matplotlib colormap")
    output.add_argument("--show-field", action=argparse.BooleanOptionalAction, default=True, help="Show the reconstruction field")
    output.add_argument("--show-target", action=argparse.BooleanOptionalAction, default=False, help="Show the target glyph outline as a reference")
    output.add_argument("--show-contours", action=argparse.BooleanOptionalAction, default=False, help="Show zero-contour overlays")
    output.add_argument("--show-mesh", action=argparse.BooleanOptionalAction, default=False, help="Show the FEM mesh in the comparison figure")
    output.add_argument("--absolute-square", action="store_true", help="Display the absolute square of each reconstructed field")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if (
        args.n_modes < 1
        or args.modes_per_frame < 1
        or args.mesh_size <= 0
        or args.letter_size <= 0
        or args.domain_scale <= 0
        or args.transition_alpha <= 0
        or args.silhouette_scale <= 0
        or args.background_sigma <= 0
        or args.background_lambda < 0
        or args.background_amplitude < 0
        or args.lambda_start < 0
        or args.lambda_end < 0
        or args.regularization < 0
        or args.nullspace_constraint_points < 1
        or args.nullspace_tolerance <= 0
        or args.stroke_scale <= 0
        or args.stroke_width <= 0
        or args.stroke_constraint_points < 2
        or args.stroke_background_amplitude < 0
        or args.stroke_constraint_tolerance <= 0
    ):
        parser.error("reconstruction scales and counts must be positive; penalties may be zero")
    if args.fps < 1 or args.dpi < 1:
        parser.error("fps and dpi must be positive")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = _output_stem(args)
    mesh_path = output_dir / f"{stem}_domain.msh"
    fem_path = output_dir / f"{stem}_domain_fem.h5"
    comparison_path = args.comparison or output_dir / f"{stem}_comparison.png"
    error_path = args.error_plot or output_dir / f"{stem}_reconstruction_error.png"
    quality_path = args.quality_plot or output_dir / f"{stem}_reconstruction_quality.png"
    transition_path = args.transition_comparison or output_dir / f"{stem}_transition_comparison.png"
    constraint_path = args.constraint_comparison or output_dir / f"{stem}_constraint_comparison.png"
    video_path = args.video or output_dir / f"{stem}_animation.mp4"

    print("Generating random FEM domain...")
    generate_random_shape_mesh(
        mesh_path,
        outer_r_mean=args.outer_radius * args.domain_scale,
        outer_n_harmonics=args.outer_harmonics,
        outer_noise_strength=args.outer_noise,
        with_hole=args.with_hole,
        inner_hole_min_radius=args.hole_min_radius * args.domain_scale,
        inner_hole_max_radius=args.hole_max_radius * args.domain_scale,
        mesh_char_length=args.mesh_size,
        seed=args.seed,
    )
    print("Solving FEM eigenproblem...")
    solve_mesh_file(mesh_path, args.n_modes, output_dir=output_dir)
    if not fem_path.exists():
        raise AssertionError(f"expected FEM output was not created: {fem_path}")

    system = load_modal_system(fem_path, args.n_modes)
    stroke = None
    glyph = text_to_shapely(args.letter, font=args.font, size=1.0, x_scale=args.x_scale)
    if args.reconstruction_method == "stroke_nullspace":
        stroke = single_stroke_letter(
            args.stroke_letter,
            scale=args.stroke_scale * args.letter_size,
        )
        stroke = _place_stroke_in_domain(stroke, system, args.letter_center)
        glyph = stroke.buffer(args.stroke_width * args.letter_size, cap_style=2, join_style=2)
    else:
        glyph = _place_glyph_in_domain(glyph, system, args.letter_center, args.letter_size)
    target_geometry = stroke if stroke is not None else glyph

    signed_distance = signed_distance_to_geometry(system.points, glyph)
    letter_height = max(float(glyph.bounds[3] - glyph.bounds[1]), np.finfo(float).eps)
    transition_alphas = _parse_positive_floats(args.transition_alphas, "--transition-alphas")
    epsilon = args.transition_alpha * letter_height
    target = (
        signed_distance
        if args.target_type == "signed_distance"
        else tanh_distance(signed_distance, epsilon)
    )
    mass_matrix = assemble_mass_matrix(system)
    counts = _parse_counts(args.mode_counts, args.n_modes)
    nullspace_dimensions = []
    nullspace_constraint_residuals = []
    nullspace_dense_residuals = []
    if args.reconstruction_method == "random_background":
        background_rng = np.random.default_rng(
            args.seed if args.background_seed is None else args.background_seed
        )
        background_coefficients = background_rng.normal(size=args.n_modes)
        background = background_coefficients @ system.eigenvectors
        background_peak = max(float(np.max(np.abs(background))), np.finfo(float).eps)
        background *= args.background_amplitude / background_peak
        sigma = args.background_sigma * letter_height
        letter_weight = np.exp(-0.5 * (signed_distance / sigma) ** 2)
        reconstructions = reconstruct_weighted_background(
            system.eigenvectors,
            mass_matrix,
            target,
            background,
            letter_weight,
            args.background_lambda,
            counts,
            regularization=args.regularization,
        )
        coefficients = None
    elif args.reconstruction_method == "nullspace":
        background_rng = np.random.default_rng(
            args.seed if args.background_seed is None else args.background_seed
        )
        background_coefficients = background_rng.normal(size=args.n_modes)
        background = background_coefficients @ system.eigenvectors
        background_peak = max(float(np.max(np.abs(background))), np.finfo(float).eps)
        background *= args.background_amplitude / background_peak
        valid_counts = []
        fields = []
        for count in counts:
            try:
                field, _, nullity, singular_values, residual, dense_residual = _nullspace_field(
                    system,
                    PointLoadEvaluator(system.points, system.triangles),
                    glyph,
                    count,
                    args.nullspace_constraint_points,
                    args.nullspace_tolerance,
                    background_coefficients,
                    args.background_amplitude,
                )
            except ValueError as error:
                print(f"Skipping nullspace reconstruction at {count} modes: {error}")
                continue
            print(
                f"Nullspace: modes={count}, constraints={args.nullspace_constraint_points}, "
                f"rank={count - nullity}, dimension={nullity}, "
                f"smallest_singular_value={singular_values[-1]:.3g}, "
                f"residual={residual:.3g}, dense_residual={dense_residual:.3g}"
            )
            valid_counts.append(count)
            fields.append(field)
            nullspace_dimensions.append(nullity)
            nullspace_constraint_residuals.append(residual)
            nullspace_dense_residuals.append(dense_residual)
        if not fields:
            parser.error("no requested mode count has a nontrivial nullspace; increase --n-modes or reduce --nullspace-constraint-points")
        counts = valid_counts
        reconstructions = np.asarray(fields)
        coefficients = None
    elif args.reconstruction_method == "stroke_nullspace":
        stroke_rng = np.random.default_rng(
            args.seed if args.stroke_background_seed is None else args.stroke_background_seed
        )
        background_coefficients = stroke_rng.normal(size=args.n_modes)
        background = background_coefficients @ system.eigenvectors
        background_peak = max(float(np.max(np.abs(background))), np.finfo(float).eps)
        background *= args.stroke_background_amplitude / background_peak
        valid_counts = []
        fields = []
        stroke_results = {}
        for count in counts:
            try:
                result = _stroke_nullspace_field(
                    system,
                    stroke,
                    count,
                    args.stroke_constraint_points,
                    args.stroke_constraint_tolerance,
                    background_coefficients,
                    args.stroke_background_amplitude,
                )
            except ValueError as error:
                print(f"Skipping stroke nullspace reconstruction at {count} modes: {error}")
                continue
            print(
                f"Stroke nullspace: modes={count}, constraints={args.stroke_constraint_points}, "
                f"rank={result['rank']}, dimension={result['nullity']}, "
                f"residual={result['residual']:.3g}, dense_residual={result['dense_residual']:.3g}"
            )
            valid_counts.append(count)
            fields.append(result["field"])
            stroke_results[count] = result
            nullspace_dimensions.append(result["nullity"])
            nullspace_constraint_residuals.append(result["residual"])
            nullspace_dense_residuals.append(result["dense_residual"])
        if not fields:
            parser.error("no requested mode count has a nontrivial stroke nullspace; increase --n-modes or reduce --stroke-constraint-points")
        counts = valid_counts
        reconstructions = np.asarray(fields)
        coefficients = None
    else:
        coefficients, reconstructions = reconstruct_projection(
            system.eigenvectors, mass_matrix, target, counts
        )
        background = None
        background_coefficients = None
    errors = reconstruction_errors(target, reconstructions, mass_matrix)
    ious = area_weighted_iou(target, reconstructions, system.points, system.triangles)
    signed_coefficients = project_field(system.eigenvectors, mass_matrix, signed_distance)
    signed_reconstructions = np.array(
        [reconstruct_field(system.eigenvectors, signed_coefficients, count) for count in counts]
    )
    signed_errors = reconstruction_errors(signed_distance, signed_reconstructions, mass_matrix)
    signed_ious = area_weighted_iou(
        signed_distance, signed_reconstructions, system.points, system.triangles
    )
    spectral_data = dict(
        target=target,
        signed_distance=signed_distance,
        coefficients=coefficients,
        mode_counts=np.asarray(counts),
        errors=errors,
        ious=ious,
        signed_errors=signed_errors,
        signed_ious=signed_ious,
        target_type=args.target_type,
        transition_alpha=args.transition_alpha,
        reconstruction_method=args.reconstruction_method,
        nullspace_dimensions=np.asarray(nullspace_dimensions),
        nullspace_constraint_residuals=np.asarray(nullspace_constraint_residuals),
        nullspace_dense_residuals=np.asarray(nullspace_dense_residuals),
    )
    if background is not None:
        spectral_data.update(
            background=background,
            background_coefficients=background_coefficients,
        )
    data_path = output_dir / f"{stem}_spectral_data.npz"
    np.savez(data_path, **spectral_data)

    points = system.points
    triangulation = mtri.Triangulation(points[:, 0], points[:, 1], system.triangles)
    displayed_target = _visualize_field(target, args.visualization, args.silhouette_scale)
    displayed_reconstructions = np.array(
        [_visualize_field(field, args.visualization, args.silhouette_scale) for field in reconstructions]
    )
    if args.absolute_square:
        displayed_target = np.abs(displayed_target) ** 2
        displayed_reconstructions = np.abs(displayed_reconstructions) ** 2
    displayed_background = None
    if background is not None:
        displayed_background = _visualize_field(background, args.visualization, args.silhouette_scale)
        if args.absolute_square:
            displayed_background = np.abs(displayed_background) ** 2
    display_values = [displayed_target, displayed_reconstructions]
    if displayed_background is not None:
        display_values.append(displayed_background)
    display_limit = max(
        float(np.max(np.abs(np.vstack(display_values)))),
        np.finfo(float).eps,
    )
    field_norm = Normalize(vmin=0.0, vmax=display_limit) if args.absolute_square else Normalize(vmin=-display_limit, vmax=display_limit)
    binary_cmap = ListedColormap(("#f4ead5", "#19324d"))
    binary_norm = BoundaryNorm((-1.5, 0.0, 1.5), binary_cmap.N)
    display_cmap = binary_cmap if args.visualization == "binary" else plt.get_cmap(args.colormap)
    display_norm = binary_norm if args.visualization == "binary" else field_norm
    n_columns = 3
    n_panels = 2 + len(counts) if displayed_background is not None else 1 + len(counts)
    n_rows = int(np.ceil(n_panels / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(14, 4.5 * n_rows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    target_axis = axes[0]
    if displayed_background is not None:
        axes[0].tripcolor(
            triangulation, displayed_background, cmap=display_cmap, norm=display_norm, shading="flat"
        )
        axes[0].set_title("Random eigenmode background")
        target_axis = axes[1]
    target_axis.tripcolor(
        triangulation, displayed_target, cmap=display_cmap, norm=display_norm, shading="flat"
    )
    if args.show_mesh:
        target_axis.triplot(triangulation, color="0.45", linewidth=0.25)
    if args.show_target:
        _add_geometry_outline(target_axis, target_geometry, color="black", linewidth=1.5)
    target_title = args.target_type
    if args.target_type == "tanh_distance":
        target_title += f" (α={args.transition_alpha:g})"
    target_axis.set_title(f"Target: {target_title}")
    reconstruction_axes = axes[2:] if displayed_background is not None else axes[1:]
    for axis, count, signed_field, field in zip(
        reconstruction_axes, counts, reconstructions, displayed_reconstructions
    ):
        axis.tripcolor(triangulation, field, cmap=display_cmap, norm=display_norm, shading="flat")
        if args.show_contours and np.min(signed_field) <= 0 <= np.max(signed_field):
            axis.tricontour(triangulation, signed_field, levels=[0], colors="black", linewidths=1.5)
        if args.show_target:
            _add_geometry_outline(axis, target_geometry, color="white", linewidth=0.8)
        axis.set_title(f"{count} modes")
    for axis in axes:
        axis.set_aspect("equal")
        axis.set_xlim(points[:, 0].min(), points[:, 0].max())
        axis.set_ylim(points[:, 1].min(), points[:, 1].max())
        axis.set_axis_off()
    for axis in axes[n_panels:]:
        axis.set_visible(False)
    figure.savefig(comparison_path, dpi=args.dpi)
    plt.close(figure)

    error_figure, error_axis = plt.subplots(figsize=(6, 4))
    error_axis.plot(counts, errors, "o-")
    error_axis.set(xlabel="Number of modes", ylabel="Relative mass-weighted L2 error", title="Spectral reconstruction error")
    error_axis.grid(True, alpha=0.3)
    error_figure.tight_layout()
    error_figure.savefig(error_path, dpi=args.dpi)
    plt.close(error_figure)

    quality_figure, quality_axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    quality_axes[0].plot(counts, signed_errors, "o--", label="signed-distance target")
    quality_axes[0].plot(counts, errors, "o-", label=args.target_type)
    quality_axes[0].set(xlabel="Number of modes", ylabel="Relative mass-weighted L2 error")
    quality_axes[0].grid(True, alpha=0.3)
    quality_axes[0].legend()
    quality_axes[1].plot(counts, signed_ious, "o--", label="signed-distance target")
    quality_axes[1].plot(counts, ious, "o-", label=args.target_type)
    quality_axes[1].set(xlabel="Number of modes", ylabel="Area-weighted negative-region IoU")
    quality_axes[1].set_ylim(0.0, 1.0)
    quality_axes[1].grid(True, alpha=0.3)
    quality_axes[1].legend()
    quality_figure.savefig(quality_path, dpi=args.dpi)
    plt.close(quality_figure)

    transition_count = args.transition_comparison_modes or max(counts)
    if not 1 <= transition_count <= args.n_modes:
        parser.error("transition-comparison-modes must be between 1 and n-modes")
    transition_targets = np.array(
        [tanh_distance(signed_distance, alpha * letter_height) for alpha in transition_alphas]
    )
    transition_fields = np.array(
        [
            reconstruct_field(
                system.eigenvectors,
                project_field(system.eigenvectors, mass_matrix, transition_target),
                transition_count,
            )
            for transition_target in transition_targets
        ]
    )
    transition_display = np.array(
        [_visualize_field(field, args.visualization, args.silhouette_scale) for field in transition_fields]
    )
    transition_target_display = np.array(
        [_visualize_field(field, args.visualization, args.silhouette_scale) for field in transition_targets]
    )
    if args.absolute_square:
        transition_display = np.abs(transition_display) ** 2
        transition_target_display = np.abs(transition_target_display) ** 2
    transition_limit = max(
        float(np.max(np.abs(np.vstack((transition_display, transition_target_display))))),
        np.finfo(float).eps,
    )
    transition_norm = BoundaryNorm((-1.5, 0.0, 1.5), binary_cmap.N) if args.visualization == "binary" else (
        Normalize(vmin=0.0, vmax=transition_limit)
        if args.absolute_square
        else Normalize(vmin=-transition_limit, vmax=transition_limit)
    )
    transition_figure, transition_axes = plt.subplots(
        len(transition_alphas), 2,
        figsize=(10, 4 * len(transition_alphas)),
        squeeze=False,
        constrained_layout=True,
    )
    for row, (alpha, target_field, reconstruction_field) in enumerate(
        zip(transition_alphas, transition_target_display, transition_display)
    ):
        transition_axes[row, 0].tripcolor(
            triangulation, target_field, cmap=display_cmap, norm=transition_norm, shading="flat"
        )
        transition_axes[row, 1].tripcolor(
            triangulation, reconstruction_field, cmap=display_cmap, norm=transition_norm, shading="flat"
        )
        transition_axes[row, 0].set_title(f"Target, α={alpha:g}")
        transition_axes[row, 1].set_title(f"{transition_count} modes, α={alpha:g}")
        for axis in transition_axes[row]:
            axis.set_aspect("equal")
            axis.set_xlim(points[:, 0].min(), points[:, 0].max())
            axis.set_ylim(points[:, 1].min(), points[:, 1].max())
            axis.set_axis_off()
            if args.show_target:
                _add_geometry_outline(axis, target_geometry, color="white", linewidth=0.8)
    transition_figure.savefig(transition_path, dpi=args.dpi)
    plt.close(transition_figure)

    if args.reconstruction_method in ("nullspace", "stroke_nullspace"):
        try:
            constraint_counts = sorted(
                {
                    int(value.strip())
                    for value in args.constraint_point_counts.split(",")
                }
            )
        except ValueError as error:
            raise ValueError("--constraint-point-counts must be comma-separated integers") from error
        if not constraint_counts or any(value < 1 for value in constraint_counts):
            parser.error("constraint-point-counts must contain positive integers")
        comparison_count = args.constraint_comparison_modes or max(counts)
        if not 1 <= comparison_count <= args.n_modes:
            parser.error("constraint-comparison-modes must be between 1 and n-modes")
        constraint_figure, constraint_axes = plt.subplots(
            1,
            len(constraint_counts),
            figsize=(4.5 * len(constraint_counts), 4.5),
            squeeze=False,
            constrained_layout=True,
        )
        evaluator = PointLoadEvaluator(system.points, system.triangles)
        for axis, point_count in zip(constraint_axes[0], constraint_counts):
            try:
                if args.reconstruction_method == "stroke_nullspace":
                    result = _stroke_nullspace_field(
                        system,
                        stroke,
                        comparison_count,
                        point_count,
                        args.stroke_constraint_tolerance,
                        background_coefficients,
                        args.stroke_background_amplitude,
                    )
                    field = result["field"]
                    nullity = result["nullity"]
                    dense_residual = result["dense_residual"]
                else:
                    field, _, nullity, _, residual, dense_residual = _nullspace_field(
                        system,
                        evaluator,
                        glyph,
                        comparison_count,
                        point_count,
                        args.nullspace_tolerance,
                        background_coefficients,
                        args.background_amplitude,
                    )
                display = _visualize_field(field, args.visualization, args.silhouette_scale)
                if args.absolute_square:
                    display = np.abs(display) ** 2
                axis.tripcolor(
                    triangulation,
                    display,
                    cmap=display_cmap,
                    norm=display_norm,
                    shading="flat",
                )
                axis.set_title(
                    f"{point_count} constraints\nnullity={nullity}, "
                    f"dense res.={dense_residual:.2g}"
                )
            except ValueError as error:
                axis.text(0.5, 0.5, str(error), ha="center", va="center", wrap=True)
                axis.set_title(f"{point_count} constraints")
            axis.set_aspect("equal")
            axis.set_xlim(points[:, 0].min(), points[:, 0].max())
            axis.set_ylim(points[:, 1].min(), points[:, 1].max())
            axis.set_axis_off()
            if args.show_target:
                _add_geometry_outline(axis, target_geometry, color="white", linewidth=0.8)
        constraint_figure.savefig(constraint_path, dpi=args.dpi)
        plt.close(constraint_figure)

    frame_counts = list(range(args.modes_per_frame, args.n_modes + 1, args.modes_per_frame))
    if frame_counts[-1] != args.n_modes:
        frame_counts.append(args.n_modes)
    if args.reconstruction_method == "random_background":
        animation_lambdas = np.linspace(
            args.lambda_start, args.lambda_end, len(frame_counts)
        )
        frame_signed_fields = np.array(
            [
                solve_weighted_background_reconstruction(
                    system.eigenvectors,
                    mass_matrix,
                    target,
                    background,
                    letter_weight,
                    float(background_lambda),
                    n_modes=args.n_modes,
                    regularization=args.regularization,
                )
                for background_lambda in animation_lambdas
            ]
        )
    elif args.reconstruction_method == "nullspace":
        animation_lambdas = None
        animation_fields = []
        animation_counts = []
        evaluator = PointLoadEvaluator(system.points, system.triangles)
        for count in frame_counts:
            try:
                field, _, nullity, singular_values, residual, dense_residual = _nullspace_field(
                    system,
                    evaluator,
                    glyph,
                    count,
                    args.nullspace_constraint_points,
                    args.nullspace_tolerance,
                    background_coefficients,
                    args.background_amplitude,
                )
            except ValueError as error:
                print(f"Skipping animation frame at {count} modes: {error}")
                continue
            print(
                f"Nullspace animation: modes={count}, dimension={nullity}, "
                f"residual={residual:.3g}, dense_residual={dense_residual:.3g}"
            )
            animation_counts.append(count)
            animation_fields.append(field)
        if not animation_fields:
            parser.error("could not construct any nontrivial nullspace animation frame")
        frame_counts = animation_counts
        frame_signed_fields = np.asarray(animation_fields)
    elif args.reconstruction_method == "stroke_nullspace":
        animation_lambdas = None
        animation_fields = []
        animation_counts = []
        variation_rng = np.random.default_rng(
            args.seed if args.stroke_background_seed is None else args.stroke_background_seed
        )
        for count in frame_counts:
            frame_background = (
                variation_rng.normal(size=args.n_modes)
                if args.stroke_background_variation
                else background_coefficients
            )
            try:
                result = _stroke_nullspace_field(
                    system,
                    stroke,
                    count,
                    args.stroke_constraint_points,
                    args.stroke_constraint_tolerance,
                    frame_background,
                    args.stroke_background_amplitude,
                )
            except ValueError as error:
                print(f"Skipping stroke animation frame at {count} modes: {error}")
                continue
            print(
                f"Stroke nullspace animation: modes={count}, dimension={result['nullity']}, "
                f"dense_residual={result['dense_residual']:.3g}"
            )
            animation_counts.append(count)
            animation_fields.append(result["field"])
        if not animation_fields:
            parser.error("could not construct any nontrivial stroke nullspace animation frame")
        frame_counts = animation_counts
        frame_signed_fields = np.asarray(animation_fields)
    else:
        animation_lambdas = None
        frame_signed_fields = np.array(
            [reconstruct_field(system.eigenvectors, coefficients, count) for count in frame_counts]
        )
    frame_fields = np.array(
        [_visualize_field(field, args.visualization, args.silhouette_scale) for field in frame_signed_fields]
    )
    if args.absolute_square:
        frame_fields = np.abs(frame_fields) ** 2
    animation_limit = max(float(np.max(np.abs(frame_fields))), np.finfo(float).eps)
    animation_norm = BoundaryNorm((-1.5, 0.0, 1.5), binary_cmap.N) if args.visualization == "binary" else (
        Normalize(vmin=0.0, vmax=animation_limit)
        if args.absolute_square
        else Normalize(vmin=-animation_limit, vmax=animation_limit)
    )
    figure, axis = plt.subplots(figsize=(7, 7))
    colorbar = None

    def draw(frame: int) -> None:
        nonlocal colorbar
        axis.clear()
        if args.show_field:
            contour = axis.tripcolor(triangulation, frame_fields[frame], cmap=display_cmap, norm=animation_norm, shading="flat")
            if colorbar is None:
                label = "absolute-square reconstruction" if args.absolute_square else "reconstructed signed distance"
                colorbar = figure.colorbar(contour, ax=axis, label=label)
        if args.show_contours and np.min(frame_signed_fields[frame]) <= 0 <= np.max(frame_signed_fields[frame]):
            axis.tricontour(
                triangulation,
                frame_signed_fields[frame],
                levels=[0],
                colors="black",
                linewidths=2.0,
            )
        if args.show_target:
            _add_geometry_outline(axis, target_geometry, color="white", linewidth=1.0)
        axis.set_aspect("equal")
        axis.set_xlim(points[:, 0].min(), points[:, 0].max())
        axis.set_ylim(points[:, 1].min(), points[:, 1].max())
        axis.set_axis_off()
        if animation_lambdas is None:
            axis.set_title(f"Spectral reconstruction: {frame_counts[frame]} modes")
        else:
            axis.set_title(f"Random-background reconstruction: λ={animation_lambdas[frame]:.3g}")

    animation = FuncAnimation(figure, draw, frames=len(frame_counts), blit=False)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    if video_path.suffix.lower() == ".gif":
        animation.save(video_path, writer=PillowWriter(fps=args.fps), dpi=args.dpi)
    else:
        animation.save(video_path, writer=FFMpegWriter(fps=args.fps), dpi=args.dpi)
    plt.close(figure)
    print(f"Saved comparison figure to {comparison_path}")
    print(f"Saved error plot to {error_path}")
    print(f"Saved quality plot to {quality_path}")
    print(f"Saved transition comparison to {transition_path}")
    if args.reconstruction_method in ("nullspace", "stroke_nullspace"):
        print(f"Saved constraint comparison to {constraint_path}")
    print(f"Saved reconstruction animation to {video_path}")
    print(f"Saved spectral data to {data_path}")


if __name__ == "__main__":
    main()
