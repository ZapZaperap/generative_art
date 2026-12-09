"""Overdamped stochastic particles coupled to a stored vibration field."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

import h5py
import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy, covers, get_coordinates, linestrings, points, prepare, shortest_line
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from vibration_fields.evaluator import VibrationField

BoundaryConfinementMode = str
NoiseModel = str


@dataclass(frozen=True)
class ParticleParameters:
    n_particles: int = 250
    mobility: float = 1.0
    attraction: float = 0.01
    diffusion: float = 0.0
    particle_radius: float = 0.015
    interaction: str = "none"
    repulsion_strength: float = 1.0
    boundary: str = "hard"
    wall_strength: float = 1.0
    wall_range: float = 0.05
    dt: float = 0.02
    output_interval: float = 0.1
    seed: int = 42
    avoid_initial_overlap: bool = False
    strict_boundary_path: bool = False
    boundary_confinement: BoundaryConfinementMode = "full"
    noise_model: NoiseModel = "none"
    diffusion_coefficient: float = 0.0
    noise_seed: int | None = None

    def validate(self) -> None:
        if self.n_particles < 1 or self.mobility < 0 or self.attraction < 0:
            raise ValueError("particle count and physical coefficients must be non-negative")
        if self.diffusion < 0 or self.diffusion_coefficient < 0:
            raise ValueError("diffusion coefficients must be non-negative")
        if self.particle_radius < 0 or self.repulsion_strength < 0 or self.wall_strength < 0:
            raise ValueError("particle radius and force strengths must be non-negative")
        if self.wall_range <= 0 or self.dt <= 0 or self.output_interval <= 0:
            raise ValueError("wall_range, dt and output_interval must be positive")
        if self.interaction not in {"none", "soft_repulsion"}:
            raise ValueError("interaction must be 'none' or 'soft_repulsion'")
        if self.boundary not in {"hard", "soft"}:
            raise ValueError("boundary must be 'hard' or 'soft'")
        if self.boundary_confinement not in {"full", "endpoint"}:
            raise ValueError("boundary_confinement must be 'full' or 'endpoint'")
        if self.noise_model not in {"none", "brownian"}:
            raise ValueError("noise_model must be 'none' or 'brownian'")
        if self.noise_model == "none" and self.diffusion_coefficient != 0.0:
            raise ValueError("diffusion_coefficient requires noise_model='brownian'")

    def resolved_noise(self) -> tuple[NoiseModel, float]:
        """Return the explicit noise configuration, honoring the old alias."""
        if self.noise_model == "none" and self.diffusion > 0.0:
            return "brownian", self.diffusion
        return self.noise_model, self.diffusion_coefficient


def noise_increment(
    noise_model: NoiseModel,
    diffusion_coefficient: float,
    step: float,
    shape: tuple[int, ...],
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate one vectorized stochastic displacement for an integration step."""
    if noise_model == "none" or diffusion_coefficient == 0.0:
        return np.zeros(shape, dtype=float)
    if noise_model != "brownian":
        raise ValueError(f"unsupported noise model: {noise_model}")
    if diffusion_coefficient < 0.0 or step <= 0.0:
        raise ValueError("diffusion_coefficient must be non-negative and step positive")
    return np.sqrt(2.0 * diffusion_coefficient * step) * rng.normal(size=shape)


def mesh_boundary(points: np.ndarray, triangles: np.ndarray) -> Polygon:
    edges = np.sort(np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])), axis=1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique[counts == 1]
    lines = [LineString(points[edge]) for edge in boundary_edges]
    polygons = list(polygonize(unary_union(lines)))
    if not polygons:
        raise ValueError("could not reconstruct a polygon from the FEM boundary")
    return max(polygons, key=lambda polygon: polygon.area)


def interaction_forces(positions: np.ndarray, radius: float, strength: float, mode: str) -> np.ndarray:
    forces = np.zeros_like(positions)
    if mode == "none" or len(positions) < 2:
        return forces
    if mode != "soft_repulsion":
        raise ValueError("unknown interaction mode")
    tree = cKDTree(positions)
    for first, second in tree.query_pairs(2.0 * radius):
        delta = positions[first] - positions[second]
        distance = float(np.linalg.norm(delta))
        if distance == 0.0:
            direction = np.array([1.0, 0.0]) if (first + second) % 2 == 0 else np.array([0.0, 1.0])
        else:
            direction = delta / distance
        force = strength * max(0.0, 2.0 * radius - distance) * direction
        forces[first] += force
        forces[second] -= force
    return forces


def initialize_particles(
    points: np.ndarray, triangles: np.ndarray, count: int, seed: int, radius: float = 0.0,
    positions: np.ndarray | None = None, avoid_overlap: bool = False,
) -> np.ndarray:
    if positions is not None:
        values = np.asarray(positions, dtype=float)
        if values.shape != (count, 2):
            raise ValueError("predefined positions must have shape (n_particles, 2)")
        return values.copy()
    polygon = mesh_boundary(points, triangles)
    safe_domain = polygon.buffer(-radius) if radius > 0 else polygon
    if safe_domain.is_empty:
        raise ValueError("particle radius leaves no usable domain")
    vertices = points[triangles]
    areas = np.abs(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])) / 2.0
    probabilities = areas / areas.sum()
    rng = np.random.default_rng(seed)
    result = []
    attempts = 0
    while len(result) < count and attempts < count * 1000:
        attempts += 1
        triangle = vertices[rng.choice(len(vertices), p=probabilities)]
        weights = rng.dirichlet([1.0, 1.0, 1.0])
        candidate = weights @ triangle
        if safe_domain.covers(Point(candidate)) and (
            not avoid_overlap or all(np.linalg.norm(candidate - other) >= 2.0 * radius for other in result)
        ):
            result.append(candidate)
    if len(result) != count:
        raise RuntimeError("could not initialize all particles inside the domain")
    return np.asarray(result)


def _valid_path(domain: Polygon, start: np.ndarray, end: np.ndarray) -> bool:
    return domain.covers(LineString([start, end]))


def _confine_reference(
    domain: Polygon,
    start: np.ndarray,
    candidate: np.ndarray,
    strict_path: bool = False,
) -> np.ndarray:
    # Most proposals remain inside the domain. The endpoint test avoids
    # constructing a LineString for every particle at every integration step.
    # Strict path checking remains available for non-convex crossing safety.
    if not strict_path and domain.covers(Point(candidate)):
        return candidate
    if _valid_path(domain, start, candidate):
        return candidate
    if domain.covers(Point(start)):
        low, high = 0.0, 1.0
        for _ in range(30):
            middle = (low + high) / 2.0
            probe = start + middle * (candidate - start)
            if _valid_path(domain, start, probe):
                low = middle
            else:
                high = middle
        return start + low * (candidate - start)
    return np.asarray(start)


def _confine(
    domain: Polygon,
    start: np.ndarray,
    candidate: np.ndarray,
    strict_path: bool = False,
) -> np.ndarray:
    """Reference scalar confinement retained for focused equivalence tests."""
    return _confine_reference(domain, start, candidate, strict_path)


def _covers_positions(domain: Polygon, positions: np.ndarray) -> np.ndarray:
    """Vectorized covers test that retains points lying exactly on the boundary."""
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    result = np.asarray(contains_xy(domain, positions[:, 0], positions[:, 1]), dtype=bool)
    boundary_candidates = np.flatnonzero(~result)
    if len(boundary_candidates):
        result[boundary_candidates] = np.asarray(
            covers(domain, points(positions[boundary_candidates])), dtype=bool
        )
    return result


def _covers_paths(domain: Polygon, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Vectorized, boundary-inclusive containment test for line segments."""
    coordinates = np.stack((starts, ends), axis=1)
    return np.asarray(covers(domain, linestrings(coordinates)), dtype=bool)


def _confine_endpoint_batch(
    domain: Polygon, candidates: np.ndarray
) -> np.ndarray:
    """Accept inside endpoints and project outside endpoints to the boundary."""
    candidates = np.asarray(candidates, dtype=float).reshape(-1, 2)
    prepare(domain)
    inside = _covers_positions(domain, candidates)
    result = candidates.copy()
    outside = np.flatnonzero(~inside)
    if len(outside):
        boundary_lines = shortest_line(domain.boundary, points(candidates[outside]))
        coordinates = np.asarray(get_coordinates(boundary_lines), dtype=float).reshape(-1, 2, 2)
        result[outside] = coordinates[:, 0, :]
    return result


def count_endpoint_path_violations(
    domain: Polygon, starts: np.ndarray, candidates: np.ndarray
) -> int:
    """Count inside endpoints whose segments are rejected by full confinement.

    This diagnostic deliberately performs full path checks and is not used by
    production endpoint-mode simulation.
    """
    endpoint_inside = _covers_positions(domain, candidates)
    if not np.any(endpoint_inside):
        return 0
    path_inside = _covers_paths(domain, starts[endpoint_inside], candidates[endpoint_inside])
    return int(np.count_nonzero(~path_inside))


def _confine_batch(
    domain: Polygon,
    starts: np.ndarray,
    candidates: np.ndarray,
    strict_path: bool = False,
    domain_is_convex: bool | None = None,
    boundary_confinement: BoundaryConfinementMode = "full",
) -> np.ndarray:
    """Confine all proposed positions while preserving segment-crossing safety.

    Convex domains can safely accept endpoint-inside proposals. Non-convex
    domains always validate the complete segment, preventing a trajectory from
    leaving and re-entering through a concavity. Invalid segments are clipped
    by the same 30-step bisection used by the scalar implementation.
    """
    if boundary_confinement not in {"full", "endpoint"}:
        raise ValueError("boundary_confinement must be 'full' or 'endpoint'")
    starts = np.asarray(starts, dtype=float).reshape(-1, 2)
    candidates = np.asarray(candidates, dtype=float).reshape(-1, 2)
    if starts.shape != candidates.shape:
        raise ValueError("starts and candidates must have matching shape (n, 2)")
    if boundary_confinement == "endpoint":
        return _confine_endpoint_batch(domain, candidates)
    if domain_is_convex is None:
        domain_is_convex = bool(domain.equals(domain.convex_hull))
    prepare(domain)

    endpoint_inside = _covers_positions(domain, candidates)
    if domain_is_convex and not strict_path:
        accepted = endpoint_inside.copy()
        path_indices = np.flatnonzero(~endpoint_inside)
    else:
        accepted = np.zeros(len(starts), dtype=bool)
        path_indices = np.arange(len(starts))

    if len(path_indices):
        path_valid = _covers_paths(
            domain, starts[path_indices], candidates[path_indices]
        )
        accepted[path_indices[path_valid]] = True

    result = starts.copy()
    result[accepted] = candidates[accepted]
    needs_clip = np.flatnonzero(~accepted)
    if len(needs_clip):
        start_inside = _covers_positions(domain, starts[needs_clip])
        clip_indices = needs_clip[start_inside]
        if len(clip_indices):
            low = np.zeros(len(clip_indices), dtype=float)
            high = np.ones(len(clip_indices), dtype=float)
            clip_starts = starts[clip_indices]
            clip_candidates = candidates[clip_indices]
            for _ in range(30):
                middle = (low + high) / 2.0
                probes = clip_starts + middle[:, None] * (clip_candidates - clip_starts)
                valid = _covers_paths(domain, clip_starts, probes)
                low = np.where(valid, middle, low)
                high = np.where(valid, high, middle)
            result[clip_indices] = clip_starts + low[:, None] * (clip_candidates - clip_starts)
    return result


def _wall_forces(positions: np.ndarray, boundary, strength: float, range_: float) -> np.ndarray:
    forces = np.zeros_like(positions)
    for index, position in enumerate(positions):
        nearest = boundary.boundary.interpolate(boundary.boundary.project(Point(position)))
        delta = position - np.asarray(nearest.coords[0])
        distance = float(np.linalg.norm(delta))
        if 0.0 < distance < range_:
            forces[index] = strength * (range_ - distance) / range_ * (delta / distance)
    return forces


def save_trajectories(path: str | Path, times: np.ndarray, positions: np.ndarray, metadata: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        time_group = file.create_group("time")
        time_group.create_dataset("values", data=times, compression="gzip")
        particle_group = file.create_group("particles")
        particle_group.create_dataset("positions", data=positions, chunks=(1, positions.shape[1], 2), compression="gzip")
        particle_group.create_dataset("ids", data=np.arange(positions.shape[1]), compression="gzip")
        import json
        file.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)
        file.attrs["schema_version"] = "1"
    return path


def simulate(
    field_path: str | Path,
    parameters: ParticleParameters,
    output_path: str | Path,
    initial_positions=None,
    progress: bool = False,
) -> Path:
    parameters.validate()
    with VibrationField(field_path) as field:
        polygon = mesh_boundary(field.points, field.triangles)
        if parameters.boundary == "hard" or parameters.particle_radius > 0:
            safe_domain = polygon.buffer(-parameters.particle_radius)
            if safe_domain.is_empty:
                raise ValueError("particle radius leaves no usable domain")
        else:
            safe_domain = polygon
        domain_is_convex = bool(safe_domain.equals(safe_domain.convex_hull))
        prepare(safe_domain)
        positions = initialize_particles(
            field.points, field.triangles, parameters.n_particles, parameters.seed,
            parameters.particle_radius, initial_positions,
            parameters.avoid_initial_overlap,
        )
        output_times = np.arange(0.0, field.duration, parameters.output_interval)
        output_times = np.concatenate((output_times, [field.duration]))
        trajectory = np.empty((len(output_times), parameters.n_particles, 2), dtype=float)
        trajectory[0] = positions
        noise_rng = np.random.default_rng(
            parameters.seed if parameters.noise_seed is None else parameters.noise_seed
        )
        noise_model, diffusion_coefficient = parameters.resolved_noise()
        current_time = 0.0
        total_steps = max(1, int(np.ceil(field.duration / parameters.dt)))
        completed_steps = 0
        progress_step = max(1, total_steps // 100)
        started = time.perf_counter()

        def update_progress(force: bool = False) -> None:
            if not progress or (not force and completed_steps % progress_step != 0):
                return
            elapsed = time.perf_counter() - started
            fraction = min(completed_steps / total_steps, 1.0)
            eta = elapsed * (1.0 - fraction) / fraction if fraction > 0 else 0.0
            message = (
                f"\rParticle dynamics: {fraction * 100:6.2f}% "
                f"({completed_steps}/{total_steps} steps, "
                f"{elapsed:.1f}s elapsed, ETA {eta:.1f}s)"
            )
            print(message.ljust(90), end="", flush=True)

        update_progress()
        output_index = 1
        while output_index < len(output_times):
            target = output_times[output_index]
            while current_time < target - 1e-12:
                step = min(parameters.dt, target - current_time)
                _, gradient = field.evaluate(positions, current_time)
                force = -parameters.attraction * gradient
                force += interaction_forces(
                    positions, parameters.particle_radius, parameters.repulsion_strength, parameters.interaction
                )
                if parameters.boundary == "soft":
                    force += _wall_forces(positions, polygon, parameters.wall_strength, parameters.wall_range)
                noise = noise_increment(
                    noise_model,
                    diffusion_coefficient,
                    step,
                    positions.shape,
                    noise_rng,
                )
                proposed = positions + parameters.mobility * force * step + noise
                positions = _confine_batch(
                    safe_domain, positions, proposed, parameters.strict_boundary_path,
                    domain_is_convex, parameters.boundary_confinement,
                )
                current_time += step
                completed_steps += 1
                update_progress()
            trajectory[output_index] = positions
            output_index += 1
        update_progress(force=True)
        if progress:
            print(flush=True)
        metadata = {**parameters.__dict__, "field_file": str(field_path)}
    return save_trajectories(output_path, output_times, trajectory, metadata)
