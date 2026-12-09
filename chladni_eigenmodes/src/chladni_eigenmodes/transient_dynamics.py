"""Transient modal dynamics for a point-driven Laplace membrane.

The model is a linear membrane model, not a biharmonic plate model.  FEM
eigenvectors are mass-normalized before they are used, and a moving point load
is evaluated by P1 barycentric interpolation inside the containing triangle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.tri as mtri
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp
from skfem import Basis, ElementTriP1, MeshTri, asm
from skfem.models.poisson import mass

from chladni_eigenmodes.fem_utils import load_fem_solution_hdf5


PathFunction = Callable[[float], np.ndarray]


@dataclass
class ModalSystem:
    """A mass-normalized modal representation of one fixed FEM geometry."""

    points: np.ndarray
    triangles: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    mass_norms_before_normalization: np.ndarray
    wave_speed: float = 1.0

    @property
    def frequencies(self) -> np.ndarray:
        """Angular eigenfrequencies ``omega_n = wave_speed * sqrt(lambda_n)``."""
        return self.wave_speed * np.sqrt(np.maximum(self.eigenvalues, 0.0))


class PointLoadEvaluator:
    """Evaluate P1 basis functions and modal values at arbitrary domain points."""

    def __init__(self, points: np.ndarray, triangles: np.ndarray):
        self.points = np.asarray(points, dtype=float)
        self.triangles = np.asarray(triangles, dtype=int)
        self.triangulation = mtri.Triangulation(
            self.points[:, 0], self.points[:, 1], self.triangles
        )
        self.trifinder = self.triangulation.get_trifinder()

    def barycentric_weights(self, point: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return containing triangle indices and P1 barycentric weights."""
        position = np.asarray(point, dtype=float)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError("excitation points must be finite two-dimensional coordinates")
        triangle_index = int(self.trifinder(position[0], position[1]))
        if triangle_index < 0:
            raise ValueError(
                f"excitation point {position.tolist()} is outside the FEM domain "
                "or lies in a hole"
            )
        vertex_indices = self.triangles[triangle_index]
        vertices = self.points[vertex_indices]
        matrix = np.column_stack((vertices[0] - vertices[2], vertices[1] - vertices[2]))
        weights_01 = np.linalg.solve(matrix, position - vertices[2])
        weights = np.array([weights_01[0], weights_01[1], 1.0 - weights_01.sum()])
        if np.min(weights) < -1e-8:
            raise ValueError(f"excitation point {position.tolist()} is outside its triangle")
        return vertex_indices, weights

    def modal_values(self, point: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
        """Evaluate all modal eigenfunctions at an arbitrary point."""
        vertex_indices, weights = self.barycentric_weights(point)
        return np.asarray(eigenvectors)[:, vertex_indices] @ weights


def load_modal_system(
    hdf5_file: str | Path,
    n_modes: int | None = None,
    wave_speed: float = 1.0,
) -> ModalSystem:
    """Load a FEM solution and mass-normalize its first ``n_modes`` modes."""
    if wave_speed <= 0:
        raise ValueError("wave_speed must be positive")
    data = load_fem_solution_hdf5(hdf5_file)
    available = len(data["eigenvalues"])
    if n_modes is None:
        n_modes = available
    if not 1 <= n_modes <= available:
        raise ValueError(f"n_modes must be between 1 and {available}")

    points = np.asarray(data["points"], dtype=float)
    triangles = np.asarray(data["triangles"], dtype=int)
    eigenvalues = np.asarray(data["eigenvalues"][:n_modes], dtype=float)
    eigenvectors = np.asarray(data["eigenvectors"][:n_modes], dtype=float)
    mesh = MeshTri(np.ascontiguousarray(points.T), np.ascontiguousarray(triangles.T))
    basis = Basis(mesh, ElementTriP1())
    mass_matrix = asm(mass, basis)
    mass_action = mass_matrix @ eigenvectors.T
    mass_norms = np.real(np.sum(eigenvectors * mass_action.T, axis=1))
    if np.any(~np.isfinite(mass_norms)) or np.any(mass_norms <= 0):
        raise ValueError("FEM eigenvectors have invalid mass norms")
    normalized_vectors = eigenvectors / np.sqrt(mass_norms)[:, None]
    return ModalSystem(
        points=points,
        triangles=triangles,
        eigenvalues=eigenvalues,
        eigenvectors=normalized_vectors,
        mass_norms_before_normalization=mass_norms,
        wave_speed=wave_speed,
    )


def stationary_path(point: tuple[float, float] | np.ndarray) -> PathFunction:
    """Return a callable for a stationary excitation point."""
    position = np.asarray(point, dtype=float)
    if position.shape != (2,):
        raise ValueError("point must have two coordinates")
    return lambda _time: position.copy()


def line_path(
    start: tuple[float, float] | np.ndarray,
    end: tuple[float, float] | np.ndarray,
    duration: float,
    start_delay: float = 0.0,
) -> PathFunction:
    """Wait, move linearly from ``start`` to ``end``, then remain at ``end``."""
    start_array = np.asarray(start, dtype=float)
    end_array = np.asarray(end, dtype=float)
    if start_array.shape != (2,) or end_array.shape != (2,):
        raise ValueError("line endpoints must have two coordinates")
    if duration <= 0 or start_delay < 0:
        raise ValueError("duration must be positive and start_delay non-negative")

    def path(time: float) -> np.ndarray:
        fraction = np.clip((time - start_delay) / duration, 0.0, 1.0)
        return start_array + fraction * (end_array - start_array)

    return path


def ellipse_path(
    center: tuple[float, float] | np.ndarray,
    radii: tuple[float, float] | np.ndarray,
    duration: float,
    revolutions: float = 1.0,
    start_delay: float = 0.0,
) -> PathFunction:
    """Wait, traverse an ellipse, then remain at its endpoint."""
    center_array = np.asarray(center, dtype=float)
    radii_array = np.asarray(radii, dtype=float)
    if center_array.shape != (2,) or radii_array.shape != (2,):
        raise ValueError("ellipse center and radii must have two coordinates")
    if np.any(radii_array <= 0) or duration <= 0 or revolutions <= 0 or start_delay < 0:
        raise ValueError("ellipse radii, duration, and revolutions must be positive; start_delay must be non-negative")

    def path(time: float) -> np.ndarray:
        fraction = np.clip((time - start_delay) / duration, 0.0, 1.0)
        angle = 2.0 * np.pi * revolutions * fraction
        return center_array + radii_array * np.array([np.cos(angle), np.sin(angle)])

    return path


def validate_path(
    path: PathFunction,
    evaluator: PointLoadEvaluator,
    total_time: float,
    samples: int = 1000,
) -> None:
    """Validate that sampled trajectory points lie in the physical domain."""
    if total_time <= 0 or samples < 2:
        raise ValueError("total_time must be positive and path samples must be at least 2")
    times = np.linspace(0.0, total_time, samples)
    for time in times:
        evaluator.barycentric_weights(path(float(time)))


@dataclass
class ModalResponse:
    """High-resolution modal response from ``solve_ivp``."""

    times: np.ndarray
    q: np.ndarray
    qdot: np.ndarray


def integrate_modal_response(
    system: ModalSystem,
    path: PathFunction,
    force_amplitude: float,
    drive_frequency: float,
    damping: float,
    total_time: float,
    integration_dt: float | None = None,
    samples_per_cycle: int = 32,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    initial_q: np.ndarray | None = None,
    initial_qdot: np.ndarray | None = None,
) -> ModalResponse:
    """Integrate the coupled first-order modal state with ``solve_ivp``."""
    if force_amplitude < 0 or drive_frequency <= 0 or damping < 0 or total_time <= 0:
        raise ValueError("force amplitude, drive frequency, damping, and total time are invalid")
    if samples_per_cycle < 8 or rtol <= 0 or atol <= 0:
        raise ValueError("samples_per_cycle must be >= 8 and tolerances must be positive")
    evaluator = PointLoadEvaluator(system.points, system.triangles)
    validate_path(path, evaluator, total_time)
    n_modes = len(system.eigenvalues)
    q0 = np.zeros(n_modes) if initial_q is None else np.asarray(initial_q, dtype=float)
    v0 = np.zeros(n_modes) if initial_qdot is None else np.asarray(initial_qdot, dtype=float)
    if q0.shape != (n_modes,) or v0.shape != (n_modes,):
        raise ValueError("initial modal states must match the number of modes")

    if integration_dt is None:
        integration_dt = 2.0 * np.pi / (drive_frequency * samples_per_cycle)
    if integration_dt <= 0:
        raise ValueError("integration_dt must be positive")
    n_steps = int(np.ceil(total_time / integration_dt))
    times = np.linspace(0.0, total_time, n_steps + 1)
    omega = system.frequencies

    def rhs(time: float, state: np.ndarray) -> np.ndarray:
        q = state[:n_modes]
        qdot = state[n_modes:]
        modal_force = force_amplitude * evaluator.modal_values(path(time), system.eigenvectors)
        acceleration = (
            modal_force * np.cos(drive_frequency * time)
            - 2.0 * damping * qdot
            - omega**2 * q
        )
        return np.concatenate((qdot, acceleration))

    solution = solve_ivp(
        rhs,
        (0.0, total_time),
        np.concatenate((q0, v0)),
        t_eval=times,
        max_step=integration_dt,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"modal integration failed: {solution.message}")
    return ModalResponse(
        times=solution.t,
        q=solution.y[:n_modes].T,
        qdot=solution.y[n_modes:].T,
    )


def cycle_averaged_rms(
    system: ModalSystem,
    response: ModalResponse,
    drive_frequency: float,
    frame_times: np.ndarray,
    window_cycles: float = 1.0,
) -> np.ndarray:
    """Compute RMS displacement using a high-resolution cycle average.

    Near the beginning and end, the centered window is clipped to the available
    simulation interval and divided by its actual duration. Cross terms are
    retained through the modal covariance ``mean(q q.T)``.
    """
    if drive_frequency <= 0 or window_cycles <= 0:
        raise ValueError("drive_frequency and window_cycles must be positive")
    frame_times = np.asarray(frame_times, dtype=float)
    if frame_times.ndim != 1 or np.any(np.diff(frame_times) < 0):
        raise ValueError("frame_times must be a sorted one-dimensional array")
    if frame_times[0] < response.times[0] or frame_times[-1] > response.times[-1]:
        raise ValueError("frame_times must lie inside the integrated response interval")

    outer_products = response.q[:, :, None] * response.q[:, None, :]
    integrated = cumulative_trapezoid(outer_products, response.times, axis=0, initial=0.0)
    window = window_cycles * 2.0 * np.pi / drive_frequency
    result = np.empty((len(frame_times), len(system.points)))
    modal_fields = system.eigenvectors
    for frame, time in enumerate(frame_times):
        start = max(response.times[0], time - window / 2.0)
        end = min(response.times[-1], time + window / 2.0)
        duration = max(end - start, np.finfo(float).eps)
        covariance = np.empty_like(integrated[0])
        for row in range(covariance.shape[0]):
            for column in range(covariance.shape[1]):
                integral_end = np.interp(end, response.times, integrated[:, row, column])
                integral_start = np.interp(start, response.times, integrated[:, row, column])
                covariance[row, column] = (integral_end - integral_start) / duration
        intensity = np.einsum("np,nm,mp->p", modal_fields, covariance, modal_fields)
        result[frame] = np.sqrt(np.maximum(intensity, 0.0))
    return result


def save_rms_animation(
    system: ModalSystem,
    frame_times: np.ndarray,
    rms_fields: np.ndarray,
    path: PathFunction,
    output_file: str | Path,
    fps: int = 24,
    colormap: str = "magma",
    color_scale: str = "linear",
    gamma: float = 0.5,
    show_trajectory: bool = True,
    show_time: bool = True,
    point_size: float = 35.0,
    dpi: int = 140,
) -> None:
    """Render cycle-averaged RMS fields to MP4 or GIF."""
    frame_times = np.asarray(frame_times, dtype=float)
    rms_fields = np.asarray(rms_fields, dtype=float)
    if rms_fields.shape != (len(frame_times), len(system.points)):
        raise ValueError("rms_fields must have shape (n_frames, n_mesh_points)")
    if np.any(~np.isfinite(rms_fields)) or np.any(rms_fields < 0):
        raise ValueError("rms_fields must be finite and nonnegative")
    if fps < 1 or dpi < 1 or gamma <= 0:
        raise ValueError("fps, dpi, and gamma must be positive")
    if color_scale not in {"linear", "log", "gamma"}:
        raise ValueError("color_scale must be 'linear', 'log', or 'gamma'")

    if color_scale == "linear":
        display_fields = rms_fields
        colorbar_label = "RMS displacement"
    elif color_scale == "gamma":
        display_fields = rms_fields**gamma
        colorbar_label = f"RMS displacement$^{{{gamma:g}}}$"
    else:
        floor = max(float(np.max(rms_fields)) * 1e-8, np.finfo(float).tiny)
        display_fields = np.log10(np.maximum(rms_fields, floor))
        colorbar_label = "log10(RMS displacement)"

    if color_scale == "log":
        minimum = float(np.min(display_fields))
        maximum = float(np.max(display_fields))
        if minimum == maximum:
            maximum = minimum + 1.0
    else:
        minimum = 0.0
        maximum = float(np.max(display_fields))
        if maximum <= 0:
            maximum = 1.0
    normalization = Normalize(vmin=minimum, vmax=maximum)
    triangulation = mtri.Triangulation(
        system.points[:, 0], system.points[:, 1], system.triangles
    )
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 7))
    colorbar = None
    triangle_contours = None
    trajectory_times = np.linspace(frame_times[0], frame_times[-1], 300)
    trajectory = np.array([path(float(time)) for time in trajectory_times])
    x_limits = (system.points[:, 0].min(), system.points[:, 0].max())
    y_limits = (system.points[:, 1].min(), system.points[:, 1].max())
    margin = 0.01 * max(x_limits[1] - x_limits[0], y_limits[1] - y_limits[0])

    def draw(frame: int) -> None:
        nonlocal colorbar, triangle_contours
        axis.clear()
        triangle_contours = axis.tricontourf(
            triangulation,
            display_fields[frame],
            levels=60,
            cmap=colormap,
            norm=normalization,
        )
        if colorbar is None:
            colorbar = figure.colorbar(triangle_contours, ax=axis, label=colorbar_label)
        if show_trajectory:
            completed = trajectory_times <= frame_times[frame]
            axis.plot(
                trajectory[completed, 0],
                trajectory[completed, 1],
                color="white",
                linewidth=1.0,
                alpha=0.8,
            )
        position = path(float(frame_times[frame]))
        axis.scatter(
            [position[0]],
            [position[1]],
            s=point_size,
            color="cyan",
            edgecolor="black",
            linewidth=0.7,
            zorder=5,
        )
        axis.set_aspect("equal")
        axis.set_xlim(x_limits[0] - margin, x_limits[1] + margin)
        axis.set_ylim(y_limits[0] - margin, y_limits[1] + margin)
        axis.set_axis_off()
        if show_time:
            axis.set_title(f"RMS displacement, t = {frame_times[frame]:.3g}")

    animation = FuncAnimation(figure, draw, frames=len(frame_times), blit=False)
    if output_path.suffix.lower() == ".gif":
        animation.save(output_path, writer=PillowWriter(fps=fps), dpi=dpi)
    else:
        animation.save(output_path, writer=FFMpegWriter(fps=fps), dpi=dpi)
    plt.close(figure)
