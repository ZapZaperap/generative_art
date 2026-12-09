"""Shared complex-amplitude models and visualization for harmonic forcing.

The FEM modes are those of a fixed Laplace membrane.  This module deliberately
keeps the two reduced models separate from the existing second-order transient
solver: ``quasistatic_amplitudes`` evaluates the harmonic equilibrium at each
position, while ``integrate_envelope`` integrates the specified first-order
complex envelope equation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from scipy.integrate import solve_ivp

from chladni_eigenmodes.transient_dynamics import (
    ModalSystem,
    PathFunction,
    PointLoadEvaluator,
    ellipse_path,
    line_path,
    load_modal_system,
    stationary_path,
    validate_path,
)


@dataclass
class ComplexAmplitudeResponse:
    """Complex modal amplitudes sampled on a requested time grid."""

    times: np.ndarray
    amplitudes: np.ndarray


def _validate_common(
    system: ModalSystem,
    path: PathFunction,
    force_amplitude: float,
    drive_frequency: float,
    damping: float,
    total_time: float,
    samples: int,
) -> None:
    if force_amplitude < 0 or drive_frequency <= 0 or damping < 0 or total_time <= 0:
        raise ValueError(
            "force amplitude must be non-negative, drive frequency and total time "
            "must be positive, and damping must be non-negative"
        )
    if samples < 2:
        raise ValueError("at least two time samples are required")
    validate_path(path, PointLoadEvaluator(system.points, system.triangles), total_time)


def quasistatic_amplitudes(
    system: ModalSystem,
    path: PathFunction,
    force_amplitude: float,
    drive_frequency: float,
    damping: float,
    times: np.ndarray,
) -> ComplexAmplitudeResponse:
    """Return independent harmonic steady-state amplitudes at ``times``."""
    time_values = np.asarray(times, dtype=float)
    if time_values.ndim != 1 or len(time_values) < 2 or np.any(np.diff(time_values) < 0):
        raise ValueError("times must be a sorted one-dimensional array with two entries")
    _validate_common(
        system, path, force_amplitude, drive_frequency, damping,
        float(time_values[-1]), len(time_values),
    )
    denominator = (
        system.frequencies**2 - drive_frequency**2
        + 2j * damping * drive_frequency
    )
    scale = max(float(np.max(np.abs(denominator))), 1.0)
    if np.any(np.abs(denominator) <= np.finfo(float).eps * scale):
        raise ValueError(
            "singular harmonic denominator: use positive damping or move the "
            "driving frequency away from an eigenfrequency"
        )
    evaluator = PointLoadEvaluator(system.points, system.triangles)
    amplitudes = np.empty((len(time_values), len(system.eigenvalues)), dtype=complex)
    for index, time in enumerate(time_values):
        modal_force = force_amplitude * evaluator.modal_values(path(float(time)), system.eigenvectors)
        amplitudes[index] = modal_force / denominator
    return ComplexAmplitudeResponse(time_values, amplitudes)


def integrate_envelope(
    system: ModalSystem,
    path: PathFunction,
    force_amplitude: float,
    drive_frequency: float,
    damping: float,
    total_time: float,
    samples: int = 400,
    integration_dt: float | None = None,
    rtol: float = 1e-7,
    atol: float = 1e-9,
    initial_amplitudes: np.ndarray | None = None,
) -> ComplexAmplitudeResponse:
    """Integrate the defining first-order complex envelope equation.

    No weak-damping or near-resonance approximation is made in the coefficient.
    ``solve_ivp`` integrates the complex state directly and independently of
    the animation frame rate.
    """
    if samples < 2 or rtol <= 0 or atol <= 0:
        raise ValueError("samples must be at least 2 and tolerances must be positive")
    _validate_common(
        system, path, force_amplitude, drive_frequency, damping, total_time, samples
    )
    n_modes = len(system.eigenvalues)
    if initial_amplitudes is None:
        initial = np.zeros(n_modes, dtype=complex)
    else:
        initial = np.asarray(initial_amplitudes, dtype=complex)
        if initial.shape != (n_modes,):
            raise ValueError("initial_amplitudes must match the number of modes")
    times = np.linspace(0.0, total_time, samples)
    if integration_dt is None:
        integration_dt = total_time / max(10 * (samples - 1), 1)
    if integration_dt <= 0:
        raise ValueError("integration_dt must be positive")

    omega = system.frequencies
    coefficient = -(
        omega**2 - drive_frequency**2 + 2j * damping * drive_frequency
    ) / (2.0 * damping + 2j * drive_frequency)
    forcing_scale = force_amplitude / (2.0 * damping + 2j * drive_frequency)
    evaluator = PointLoadEvaluator(system.points, system.triangles)

    def rhs(time: float, amplitudes: np.ndarray) -> np.ndarray:
        modal_values = evaluator.modal_values(path(time), system.eigenvectors)
        return coefficient * amplitudes + forcing_scale * modal_values

    solution = solve_ivp(
        rhs,
        (0.0, total_time),
        initial,
        t_eval=times,
        max_step=integration_dt,
        rtol=rtol,
        atol=atol,
    )
    if not solution.success:
        raise RuntimeError(f"complex envelope integration failed: {solution.message}")
    amplitudes = solution.y.T
    if np.any(~np.isfinite(amplitudes)):
        raise RuntimeError("complex envelope integration produced non-finite values")
    return ComplexAmplitudeResponse(solution.t, amplitudes)


def spatial_amplitude_fields(
    system: ModalSystem, response: ComplexAmplitudeResponse
) -> np.ndarray:
    """Construct ``abs(sum_n a_n(t) phi_n(x))`` at all mesh vertices."""
    fields = response.amplitudes @ system.eigenvectors
    result = np.abs(fields)
    if np.any(~np.isfinite(result)):
        raise ValueError("spatial amplitude field contains non-finite values")
    return result


def save_complex_amplitude_animation(
    system: ModalSystem,
    frame_times: np.ndarray,
    fields: np.ndarray,
    path: PathFunction,
    output_file: str | Path,
    *,
    fps: int = 24,
    colormap: str = "magma",
    color_scale: str = "linear",
    gamma: float = 0.5,
    show_trajectory: bool = True,
    show_time: bool = True,
    point_size: float = 35.0,
    dpi: int = 140,
) -> None:
    """Render nonnegative complex-amplitude fields to MP4 or GIF."""
    frame_times = np.asarray(frame_times, dtype=float)
    fields = np.asarray(fields, dtype=float)
    if fields.shape != (len(frame_times), len(system.points)):
        raise ValueError("fields must have shape (n_frames, n_mesh_points)")
    if len(frame_times) < 2 or np.any(np.diff(frame_times) < 0):
        raise ValueError("frame_times must be sorted and contain at least two entries")
    if np.any(~np.isfinite(fields)) or np.any(fields < 0):
        raise ValueError("fields must be finite and nonnegative")
    if fps < 1 or dpi < 1 or gamma <= 0:
        raise ValueError("fps, dpi, and gamma must be positive")
    if color_scale not in {"linear", "log", "gamma"}:
        raise ValueError("color_scale must be 'linear', 'log', or 'gamma'")
    if color_scale == "linear":
        display = fields
        label = "|U|"
    elif color_scale == "gamma":
        display = fields**gamma
        label = rf"|U|$^{{{gamma:g}}}$"
    else:
        floor = max(float(np.max(fields)) * 1e-8, np.finfo(float).tiny)
        display = np.log10(np.maximum(fields, floor))
        label = r"log10(|U|)"
    vmin = float(np.min(display)) if color_scale == "log" else 0.0
    vmax = float(np.max(display))
    if not np.isfinite(vmax) or vmax <= vmin:
        vmax = vmin + 1.0
    normalization = Normalize(vmin=vmin, vmax=vmax)
    triangulation = mtri.Triangulation(
        system.points[:, 0], system.points[:, 1], system.triangles
    )
    frame_times = np.asarray(frame_times)
    trajectory_times = np.linspace(frame_times[0], frame_times[-1], 300)
    trajectory = np.array([path(float(time)) for time in trajectory_times])
    x_limits = (float(system.points[:, 0].min()), float(system.points[:, 0].max()))
    y_limits = (float(system.points[:, 1].min()), float(system.points[:, 1].max()))
    margin = 0.01 * max(x_limits[1] - x_limits[0], y_limits[1] - y_limits[0])
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7, 7))
    colorbar = None

    def draw(frame: int) -> None:
        nonlocal colorbar
        axis.clear()
        contour = axis.tricontourf(
            triangulation, display[frame], levels=60, cmap=colormap, norm=normalization
        )
        if colorbar is None:
            colorbar = figure.colorbar(contour, ax=axis, label=label)
        if show_trajectory:
            completed = trajectory_times <= frame_times[frame]
            axis.plot(trajectory[completed, 0], trajectory[completed, 1], "w-", lw=1, alpha=0.8)
        position = np.asarray(path(float(frame_times[frame])))
        axis.scatter([position[0]], [position[1]], s=point_size, c="cyan", edgecolors="black", zorder=5)
        axis.set_aspect("equal")
        axis.set_xlim(x_limits[0] - margin, x_limits[1] + margin)
        axis.set_ylim(y_limits[0] - margin, y_limits[1] + margin)
        axis.set_axis_off()
        if show_time:
            axis.set_title(f"Complex amplitude, t = {frame_times[frame]:.3g}")

    animation = FuncAnimation(figure, draw, frames=len(frame_times), blit=False)
    if output_path.suffix.lower() == ".gif":
        animation.save(output_path, writer=PillowWriter(fps=fps), dpi=dpi)
    else:
        animation.save(output_path, writer=FFMpegWriter(fps=fps), dpi=dpi)
    plt.close(figure)


__all__ = [
    "ComplexAmplitudeResponse",
    "ellipse_path",
    "integrate_envelope",
    "line_path",
    "load_modal_system",
    "quasistatic_amplitudes",
    "save_complex_amplitude_animation",
    "spatial_amplitude_fields",
    "stationary_path",
]
