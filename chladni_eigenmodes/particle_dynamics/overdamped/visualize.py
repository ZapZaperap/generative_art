"""Render particle trajectories over a stored vibration field."""

from __future__ import annotations

from pathlib import Path
import time

import h5py
from matplotlib import colors
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.collections import LineCollection
import numpy as np

from vibration_fields.evaluator import VibrationField


def render_movie(field_path: str | Path, trajectory_path: str | Path, output_path: str | Path,
                 fps: int = 12, plain_background: bool = False, trails: bool = False,
                 progress: bool = False, per_frame_color_scale: bool = False,
                 color_scale: str = "linear") -> Path:
    if color_scale not in {"linear", "log"}:
        raise ValueError("color_scale must be 'linear' or 'log'")

    def make_normalization(frame_values: np.ndarray) -> colors.Normalize:
        vmax = max(float(np.max(frame_values)), np.finfo(float).eps)
        if color_scale == "log":
            return colors.LogNorm(vmin=max(vmax * 1e-6, np.finfo(float).tiny), vmax=vmax)
        return colors.Normalize(vmin=0.0, vmax=vmax)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(trajectory_path, "r") as trajectory_file, VibrationField(field_path) as field:
        times = np.asarray(trajectory_file["time/values"])
        positions = np.asarray(trajectory_file["particles/positions"])
        triangulation = mtri.Triangulation(field.points[:, 0], field.points[:, 1], field.triangles)
        values = np.asarray(field.intensity)
        color_map = plt.get_cmap("magma")
        normalization = make_normalization(values)
        figure, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
        colorbar = None
        if not plain_background:
            colorbar = figure.colorbar(
                plt.cm.ScalarMappable(norm=normalization, cmap=color_map),
                ax=axis,
                label="Vibration-field intensity",
            )
        started = time.perf_counter()
        progress_step = max(1, len(times) // 100)
        x_limits = (field.points[:, 0].min(), field.points[:, 0].max())
        y_limits = (field.points[:, 1].min(), field.points[:, 1].max())
        static_scene = field.is_static

        def configure_axis() -> None:
            axis.set_aspect("equal")
            axis.set_xlim(*x_limits)
            axis.set_ylim(*y_limits)
            axis.set_axis_off()

        if static_scene:
            if not plain_background:
                axis.tripcolor(
                    triangulation, field.vertex_values(float(times[0])),
                    cmap=color_map, norm=normalization, shading="flat",
                )
            trail_artist = LineCollection([], colors="white", alpha=0.12, linewidths=0.4)
            if trails:
                axis.add_collection(trail_artist)
            particle_artist = axis.scatter(
                positions[0, :, 0], positions[0, :, 1],
                s=10, c="white", edgecolors="none",
            )
            configure_axis()

        def draw(frame: int) -> None:
            if per_frame_color_scale:
                frame_values = field.vertex_values(float(times[frame]))
                frame_normalization = make_normalization(frame_values)
                normalization.vmin = frame_normalization.vmin
                normalization.vmax = frame_normalization.vmax
                if colorbar is not None:
                    colorbar.update_normal(plt.cm.ScalarMappable(norm=normalization, cmap=color_map))
            if static_scene:
                if trails:
                    segments = [positions[:frame + 1, particle, :] for particle in range(positions.shape[1])]
                    trail_artist.set_segments(segments)
                particle_artist.set_offsets(positions[frame])
            else:
                axis.clear()
                if not plain_background:
                    axis.tripcolor(
                        triangulation, field.vertex_values(float(times[frame])),
                        cmap=color_map, norm=normalization, shading="flat",
                    )
                if trails:
                    segments = [positions[:frame + 1, particle, :] for particle in range(positions.shape[1])]
                    axis.add_collection(LineCollection(
                        segments, colors="white", alpha=0.12, linewidths=0.4,
                    ))
                axis.scatter(
                    positions[frame, :, 0], positions[frame, :, 1],
                    s=10, c="white", edgecolors="none",
                )
                configure_axis()
            axis.set_title(f"t = {times[frame]:.2f}")
            if progress and (frame == 0 or (frame + 1) % progress_step == 0 or frame == len(times) - 1):
                completed = frame + 1
                fraction = completed / len(times)
                elapsed = time.perf_counter() - started
                eta = elapsed * (1.0 - fraction) / fraction if fraction > 0 else 0.0
                message = (
                    f"\rRendering MP4: {fraction * 100:6.2f}% "
                    f"({completed}/{len(times)} frames, "
                    f"{elapsed:.1f}s elapsed, ETA {eta:.1f}s)"
                )
                print(message.ljust(90), end="", flush=True)

        animation = FuncAnimation(figure, draw, frames=len(times), blit=False)
        animation.save(output_path, writer=FFMpegWriter(fps=fps), dpi=140)
        plt.close(figure)
        if progress:
            print(flush=True)
    return output_path
