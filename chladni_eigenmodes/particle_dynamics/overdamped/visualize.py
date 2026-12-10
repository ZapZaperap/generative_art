"""Render particle trajectories over a stored vibration field."""

from __future__ import annotations

from pathlib import Path
import time

import h5py
from matplotlib import colors
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
import numpy as np

from vibration_fields.evaluator import VibrationField


def render_movie(field_path: str | Path, trajectory_path: str | Path, output_path: str | Path,
                 fps: int = 12, plain_background: bool = False, trails: bool = False,
                 progress: bool = False, per_frame_color_scale: bool = False,
                 color_scale: str = "linear", trail_duration: float | None = None,
                 trail_alpha: float = 0.12, trail_width: float = 0.4,
                 trail_fade_power: float = 1.0, clean: bool = False,
                 field_colormap: str = "magma", particle_color: str = "white",
                 transparent_background: bool | None = None) -> Path:
    if color_scale not in {"linear", "log"}:
        raise ValueError("color_scale must be 'linear' or 'log'")
    if trail_duration is not None and (trail_duration <= 0.0 or not np.isfinite(trail_duration)):
        raise ValueError("trail_duration must be positive when specified")
    if not 0.0 <= trail_alpha <= 1.0 or not np.isfinite(trail_alpha):
        raise ValueError("trail_alpha must be finite and between zero and one")
    if trail_width < 0.0 or not np.isfinite(trail_width):
        raise ValueError("trail_width must be finite and non-negative")
    if trail_fade_power <= 0.0 or not np.isfinite(trail_fade_power):
        raise ValueError("trail_fade_power must be finite and positive")
    try:
        color_map = plt.get_cmap(field_colormap)
    except ValueError as error:
        raise ValueError(f"unknown field colormap: {field_colormap}") from error
    try:
        particle_rgba = np.asarray(colors.to_rgba(particle_color), dtype=float)
    except ValueError as error:
        raise ValueError(f"invalid particle color: {particle_color}") from error
    if transparent_background is None:
        transparent_background = clean

    def make_normalization(frame_values: np.ndarray) -> colors.Normalize:
        vmax = max(float(np.max(frame_values)), np.finfo(float).eps)
        if color_scale == "log":
            return colors.LogNorm(vmin=max(vmax * 1e-6, np.finfo(float).tiny), vmax=vmax)
        return colors.Normalize(vmin=0.0, vmax=vmax)

    def trail_geometry(
        positions: np.ndarray, times: np.ndarray, frame: int,
    ) -> tuple[list[np.ndarray], np.ndarray | None]:
        """Return visible trail paths and optional per-segment fade colors."""
        current_time = float(times[frame])
        if trail_duration is None:
            start = 0
        else:
            # Exclude segments at or older than the cutoff, not merely hide them.
            start = int(np.searchsorted(times, current_time - trail_duration, side="right"))
        if frame <= start:
            return [], None
        if trail_duration is None:
            return [positions[:frame + 1, particle, :] for particle in range(positions.shape[1])], None

        segment_starts = positions[start:frame]
        segment_ends = positions[start + 1:frame + 1]
        segments = np.stack((segment_starts, segment_ends), axis=2).reshape(-1, 2, 2)
        ages = np.repeat(current_time - times[start + 1:frame + 1], positions.shape[1])
        fade = np.clip(1.0 - ages / trail_duration, 0.0, 1.0) ** trail_fade_power
        trail_colors = np.ones((len(segments), 4), dtype=float)
        trail_colors[:, :3] = particle_rgba[:3]
        trail_colors[:, 3] = trail_alpha * fade
        return list(segments), trail_colors

    output_path = Path(output_path)
    output_suffix = output_path.suffix.lower()
    if output_suffix == ".mp4":
        writer = FFMpegWriter(fps=fps)
    elif output_suffix in {".apng", ".gif", ".webp"}:
        writer = PillowWriter(fps=fps)
    else:
        raise ValueError("movie output must use .mp4, .apng, .gif, or .webp")
    if transparent_background and output_suffix == ".mp4":
        raise ValueError("transparent animation output requires .apng, .gif, or .webp")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(trajectory_path, "r") as trajectory_file, VibrationField(field_path) as field:
        times = np.asarray(trajectory_file["time/values"])
        positions = np.asarray(trajectory_file["particles/positions"])
        triangulation = mtri.Triangulation(field.points[:, 0], field.points[:, 1], field.triangles)
        values = np.asarray(field.intensity)
        normalization = make_normalization(values)
        figure, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
        if transparent_background:
            figure.patch.set_alpha(0.0)
            axis.set_facecolor((0.0, 0.0, 0.0, 0.0))
        colorbar = None
        if not plain_background and not clean:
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
            if transparent_background:
                axis.set_facecolor((0.0, 0.0, 0.0, 0.0))

        if static_scene:
            if not plain_background:
                axis.tripcolor(
                    triangulation, field.vertex_values(float(times[0])),
                    cmap=color_map, norm=normalization, shading="flat",
                )
            trail_artist = LineCollection([], linewidths=trail_width)
            if trails:
                axis.add_collection(trail_artist)
            particle_artist = axis.scatter(
                positions[0, :, 0], positions[0, :, 1],
                s=10, c=particle_color, edgecolors="none",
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
                    segments, trail_colors = trail_geometry(positions, times, frame)
                    trail_artist.set_segments(segments)
                    trail_artist.set_color(
                        (*particle_rgba[:3], trail_alpha) if trail_colors is None else trail_colors
                    )
                particle_artist.set_offsets(positions[frame])
            else:
                axis.clear()
                if not plain_background:
                    axis.tripcolor(
                        triangulation, field.vertex_values(float(times[frame])),
                        cmap=color_map, norm=normalization, shading="flat",
                    )
                if trails:
                    segments, trail_colors = trail_geometry(positions, times, frame)
                    axis.add_collection(LineCollection(
                        segments,
                        colors=(*particle_rgba[:3], trail_alpha) if trail_colors is None else trail_colors,
                        linewidths=trail_width,
                    ))
                axis.scatter(
                    positions[frame, :, 0], positions[frame, :, 1],
                    s=10, c=particle_color, edgecolors="none",
                )
                configure_axis()
            if not clean:
                axis.set_title(f"t = {times[frame]:.2f}")
            if progress and (frame == 0 or (frame + 1) % progress_step == 0 or frame == len(times) - 1):
                completed = frame + 1
                fraction = completed / len(times)
                elapsed = time.perf_counter() - started
                eta = elapsed * (1.0 - fraction) / fraction if fraction > 0 else 0.0
                message = (
                    f"\rRendering {output_suffix[1:].upper()}: {fraction * 100:6.2f}% "
                    f"({completed}/{len(times)} frames, "
                    f"{elapsed:.1f}s elapsed, ETA {eta:.1f}s)"
                )
                print(message.ljust(90), end="", flush=True)

        animation = FuncAnimation(figure, draw, frames=len(times), blit=False)
        animation.save(
            output_path,
            writer=writer,
            dpi=140,
            savefig_kwargs={"transparent": transparent_background},
        )
        plt.close(figure)
        if progress:
            print(flush=True)
    return output_path
