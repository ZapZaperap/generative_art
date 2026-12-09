"""Create a movie of FEM eigenmodes across an evolution of meshes.

Example
-------
    python fem_evolution_movie.py output/harmonic_evolution_fem \
        --mode 5:10 --output output/modes_5_10_evolution.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib
import numpy as np
from skfem import MeshTri

matplotlib.use("Agg")
from matplotlib.animation import FFMpegWriter
import matplotlib.pyplot as plt

from chladni_eigenmodes.fem_utils import (
    eigenmode_overlap_matrix,
    load_fem_solution_hdf5,
    plot_eigenmode_on_axes,
    track_eigenmode_by_derivative,
)


def find_result_files(results_dir: Path, pattern: str) -> list[Path]:
    """Return FEM result files in deterministic filename order."""
    files = sorted(results_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No HDF5 FEM results matching {pattern!r} found in {results_dir}"
        )
    return files


def parse_mode_selection(mode_text: str) -> tuple[list[int], str]:
    """Parse one mode index or a half-open range such as ``5:10``."""
    try:
        if ":" in mode_text:
            start_text, end_text = mode_text.split(":")
            start, end = int(start_text), int(end_text)
            mode_indices = list(range(start, end))
            mode_label = f"modes {start}:{end}"
        else:
            mode_indices = [int(mode_text)]
            mode_label = f"mode {mode_indices[0]}"
    except ValueError as exc:
        raise ValueError(
            "mode must be a non-negative integer or a non-empty range such as 5:10"
        ) from exc

    if not mode_indices or any(index < 0 for index in mode_indices):
        raise ValueError("mode indices must be non-negative and the range must be non-empty")
    return mode_indices, mode_label


def load_energy_history(result_files: list[Path], mode_indices: list[int]) -> np.ndarray:
    """Load eigenvalues only, avoiding the larger eigenvector datasets."""
    energies = []
    for filename in result_files:
        with h5py.File(filename, "r") as file:
            eigenvalues = np.asarray(file["modes/eigenvalues"])
        if max(mode_indices) >= len(eigenvalues):
            raise ValueError(
                f"Mode {max(mode_indices)} is unavailable in {filename}; "
                f"only {len(eigenvalues)} modes are stored."
            )
        energies.append(eigenvalues)
    return np.vstack(energies)


def load_overlap_history(result_files: list[Path]) -> np.ndarray:
    """Compute consecutive-frame eigenmode overlaps for a result sequence."""
    solution_data = [load_fem_solution_hdf5(filename) for filename in result_files]
    n_modes = solution_data[0]["eigenvectors"].shape[0]
    if len(solution_data) == 1:
        return np.empty((0, n_modes, n_modes))

    return np.stack(
        [
            eigenmode_overlap_matrix(
                previous["points"],
                previous["triangles"],
                previous["eigenvectors"],
                current["points"],
                current["eigenvectors"],
            )
            for previous, current in zip(solution_data[:-1], solution_data[1:])
        ],
        axis=0,
    )


def selected_mode_closeness(
    overlaps: np.ndarray,
    mode_indices: list[int],
    tracked_modes: np.ndarray | None,
) -> np.ndarray:
    """Return overlaps with the selected and adjacent current-frame modes.

    Each row corresponds to a frame and the columns are, respectively, the
    lower adjacent mode, the selected mode, and the higher adjacent mode. The
    comparison reference is the selected mode in the preceding frame.
    """
    closeness = np.full((overlaps.shape[0] + 1, 3), np.nan)
    if not len(overlaps):
        return closeness

    frame_indices = np.arange(len(overlaps))
    if tracked_modes is not None:
        previous_modes = tracked_modes[:-1]
        current_modes = tracked_modes[1:]
    elif len(mode_indices) == 1:
        previous_modes = np.full(len(overlaps), mode_indices[0], dtype=int)
        current_modes = previous_modes.copy()
    else:
        selected = np.asarray(mode_indices)
        previous_modes = np.broadcast_to(selected, (len(overlaps), len(selected)))
        current_modes = previous_modes

    for column, offset in enumerate((-1, 0, 1)):
        candidates = current_modes + offset
        if candidates.ndim == 1:
            valid = (candidates >= 0) & (candidates < overlaps.shape[2])
            values = np.full(len(overlaps), np.nan)
            values[valid] = overlaps[
                frame_indices[valid], previous_modes[valid], candidates[valid]
            ]
        else:
            valid = (candidates >= 0) & (candidates < overlaps.shape[2])
            values = np.full(len(overlaps), np.nan)
            for frame in frame_indices:
                safe_candidates = np.clip(candidates[frame], 0, overlaps.shape[2] - 1)
                frame_values = overlaps[frame, previous_modes[frame], safe_candidates]
                values[frame] = np.nanmean(np.where(valid[frame], frame_values, np.nan))
        closeness[1:, column] = values
    return closeness


def save_energy_plot(
    energies: np.ndarray,
    output_path: Path,
    mode_indices: list[int],
    mode_label: str,
    time_step: float,
    overlaps: np.ndarray,
    tracked_modes: np.ndarray | None = None,
) -> None:
    """Save the spectrum and selected-mode closeness in one shared-time figure."""
    times = np.arange(len(energies), dtype=float) * time_step
    figure, (energy_axis, closeness_axis) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(9, 7),
        gridspec_kw={"height_ratios": [3, 1]},
    )
    selected_trajectories = []
    if tracked_modes is None:
        selected_trajectories = [energies[:, mode] for mode in mode_indices]
    else:
        selected_trajectories = [energies[np.arange(len(energies)), tracked_modes]]

    selected_columns = set(mode_indices) if tracked_modes is None else set()
    for eigenmode in range(energies.shape[1]):
        if eigenmode not in selected_columns:
            energy_axis.plot(
                times,
                energies[:, eigenmode],
                color="0.65",
                linewidth=0.8,
                alpha=0.7,
            )
    for selected_number, trajectory in enumerate(selected_trajectories):
        energy_axis.plot(
            times,
            trajectory,
            color="tab:red",
            linewidth=2.2,
            marker="o",
            markersize=3,
            alpha=0.9,
            label=mode_label if selected_number == 0 else "_nolegend_",
        )
    energy_axis.set_ylabel("eigenenergy")
    energy_axis.set_title("Eigenenergy evolution")
    energy_axis.grid(alpha=0.25)
    energy_axis.legend()

    closeness = selected_mode_closeness(overlaps, mode_indices, tracked_modes)
    closeness_labels = ("adjacent lower", "selected", "adjacent higher")
    closeness_colors = ("tab:orange", "tab:blue", "tab:green")
    for column, (label, color) in enumerate(zip(closeness_labels, closeness_colors)):
        closeness_axis.plot(
            times,
            closeness[:, column],
            color=color,
            linewidth=1.8,
            marker=".",
            label=label,
        )
    closeness_axis.set_xlabel("time")
    closeness_axis.set_ylabel("overlap")
    closeness_axis.set_title("Consecutive-frame eigenmode closeness")
    closeness_axis.set_ylim(-0.02, 1.02)
    closeness_axis.grid(alpha=0.25)
    closeness_axis.legend()
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
    print(f"Saved eigenenergy plot to {output_path}")


def create_movie(
    result_files: list[Path],
    output_path: Path,
    energies: np.ndarray,
    mode_indices: list[int],
    mode_label: str,
    fps: int,
    dpi: int,
    cmap_name: str,
    scale: float | None,
    show_zero_contours: bool,
    tracked_modes: np.ndarray | None = None,
) -> None:
    """Render the selected eigenmode sum from each HDF5 result to MP4."""
    figure, axis = plt.subplots(figsize=(7, 7))
    writer = FFMpegWriter(
        fps=fps,
        metadata={"title": f"FEM {mode_label} evolution", "artist": "fem_evolution_movie.py"},
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with writer.saving(figure, str(output_path), dpi=dpi):
        for frame, filename in enumerate(result_files):
            data = load_fem_solution_hdf5(filename)
            mesh = MeshTri(
                np.ascontiguousarray(data["points"].T),
                np.ascontiguousarray(data["triangles"].T),
            )
            axis.clear()
            frame_modes = (
                [int(tracked_modes[frame])]
                if tracked_modes is not None
                else mode_indices
            )
            plot_eigenmode_on_axes(
                axis,
                mesh,
                data["eigenvectors"],
                frame_modes,
                show_zero_contours=show_zero_contours,
                cmap_name=cmap_name,
                scale=scale,
            )
            title = f"{mode_label} — frame {frame + 1}/{len(result_files)}"
            if tracked_modes is not None:
                title += f", instantaneous index {tracked_modes[frame]}"
                energy = energies[frame, tracked_modes[frame]]
                title += f"\neigenenergy = {energy:.6g}"
            elif len(mode_indices) == 1:
                title += f"\neigenenergy = {energies[frame, mode_indices[0]]:.6g}"
            axis.set_title(title)
            writer.grab_frame()
            print(f"Rendered frame {frame + 1}/{len(result_files)}: {filename.name}")

    plt.close(figure)
    print(f"Saved eigenmode movie to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an MP4 movie and eigenenergy plot from FEM result files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("results_dir", type=Path, help="Directory containing *_fem.h5 files")
    parser.add_argument("--pattern", default="*_fem.h5", help="Result filename glob")
    parser.add_argument(
        "--mode",
        default="0",
        help="Zero-based mode index or half-open adjacent range, e.g. 5 or 5:10",
    )
    parser.add_argument(
        "--track-crossings",
        action="store_true",
        help="Follow a single initial mode through crossings using local derivatives",
    )
    parser.add_argument(
        "--crossing-gap",
        type=float,
        default=2.0,
        help="Maximum adjacent energy gap considered a crossing (default: 2.0)",
    )
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path")
    parser.add_argument(
        "--energy-plot",
        type=Path,
        default=None,
        help="Output PNG for eigenenergy trajectories",
    )
    parser.add_argument("--time-step", type=float, default=1.0, help="Time between evolution frames")
    parser.add_argument("--fps", type=int, default=24, help="Movie frame rate")
    parser.add_argument("--dpi", type=int, default=140, help="Movie resolution")
    parser.add_argument("--colormap", default="YlGn", help="Matplotlib colormap")
    parser.add_argument("--scale", type=float, default=None, help="Arcsinh compression scale")
    parser.add_argument("--no-zero-contours", action="store_true", help="Hide zero contours on the field plot")
    args = parser.parse_args()

    try:
        args.mode_indices, args.mode_label = parse_mode_selection(args.mode)
    except ValueError as exc:
        parser.error(str(exc))
    if args.track_crossings and len(args.mode_indices) != 1:
        parser.error("--track-crossings requires a single initial mode, not a range")
    if args.time_step <= 0 or args.fps < 1 or args.dpi < 1:
        parser.error("--time-step, --fps, and --dpi must be positive")
    if args.scale is not None and args.scale <= 0:
        parser.error("--scale must be positive")
    if args.crossing_gap < 0:
        parser.error("--crossing-gap must be non-negative")
    return args


def main() -> None:
    args = parse_args()
    result_files = find_result_files(args.results_dir, args.pattern)
    energies = load_energy_history(result_files, args.mode_indices)
    overlaps = load_overlap_history(result_files)
    tracked_modes = None
    if args.track_crossings:
        tracked_modes = track_eigenmode_by_derivative(
            energies,
            initial_mode=args.mode_indices[0],
            time=args.time_step * np.arange(len(energies), dtype=float),
            energy_gap_tolerance=args.crossing_gap,
            overlaps=overlaps,
        )
        args.mode_label = f"mode {args.mode_indices[0]} tracked by derivative"

    output_path = args.output
    if output_path is None:
        mode_name = args.mode_label.replace(" ", "_").replace(":", "_")
        output_path = args.results_dir / f"{mode_name}_evolution.mp4"
    energy_plot = args.energy_plot
    if energy_plot is None:
        energy_plot = output_path.with_name(f"{output_path.stem}_energies.png")

    save_energy_plot(
        energies,
        energy_plot,
        args.mode_indices,
        args.mode_label,
        args.time_step,
        overlaps,
        tracked_modes=tracked_modes,
    )
    create_movie(
        result_files,
        output_path,
        energies,
        args.mode_indices,
        args.mode_label,
        args.fps,
        args.dpi,
        args.colormap,
        args.scale,
        show_zero_contours=not args.no_zero_contours,
        tracked_modes=tracked_modes,
    )


if __name__ == "__main__":
    main()
