"""Load saved FEM mode data and plot a selected eigenmode."""

import argparse
import matplotlib.pyplot as plt
from pathlib import Path

from chladni_eigenmodes.fem_utils import (
    load_fem_solution_hdf5,
    load_skfem_mesh_from_hdf5,
    plot_eigenmode_on_axes,
)


def plot_eigenmode(
    mesh,
    evals,
    evecs,
    mode_indices,
    show_zero_contours=True,
    cmap_name="YlGn",
    save_path=None,
    scale=None,
):
    """Plot eigenmode(s) from FEM solution.
    
    Parameters
    ----------
    mode_indices : int or list of int
        Single mode index or list of indices to sum
    scale : float, optional
        Scale factor for arcsinh compression. Smaller values give more amplification.
        Defaults: 0.02 for diverging colormaps, 0.05 for others.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    plot_eigenmode_on_axes(
        ax,
        mesh,
        evecs,
        mode_indices,
        show_zero_contours=show_zero_contours,
        cmap_name=cmap_name,
        scale=scale,
    )

    plt.tight_layout(pad=0.0)
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.01)
        print(f"Saved plot to {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Plot a saved FEM eigenmode from HDF5 mode data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("hdf5_file", help="Path to the saved FEM HDF5 file")
    parser.add_argument("--mode", default="0", help="Mode index or range (e.g., '5' or '900:940') to plot (default: 0)")
    parser.add_argument("--scale", type=float, default=None, help="Scale factor for arcsinh compression (smaller = more amplification). Defaults: 0.02 for diverging, 0.05 for others")
    parser.add_argument("--no-zero-contours", action="store_true", help="Don't show zero contours on the plot")
    parser.add_argument("--colormap", default="YlGn", help="Matplotlib colormap to use (default: YlGn)")
    parser.add_argument("--save", default=None, help="Optional path to save the plotted image")

    args = parser.parse_args()

    # Parse mode argument: can be a single int or a range like "900:940"
    if ":" in args.mode:
        mode_parts = args.mode.split(":")
        mode_start = int(mode_parts[0])
        mode_end = int(mode_parts[1])
        mode_indices = list(range(mode_start, mode_end))
        mode_label = f"modes_{mode_start}_{mode_end}"
    else:
        mode_indices = int(args.mode)
        mode_label = f"mode_{mode_indices}"

    data = load_fem_solution_hdf5(args.hdf5_file)
    
    # Validation
    if isinstance(mode_indices, int):
        if mode_indices >= data["eigenvectors"].shape[0]:
            parser.error(f"Mode index ({mode_indices}) must be less than number of modes ({data['eigenvectors'].shape[0]})")
    else:
        if max(mode_indices) >= data["eigenvectors"].shape[0]:
            parser.error(f"Mode range end ({max(mode_indices)}) must be less than number of modes ({data['eigenvectors'].shape[0]})")

    mesh = load_skfem_mesh_from_hdf5(args.hdf5_file)
    save_path = args.save
    if save_path is None:
        hdf5_path = Path(args.hdf5_file)
        save_path = hdf5_path.with_name(f"{hdf5_path.stem}_{mode_label}.png")
    plot_eigenmode(
        mesh,
        data["eigenvalues"],
        data["eigenvectors"],
        mode_indices,
        show_zero_contours=not args.no_zero_contours,
        cmap_name=args.colormap,
        save_path=save_path,
        scale=args.scale,
    )


if __name__ == "__main__":
    main()
