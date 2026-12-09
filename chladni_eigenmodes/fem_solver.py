"""Solve FEM eigenvalue problems and save the results to HDF5."""

import argparse
from pathlib import Path

import meshio
import numpy as np
from skfem import MeshTri, Basis, ElementTriP1, asm, condense
from skfem.models.poisson import laplace, mass

from chladni_eigenmodes.fem_utils import (
    meshio_to_points_triangles,
    hdf5_filename_for_source,
    save_fem_solution_hdf5,
)


def solve_fem(m, n_modes, verbose=False):
    points, triangles = meshio_to_points_triangles(m)

    points_c = np.ascontiguousarray(points.T)
    triangles_c = np.ascontiguousarray(triangles.T)
    mesh = MeshTri(points_c, triangles_c)

    element = ElementTriP1()
    basis = Basis(mesh, element)

    K = asm(laplace, basis)
    M = asm(mass, basis)

    D = basis.get_dofs().all()
    Kc, Mc, _, I = condense(K, M, D=D)

    from scipy.sparse.linalg import eigsh
    evals, evecs = eigsh(Kc, M=Mc, k=n_modes, sigma=0.0, which="LM")

    idx = np.argsort(evals)
    evals = evals[idx]
    evecs = evecs[:, idx]

    if verbose:
        print("Eigenvalues:")
        print(evals)

    full_evecs = np.zeros((K.shape[0], n_modes))
    full_evecs[I, :] = evecs
    full_evecs = full_evecs.T

    return mesh, I, evals, full_evecs


def solve_mesh_file(mesh_file, n_modes, output_dir=None, verbose=False):
    """Solve one mesh file and save its eigenmodes to HDF5."""
    mesh_file = Path(mesh_file)
    print(f"Loading mesh from {mesh_file}")
    mesh = meshio.read(mesh_file)

    print(f"Solving FEM problem for {n_modes} modes...")
    fem_mesh, _I, fem_evals, fem_evecs = solve_fem(
        mesh, n_modes, verbose=verbose
    )

    output_file = hdf5_filename_for_source(mesh_file, output_dir)
    save_fem_solution_hdf5(
        output_file,
        fem_mesh,
        fem_evals,
        fem_evecs,
        source_mesh_file=mesh_file,
    )
    print(f"Saved FEM solution to {output_file}")
    return output_file


def solve_mesh_directory(
    mesh_dir,
    pattern,
    n_modes,
    output_dir=None,
    verbose=False,
    continue_on_error=False,
):
    """Solve all matching mesh files in a directory sequentially."""
    mesh_dir = Path(mesh_dir)
    mesh_files = sorted(mesh_dir.glob(pattern))
    if not mesh_files:
        raise FileNotFoundError(
            f"No mesh files matching {pattern!r} found in {mesh_dir}"
        )

    if output_dir is None:
        output_dir = mesh_dir / "fem_results"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(mesh_files)} mesh files in {mesh_dir}")
    print(f"Writing FEM results to {output_dir}")
    completed = []
    failures = []
    for index, mesh_file in enumerate(mesh_files, start=1):
        print(f"\n[{index}/{len(mesh_files)}]")
        try:
            output_file = solve_mesh_file(
                mesh_file,
                n_modes=n_modes,
                output_dir=output_dir,
                verbose=verbose,
            )
            completed.append(output_file)
        except Exception as error:
            failures.append((mesh_file, error))
            print(f"Failed to solve {mesh_file}: {error}")
            if not continue_on_error:
                raise

    print(f"\nCompleted {len(completed)}/{len(mesh_files)} mesh files.")
    if failures:
        print(f"Failures: {len(failures)}")
        for mesh_file, error in failures:
            print(f"  {mesh_file}: {error}")
    return completed, failures


def main():
    parser = argparse.ArgumentParser(
        description="Solve FEM eigenvalue problems for one mesh or a mesh directory.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "mesh_file",
        nargs="?",
        help="Path to one mesh file (.msh); omit this when using --mesh-dir",
    )
    parser.add_argument(
        "--mesh-dir",
        type=Path,
        help="Directory containing mesh files to solve in sorted order",
    )
    parser.add_argument(
        "--pattern",
        default="*.msh",
        help="Glob pattern for --mesh-dir (default: *.msh)",
    )
    parser.add_argument("--n-modes", type=int, default=50, help="Number of eigenmodes to compute (default: 50)")
    parser.add_argument("--verbose", action="store_true", help="Print eigenvalues")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for HDF5 output")
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="In batch mode, continue with later meshes after a failure",
    )

    args = parser.parse_args()

    if args.n_modes < 1:
        parser.error("--n-modes must be positive")
    if args.mesh_file is not None and args.mesh_dir is not None:
        parser.error("provide either mesh_file or --mesh-dir, not both")
    if args.mesh_file is None and args.mesh_dir is None:
        parser.error("provide mesh_file or --mesh-dir")
    if args.continue_on_error and args.mesh_dir is None:
        parser.error("--continue-on-error is only valid with --mesh-dir")

    if args.mesh_dir is not None:
        solve_mesh_directory(
            args.mesh_dir,
            pattern=args.pattern,
            n_modes=args.n_modes,
            output_dir=args.output_dir,
            verbose=args.verbose,
            continue_on_error=args.continue_on_error,
        )
    else:
        solve_mesh_file(
            args.mesh_file,
            n_modes=args.n_modes,
            output_dir=args.output_dir,
            verbose=args.verbose,
        )


if __name__ == "__main__":
    main()
