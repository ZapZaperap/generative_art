# FEM Eigenmode Solver

This directory contains scripts and a reusable Python package for generating random shapes with holes and solving finite element eigenmode problems:

## Structure

- `random_shape.py`: Generate randomized shapes with holes and triangulate them using Gmsh.
- `fem_solver.py`: Load a mesh file, solve the FEM eigenvalue problem, and save the eigenvalues and eigenvectors to HDF5.
- `fem_plot.py`: Load an HDF5 FEM result and render one mode or a range of modes.
- `src/chladni_eigenmodes/`: Reusable Python package with utilities for mesh handling, FEM, and text-to-geometry conversion.
- `output/`: Contains generated meshes and simulation results.

## Setup

Run this once from the repository root:

```bash
uv venv
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
```

The editable installation is required because the scripts import utilities from `chladni_eigenmodes/src/chladni_eigenmodes`.

## Scripts

### 1. `random_shape.py`
Generates randomized shapes with holes and triangulates them using Gmsh.

**Usage:**
```bash
python random_shape.py
```

**Features:**
- Generates smooth random outer boundaries using Fourier harmonics
- Creates random inner holes with validation to ensure they're properly contained
- Triangulates the geometry using Gmsh
- Saves mesh to `output/random_shape.msh`
- Optional visualization of the generated mesh

**Customization:**
The `generate_random_shape_mesh()` function accepts parameters for:
- Outer/inner curve properties (radius, harmonics, noise strength)
- Mesh resolution
- Random seeds for reproducibility
- Output file path

### 2. `fem_solver.py`
Loads a mesh file, solves the FEM eigenvalue problem, and saves the result as an HDF5 file. The solve can be expensive, so plotting is handled separately by `fem_plot.py`.

**Usage:**
```bash
# Basic usage - compute 50 modes and save the FEM result
python fem_solver.py output/random_shape.msh

# Compute 100 modes with verbose output
python fem_solver.py output/random_shape.msh --n-modes 100 --verbose

```

The solver writes an HDF5 file to `output/`. Use `--output-dir` to choose another output directory.

### 3. `fem_plot.py`

Loads a saved HDF5 FEM result and renders a selected eigenmode or a sum of modes:

```bash
# Plot mode 5 without zero contours
python fem_plot.py output/random_shape_fem.h5 --mode 5 --no-zero-contours

# Use a diverging colormap
python fem_plot.py output/random_shape_fem.h5 --mode 10 --colormap RdBu

# Plot a range of modes and save the image
python fem_plot.py output/random_shape_fem.h5 --mode 900:940 --save output/modes_900_940.png
```

**`fem_solver.py` arguments:**
- `mesh_file`: Path to the mesh file (.msh) [required]
- `--n-modes`: Number of eigenmodes to compute (default: 50)
- `--verbose`: Print eigenvalues
- `--output-dir`: Directory for the HDF5 output file (default: next to the input mesh)

**`fem_plot.py` arguments:**
- `hdf5_file`: Path to the saved FEM HDF5 file [required]
- `--mode`: Single mode index or half-open range such as `900:940` (default: `0`)
- `--scale`: Scale factor for arcsinh compression
- `--no-zero-contours`: Do not show zero contours
- `--colormap`: Matplotlib colormap to use (default: `YlGn`)
- `--save`: Optional output image path

## Workflow

1. Generate a random shape mesh:
   ```bash
   python random_shape.py
   ```

2. Solve the FEM problem and save its HDF5 result:
   ```bash
   python fem_solver.py output/random_shape.msh --n-modes 50
   ```

3. Plot one or more modes from the saved result:
   ```bash
   python fem_plot.py output/random_shape_fem.h5 --mode 10
   ```

## Dependencies

The FEM scripts require these Python packages:
- numpy
- matplotlib
- scipy
- `gmsh`
- meshio
- `scikit-fem` (imported as `skfem`)
- h5py

The project declares these dependencies in the repository-level `pyproject.toml` and `requirements.txt`.

## Output

The FEM plotter displays:
- The eigenmode amplitude using the specified colormap
- For diverging colormaps (RdBu, RdYlBu, PiYG, PRGn, BrBG, PuOr, RdGy, RdYlGn, Spectral, coolwarm, bwr, seismic), the colormap is centered around zero with vmin=-max|u|, vmax=max|u|
- For other colormaps, the absolute value |u| is plotted
- Zero contours (black lines) where the mode crosses zero (unless disabled)
- The eigenvalue in the title

The eigenmodes represent the natural vibration modes of the shape, with lower mode numbers corresponding to lower frequencies.
