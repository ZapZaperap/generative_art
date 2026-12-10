# Internal potentials and fixed-letter responses

This experiment keeps the random FEM mesh fixed and modifies the Laplace
operator with a smooth Gaussian potential around a prescribed curve:

\[
V_C(x)=\kappa\exp[-d_C(x)^2/(2\sigma^2)].
\]

The potential matrix is assembled at scikit-fem quadrature points, so it is
not a nodal approximation. The curve is not a hole or a mesh boundary.
The initial curve is the reusable manually defined single-stroke uppercase
`S` from `spectral_reconstruction/stroke_utils.py`.

Use `--boundary-condition dirichlet` (the default) or
`--boundary-condition neumann` to select the homogeneous outer membrane
boundary condition. Neumann retains the boundary degrees of freedom and
therefore includes the constant zero mode for a zero internal potential.

Driven responses use `--force-profile point` by default. The alternatives are
`gaussian` (configured with `--force-x`, `--force-y`, and `--force-sigma`) and
`uniform`. Distributed profiles interpret `--force-amplitude` as peak force
density by default (`--force-normalization none`). Use `integral` to normalize
the integrated force or `l2` to normalize the spatial force-density norm.
The force vector is assembled once and reused for all frequencies and morph
frames.

This module provides the internal-potential solver and diagnostic PNG/MP4
outputs. For a reusable HDF5 vibration field, use
[`run_fixed_letter.py`](../particle_dynamics/overdamped/run_fixed_letter.py),
which calls the same solver, stores two identical frames, and can run the
particle simulation immediately. The resulting HDF5 can also be passed later
to [`simulate.py`](../particle_dynamics/overdamped/simulate.py).

Run from the repository root for a selected eigenmode:

```bash
python internal_potential/main.py \
  --letter S --seed 42 --n-modes 8 \
  --kappa 80 --sigma 0.08
```

The matching `_params.json` sidecar can be supplied with
`--params-json PATH` to rerun an experiment. Explicit command-line options
override values loaded from the JSON file.

The prescribed curve is hidden by default in artistic outputs. Use
`--show-curve` to add it as a gold reference overlay. Use
`--no-show-nodal-lines` to omit the black zero-level contours from eigenmode
plots and eigenmode morph animations. Response amplitudes use a consistent
color range across each animation; choose `--color-scale linear`, `log`, or
`gamma` (with `--color-gamma`) as needed.

The response model is selected with `--model eigenmode`,
`--model single-frequency`, or `--model gaussian`. Driven responses use a
localized P1 point load and solve the complex steady-state FEM system directly;
they do not calculate eigenmodes first. For example:

```bash
python internal_potential/main.py --model single-frequency \
  --letter S --omega 8 --gamma 0.02 --force-x 0 --force-y 0

python internal_potential/main.py --model gaussian \
  --letter S --omega 8 --bandwidth 1 --frequency-samples 25
```

Generate a side-by-side Gaussian-response comparison on the same mesh with:

```bash
python internal_potential/compare_boundary_conditions.py \
  --letter S --seed 42 --kappa 500 --sigma 0.04 \
  --omega 8 --bandwidth 1 --frequency-samples 25
```

Add `--morph-to C` to either model to interpolate the two fixed-mesh potential
matrices and write an MP4. The default interpolation is smoothstep; use
`--interpolation linear` for linear blending. Static outputs and morphing
outputs are named with their response model and are written to this directory.
The morph is an instantaneous steady-state sequence, not a transient wave
simulation: each frame solves the current FEM system independently.

This writes a method-labelled domain mesh and response-specific PNG or MP4
outputs to `internal_potential/output/`. Each PNG or MP4 receives a UTC
timestamp in its filename, and a matching `_params.json` sidecar records all
CLI parameters, the run timestamp, and the output filename. Eigenmode morphing
preserves the selected eigenvalue index and corrects sign flips using
mass-weighted overlap.

Run the numerical checks with:

```bash
python -m pytest internal_potential/test_solver.py
```

`kappa=0` uses the same assembled operator as the ordinary Laplace problem.
Very small `sigma` values require a sufficiently fine mesh and quadrature;
the first implementation reports no automatic mesh-resolution correction.
Eigenvalue crossings and near-degenerate mode subspaces remain a limitation
of simple overlap-based tracking.
