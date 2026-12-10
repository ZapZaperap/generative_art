<p align="center">
  <img src="chladni_eigenmodes/output/generative_art_fem_modes_900_940.png" width="80%"/>
</p>

# Generative Art Experiments


A collection of generative art projects exploring stochastic processes, geometric constructions, and physical simulations.

This repository focuses on:

* Random walk-based pattern generation
* Geometric transformations (arcs, lattices)
* Physics-inspired simulations (magnetic pendulum attractors)
* Finite element eigenmode solvers for random shapes
* Text-morphing vibration fields and overdamped particle dynamics
* Polygon folding and geometric animations

---

## Gallery

### Angular Random Walk

<p float="left">
  <img src="angular_random_walk/output/0_viridis.png" width="300"/>
  <img src="angular_random_walk/output/1_twilight_shifted.png" width="300"/>
  <img src="angular_random_walk/output/1_spring.png" width="300"/>
</p>

Patterns generated from stochastic angular steps with varying curvature and color mappings.

---

### Angular Rundown

<p float="left">
  <img src="angular_random_walk/output/angular_rundown.png" width="300"/>
</p>

A structured variant with controlled step scaling and spatial layout.

---

### Magnetic Pendulum

<p float="left">
  <img src="magnetic_pendulum/output/pendulum_01.png" width="300"/>
  <img src="magnetic_pendulum/output/pendulum_02.png" width="300"/>
  <img src="magnetic_pendulum/output/pendulum_03.png" width="300"/>
  <img src="magnetic_pendulum/output/pendulum_04.png" width="300"/>
</p>

Simulation of a damped pendulum in a multi-attractor field.
Each pixel corresponds to the attractor reached from a given initial condition.

### Polygon Folding

<p float="left">
  <img src="polygon_folding/output/animation.webp" width="300"/>
</p>

The animation starts from points on a regular n-gon. In the first phase, the odd
vertices are radially contracted. In the second phase, pairs of vertices are
folded/rotated into a new configuration. At each frame, all pairwise connecting
lines are drawn.

---

### Chladni Eigenmodes

Generate random shapes with a random hole, evolve them through validated
deformations, solve the FEM Laplace problem, and visualize or track eigenmodes
through the resulting spectrum. See
[`chladni_eigenmodes/README.md`](chladni_eigenmodes/README.md) for the complete
workflow, including batch FEM solving and evolution movies.

<p float="left">
  <img src="chladni_eigenmodes/output/mode_17.png" width="300"/>
  <img src="chladni_eigenmodes/output/mode_18.png" width="300"/>
  <img src="chladni_eigenmodes/output/mode_55.png" width="300"/>
  <img src="chladni_eigenmodes/output/mode_58.png" width="300"/>
  <img src="chladni_eigenmodes/output/mode_60.png" width="300"/>
  <img src="chladni_eigenmodes/output/mode_64.png" width="300"/>
</p>

### Chladni Text Morph and Particle Dynamics

<p float="left">
  <img src="chladni_eigenmodes/examples/generative_art_particle_morph/generative_art_particle_morph.webp" width="420"/>
</p>

Text glyphs are imprinted as internal potentials in a finite-element vibration
field, which can be held or morphed over time. An overdamped particle
simulation then responds to either a fixed field or the generated timeline.
See [`chladni_eigenmodes/README.md`](chladni_eigenmodes/README.md) for the
overview and the lower-level READMEs for field generation, static potentials,
particle dynamics, and the
[reproducible example](chladni_eigenmodes/examples/generative_art_particle_morph/README.md).

---


## Project Structure

```bash
angular_random_walk/            # Geometric random walk scripts and outputs
magnetic_pendulum/              # Magnetic pendulum simulation and visualization
polygon_folding/                # Polygon folding and geometric animations
chladni_eigenmodes/             # FEM, vibration fields, particle dynamics
  examples/                     # Curated, reproducible project examples
  src/chladni_eigenmodes/       # Reusable installable Python package
  output/                       # Generated meshes and FEM results
pyproject.toml                  # Project metadata and dependencies
requirements.txt                # Core Python dependencies
README.md                       # Project overview and instructions
```

---

## Installation

The project uses a `src/` layout for the reusable `chladni_eigenmodes` package. From the repository root, create a virtual environment and install the project in editable mode:

```bash
uv venv
uv pip install --python .venv/bin/python -e .
```

If the environment already exists, only the second command is needed. Activate it before running scripts:

```bash
source .venv/bin/activate
```

The editable installation makes imports from `chladni_eigenmodes` available to scripts and notebooks. In VS Code, select `.venv/bin/python` as the Python interpreter. The repository also includes Pylance configuration in `.vscode/settings.json` for the `chladni_eigenmodes/src` source root.

### Notebook version control

Notebook outputs and execution counts are stripped before notebooks are stored in Git. This keeps code and Markdown changes reviewable while allowing outputs to remain visible in the local notebook. Set up the filter once in the repository:

```bash
uv pip install --python .venv/bin/python nbstripout nbdime
nbstripout --install --attributes
```

Use `nbdime diff path/to/notebook.ipynb` for notebook-aware diffs. Notebooks with intentionally published outputs should be kept outside the `*.ipynb` filter or handled separately.

---

## How to Run

### Angular Random Walk

```bash
python angular_random_walk/angular_random_walk_01.py
```

### Magnetic Pendulum

```bash
python magnetic_pendulum/render_pendulum.py
python magnetic_pendulum/plot_pendulum.py pendulum_01
```

### Polygon Folding

```bash
python polygon_folding/polygon_folding.py
```


### Chladni Eigenmodes

See `chladni_eigenmodes/README.md` for details and usage.

### Text to Gmsh

```bash
python -m chladni_eigenmodes.text_to_gmsh "HELLO" --x-scale 0.90 --underline --output chladni_eigenmodes/output/hello.geo
```

Optionally generate a mesh if `gmsh` is installed:

```bash
python -m chladni_eigenmodes.text_to_gmsh "HELLO" --x-scale 0.90 --underline --output chladni_eigenmodes/output/hello.geo --mesh
```

---

## Notes

* Some outputs are intentionally stochastic → results vary per run
* Generated outputs are excluded by default; curated exceptions live under
  `chladni_eigenmodes/examples/`
* The gallery contains selected, reproducible examples

---

## Motivation

This project explores how simple local rules and stochastic processes can generate complex global structure, a theme common to both physics and generative art.
