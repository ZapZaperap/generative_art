# FEM Eigenmode Solver

This directory contains scripts and a reusable Python package for generating random shapes and solving finite element eigenmode problems:

## Structure

- `random_shape.py`: Generate randomized shapes with a central hole by default, or solid shapes when requested, and triangulate them using Gmsh.
- `fem_solver.py`: Load a mesh file, solve the FEM eigenvalue problem, and save the eigenvalues and eigenvectors to HDF5.
- `fem_plot.py`: Load an HDF5 FEM result and render one mode or a range of modes.
- `fem_evolution_movie.py`: Render eigenmode evolution and track a mode through close crossings.
- `fem_transient_movie.py`: Simulate a moving point-driven membrane and animate cycle-averaged RMS displacement.
- `quasistatic_response/`: Independently evaluate the complex harmonic steady-state response at every trajectory point.
- `dynamic_envelope/`: Integrate the first-order complex modal envelope with history-dependent dynamics.
- `full_modal_dynamics/`: Entry point for the existing second-order modal dynamics implementation.
- `spectral_reconstruction/`: Reconstruct a font glyph from the Laplace eigenmodes of a random domain.
- `src/chladni_eigenmodes/`: Reusable Python package with utilities for mesh handling, FEM, and text-to-geometry conversion.
- `output/`: Contains generated meshes and simulation results.

The three harmonic-response experiments share the reusable FEM and trajectory
code in `src/chladni_eigenmodes/`. Their mathematical distinction is:

* **Quasistatic response:** each frame uses the instantaneous complex
  steady-state formula, so changing the point has no memory.
* **Dynamic envelope:** each complex modal amplitude is integrated using the
  specified first-order equation, so amplitudes build up, persist and relax.
* **Full modal dynamics:** the existing second-order real oscillator model is
  integrated and can optionally be visualized with cycle-averaged RMS fields.

All three use the Laplace membrane eigenproblem, mass-normalized eigenvectors,
P1 barycentric interpolation for arbitrary point-force positions, and the same
trajectory conventions. The first two visualize `|U|` directly; they do not
perform numerical RMS averaging. These are finite-mode generative-art models,
not bending-plate or granular-sand simulations. In particular, the envelope
model is the requested approximation obtained by neglecting the second
derivative of the complex envelope and may be unstable for some unusual
parameter combinations.

### Harmonic-response subprojects

Run the scripts from this directory after installing the project in editable
mode. Both new models accept `--trajectory stationary`, `line`, or `ellipse`,
with `--start`/`--end` or `--center`/`--radii` respectively. The trajectory is
validated against the actual FEM triangles, so points outside the domain raise
an error.

```bash
python quasistatic_response/quasistatic_movie.py output/generative_art_fem.h5 \
  --n-modes 30 --drive-mode 10 --trajectory ellipse \
  --center 1.4 0.25 --radii 0.05 0.03 \
  --output quasistatic_response/output/quasistatic.mp4

python dynamic_envelope/dynamic_envelope_movie.py output/generative_art_fem.h5 \
  --n-modes 30 --drive-mode 10 --trajectory ellipse \
  --center 1.4 0.25 --radii 0.05 0.03 \
  --output dynamic_envelope/output/envelope.mp4

python full_modal_dynamics/fem_transient_movie.py output/generative_art_fem.h5 \
  --n-modes 30 --drive-mode 5 --total-time 20 \
  --output full_modal_dynamics/output/transient_rms.mp4
```

Use `.gif` instead of `.mp4` for the two new entry points when GIF output is
preferred. Useful controls include `--damping`, `--force-amplitude`,
`--drive-frequency`, `--movement-start`, `--movement-duration`, `--samples`,
`--integration-dt`, `--fps`, `--color-scale`, and `--gamma`. Custom Python
callables with the interface `path(t) -> (x, y)` can use the shared functions
`quasistatic_amplitudes` and `integrate_envelope` directly.

### Spectral letter reconstruction

The spectral reconstruction experiment generates a new random FEM domain,
creates a filled glyph target from a font, projects its signed-distance field
onto the mass-normalized FEM eigenmodes, and animates the progressive zero
contour reconstruction. See [spectral_reconstruction/README.md](spectral_reconstruction/README.md).

```bash
python spectral_reconstruction/main.py \
  --letter S --seed 42 --n-modes 120 \
  --mode-counts 5,10,20,40,80,120 --modes-per-frame 5
```

## Setup

Run this once from the repository root:

```bash
uv venv
uv pip install --python .venv/bin/python -e .
source .venv/bin/activate
```

The editable installation is required because the scripts import utilities from `chladni_eigenmodes/src/chladni_eigenmodes`.

## Reusable vibration-field and particle-art workflow

Run the following commands from the `chladni_eigenmodes/` directory after
installing the project.

The reusable field format is HDF5. A field can be either a timeline that
morphs between letters or a fixed response generated from one internal letter
potential. The particle simulator consumes both forms through the same
interface:

| Field | Generate | Simulate |
| --- | --- | --- |
| Text morph timeline | [`vibration_fields/generate_text_morph.py`](vibration_fields/generate_text_morph.py) | [`particle_dynamics/overdamped/simulate.py`](particle_dynamics/overdamped/simulate.py) |
| Fixed letter response | [`particle_dynamics/overdamped/run_fixed_letter.py`](particle_dynamics/overdamped/run_fixed_letter.py) | `simulate.py` can reuse the generated HDF5 independently |

For a text timeline, generate the field first and pass its HDF5 path to the
particle simulator. For a fixed letter, `run_fixed_letter.py` generates a
two-frame static HDF5 field and runs the particle simulation in one command;
the steps can also be separated by passing that HDF5 path to `simulate.py`.
Detailed commands and options are documented in the
[`vibration_fields/README.md`](vibration_fields/README.md),
[`internal_potential/README.md`](internal_potential/README.md), and
[`particle_dynamics/overdamped/README.md`](particle_dynamics/overdamped/README.md).

The curated end-to-end example is in
[`examples/generative_art_particle_morph/`](examples/generative_art_particle_morph/).

![Generative-art particle morph](examples/generative_art_particle_morph/generative_art_particle_morph.webp)

## Scripts

### 1. `random_shape.py`
Generates solid randomized shapes and triangulates them using Gmsh.

**Usage:**
```bash
python random_shape.py
```

**Features:**
- Generates smooth random outer boundaries using Fourier harmonics
- Creates a central hole by default; pass `with_hole=False` for a solid surface
- Triangulates the geometry using Gmsh
- Saves mesh to `output/random_shape.msh`
- Optional visualization of the generated mesh

**Customization:**
The `generate_random_shape_mesh()` function accepts parameters for:
- Outer and optional inner curve properties (radius, harmonics, noise strength)
- Mesh resolution
- Random seeds for reproducibility
- Output file path

### 2. `shape_evolution.py`
Generates a sequence of meshes whose outer boundary and inner hole follow a
correlated random walk in Fourier-coefficient space. The evolution has no
destination shape, so it is not an interpolation between two configurations.
Each internal substep is checked with Shapely and requires a clearance between
the hole and outer boundary before it is accepted.

### Internal letter potentials

The internal-potential and vibration-field generators accept
`--potential-profile outline_gaussian` (the backward-compatible default) or
`--potential-profile filled_plateau`. The first applies a Gaussian tube around
the glyph outline. The second uses a signed-distance field of the filled font
region and a smooth error-function transition, approaching `kappa` inside the
glyph and zero outside. `sigma` is the boundary transition width; narrow
strokes are not renormalized. Font counters and disconnected components are
preserved. The complete potential-model documentation is in
[`internal_potential/README.md`](internal_potential/README.md), while reusable
field generation is documented in
[`vibration_fields/README.md`](vibration_fields/README.md).

### Shape evolution

**Usage:**
```bash
python shape_evolution.py --steps 120 --speed 0.08 \
  --output-dir output/shape_evolution --seed 42
```

Add `--video output/shape_evolution.mp4` to render the same evolution as an
MP4 animation. Use `--video-fps` and `--video-dpi` to control its frame rate
and resolution.

To use smooth sinusoidal coefficient motion instead of the default random walk:
```bash
python shape_evolution.py --motion-mode harmonic --steps 180 \
  --harmonic-cycles 1.5 --harmonic-amplitude 0.9 \
  --output-dir output/harmonic_evolution \
  --video output/harmonic_evolution.mp4
```

Important options:
- `--steps`: number of `.msh` files to write
- `--speed`: deformation amplitude per output step; increase for faster motion
- `--substeps`: number of validated microsteps per output step
- `--motion-mode`: `random-walk` (default) or smooth `harmonic`
- `--harmonic-cycles`: approximate number of oscillation cycles over the clip
- `--harmonic-amplitude`: fraction of the permitted radial deformation used by harmonic motion
- `--clearance`: minimum boundary gap required by the geometric validation
- `--output-dir`: directory receiving `shape_00000.msh`, `shape_00001.msh`, ...
- `--video`: optional MP4 output path for plotting the boundary evolution

The script rejects candidate states that would make the curves invalid or
intersect. For especially fast motion, increase `--substeps` and/or reduce
`--speed`.

### 3. `fem_solver.py`
Loads a mesh file, solves the FEM eigenvalue problem, and saves the result as an HDF5 file. The solve can be expensive, so plotting is handled separately by `fem_plot.py`.

**Usage:**
```bash
# Basic usage - compute 50 modes and save the FEM result
python fem_solver.py output/random_shape.msh

# Compute 100 modes with verbose output
python fem_solver.py output/random_shape.msh --n-modes 100 --verbose

# Compute 50 modes for every evolution mesh
python fem_solver.py \
  --mesh-dir output/harmonic_evolution \
  --pattern 'shape_*.msh' \
  --n-modes 50 \
  --output-dir output/harmonic_evolution_fem

```

In batch mode, meshes are processed in sorted filename order and each result is
written as `<mesh-stem>_fem.h5`. If `--output-dir` is omitted, batch results go
to a `fem_results/` subdirectory next to the input meshes. Add
`--continue-on-error` to finish the remaining meshes if one input fails.

### 4. `fem_plot.py`

Loads a saved HDF5 FEM result and renders a selected eigenmode or a sum of modes:

```bash
# Plot mode 5 without zero contours
python fem_plot.py output/random_shape_fem.h5 --mode 5 --no-zero-contours

# Use a diverging colormap
python fem_plot.py output/random_shape_fem.h5 --mode 10 --colormap RdBu

# Plot a range of modes and save the image
python fem_plot.py output/random_shape_fem.h5 --mode 900:940 --save output/modes_900_940.png
```

### 5. `fem_evolution_movie.py`

Creates a movie for one eigenmode, or the sum of adjacent eigenmodes, across a
directory of FEM results and saves a separate plot of all eigenenergy
trajectories. Selected modes are highlighted in red in the energy plot.

```bash
python fem_evolution_movie.py output/harmonic_evolution_fem \
  --mode 5 \
  --output output/mode_5_evolution.mp4 \
  --energy-plot output/mode_5_energies.png
```

To animate a sum over a half-open range of zero-based mode indices, use for
example `--mode 5:10`. This sums modes 5 through 9 in each movie frame and
highlights their individual eigenenergy trajectories in the accompanying plot.
The spectrum figure also contains a shared-time subplot showing normalized
overlaps of the preceding selected mode with the lower adjacent, selected, and
higher adjacent modes in the current frame. The first time point is undefined
because no preceding frame exists.

To follow one mode through crossings based on local eigenenergy derivatives,
use `--track-crossings` with a single initial mode:

```bash
python fem_evolution_movie.py output/harmonic_evolution_fem \
  --mode 5 --track-crossings \
  --output output/mode_5_tracked_evolution.mp4
```

At each frame the tracker first rejects adjacent modes whose energy gap is
larger than `--crossing-gap`. For remaining candidates it compares the FEM
eigenmode overlap with the previously selected mode, using the local energy
derivative as a tie-breaker. The displayed eigenenergy is therefore the
tracked branch's energy, not necessarily the energy at a fixed instantaneous
index. The default gap threshold is `2.0` in the eigenenergy units; adjust it
with `--crossing-gap`.

Result files are processed in sorted filename order, which defines the time
axis. Use `--time-step` to assign a physical time interval to each frame,
`--fps` and `--dpi` for movie output, and `--no-zero-contours` to suppress
nodal-line overlays.

### 6. `fem_transient_movie.py`

Simulates a fixed FEM membrane driven by a harmonic point force. The modal
coordinates satisfy damped Laplace-membrane oscillator equations and are
integrated with `scipy.integrate.solve_ivp`. FEM eigenvectors are verified and
mass-normalized, and the point force is evaluated using P1 barycentric
interpolation inside the containing triangle. Trajectory points outside the
domain or inside a hole cause a clear error.

The animation displays cycle-averaged RMS displacement rather than the rapid
carrier oscillation. Averaging is performed on the high-resolution modal
solution and retains cross terms between modes. At the beginning and end of
the simulation, the centered averaging window is clipped to the available
time interval and normalized by its actual duration.

Example with an initially stationary point, followed by a short line motion and
continued forcing:

```bash
python fem_transient_movie.py output/generative_art_fem.h5 \
  --n-modes 30 --drive-mode 5 \
  --trajectory line --start 1.38 0.252 --end 1.40 0.252 \
  --movement-start 4 --movement-duration 8 --total-time 20 \
  --output output/transient_rms.mp4
```

Use an output filename ending in `.gif` for GIF export. Built-in trajectories
are `stationary`, `line`, and `ellipse` (a circle is an ellipse with equal
radii). The reusable API in `src/chladni_eigenmodes/transient_dynamics.py`
also accepts an arbitrary Python callable `path(t) -> (x, y)`.

Important options:
- `--n-modes`: Number of retained modes (typically 20–40 for an exploratory run)
- `--drive-mode`: Zero-based mode used to choose the default drive frequency
- `--drive-frequency`: Driving angular frequency; defaults to the selected mode frequency
- `--wave-speed`: Membrane wave speed
- `--damping`: Shared modal damping coefficient
- `--force-amplitude`: Harmonic point-force amplitude
- `--total-time`: Total simulated time
- `--integration-dt`: Maximum numerical integration step; otherwise derived from `--samples-per-cycle`
- `--window-cycles`: RMS averaging-window length in drive cycles
- `--color-scale`: `linear`, `gamma`, or `log` visualization scaling
- `--frames` and `--fps`: Animation sampling and playback settings, independent of integration resolution

This is a linear Laplace membrane model, not a biharmonic bending-plate
model. The response is truncated to the retained modes, uses modal damping,
and treats the point force as an idealized spatial delta load. The RMS field is
a visualization of vibration intensity and is not a sand-particle dynamics
model.

**`fem_solver.py` arguments:**
- `mesh_file`: Path to one mesh file (.msh); omit this when using `--mesh-dir`
- `--mesh-dir`: Directory containing meshes for batch processing
- `--pattern`: Filename glob for batch mode (default: `*.msh`)
- `--n-modes`: Number of eigenmodes to compute (default: 50)
- `--verbose`: Print eigenvalues
- `--output-dir`: Directory for HDF5 output (batch default: `<mesh-dir>/fem_results`)
- `--continue-on-error`: Continue batch processing after an individual failure

**`fem_plot.py` arguments:**
- `hdf5_file`: Path to the saved FEM HDF5 file [required]
- `--mode`: Single mode index or half-open range such as `900:940` (default: `0`)
- `--scale`: Scale factor for arcsinh compression
- `--no-zero-contours`: Do not show zero contours
- `--colormap`: Matplotlib colormap to use (default: `YlGn`)
- `--save`: Optional output image path

**`fem_evolution_movie.py` arguments:**
- `results_dir`: Directory containing FEM `.h5` files [required]
- `--pattern`: Result filename glob (default: `*_fem.h5`)
- `--mode`: Zero-based mode index or half-open adjacent range such as `5:10` (default: `0`)
- `--track-crossings`: Follow a single initial mode using local eigenenergy derivatives
- `--crossing-gap`: Maximum adjacent energy gap considered a crossing (default: `2.0`)
- `--output`: MP4 output path
- `--energy-plot`: PNG output path for eigenenergy trajectories
- `--time-step`: Time between successive result files (default: `1.0`)
- `--fps`: Movie frame rate (default: `24`)
- `--dpi`: Movie resolution (default: `140`)
- `--colormap`: Matplotlib colormap (default: `YlGn`)
- `--scale`: Arcsinh compression scale
- `--no-zero-contours`: Suppress zero-contour overlays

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

4. Run transient point-excitation dynamics:
   ```bash
   python fem_transient_movie.py output/random_shape_fem.h5 \
     --n-modes 30 --drive-mode 5 --total-time 20 \
     --output output/transient_rms.mp4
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
