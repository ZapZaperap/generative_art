# Spectral letter reconstruction

This experiment represents a filled font glyph by a target field and projects
that field onto the mass-normalized Laplace eigenmodes of a new random domain.
The default target is the smoothly saturated signed distance
`tanh(d / epsilon)`, where `epsilon = transition_alpha * letter_height`.
It approaches `-1` inside the letter and `+1` outside while preserving the
letter boundary as its zero contour. The letter is only a target scalar field;
it is not cut out of the FEM domain and does not create an additional boundary.

Run from the repository root:

```bash
python chladni_eigenmodes/spectral_reconstruction/main.py \
  --letter S --font "DejaVu Sans" --seed 42 \
  --n-modes 120 --mode-counts 5,10,20,40,80,120 \
  --modes-per-frame 5
```

The four reconstruction methods can be regenerated with these compact
exemplary runs. Each command uses its own method-labelled filenames in
`spectral_reconstruction/output/`:

```bash
# Direct projection of a smooth signed-distance target.
python spectral_reconstruction/main.py \
  --reconstruction-method projection --target-type tanh_distance \
  --letter S --seed 42 --n-modes 120 --mode-counts 5,20,60,120

# Weighted letter/background blend, including a lambda animation.
python spectral_reconstruction/main.py \
  --reconstruction-method random_background --letter S --seed 42 \
  --background-seed 7 --background-lambda 1.0 --n-modes 120 \
  --mode-counts 20,60,120

# Filled-glyph boundary constrained to be a nodal set.
python spectral_reconstruction/main.py \
  --reconstruction-method nullspace --letter S --seed 42 \
  --background-seed 7 --nullspace-constraint-points 24 \
  --n-modes 120 --mode-counts 40,80,120

# Thin, manually defined single-stroke S constrained to be a nodal line.
python spectral_reconstruction/main.py \
  --reconstruction-method stroke_nullspace --stroke-letter S --seed 42 \
  --stroke-background-seed 7 --stroke-constraint-points 24 \
  --n-modes 120 --mode-counts 40,80,120
```

To generate a random eigenmode field constrained to vanish along the letter
boundary, use the nullspace method:

```bash
python spectral_reconstruction/main.py \
  --reconstruction-method nullspace \
  --n-modes 120 --nullspace-constraint-points 24 \
  --background-seed 42 --background-amplitude 0.5
```

For a thin single-stroke `S` centerline instead of a filled glyph boundary:

```bash
python spectral_reconstruction/main.py \
  --reconstruction-method stroke_nullspace \
  --stroke-letter S --stroke-constraint-points 24 \
  --stroke-background-seed 42 --stroke-background-amplitude 0.5
```

The script writes a random mesh, FEM HDF5 result, comparison figure, relative
mass-weighted L2 error plot, NumPy spectral data, and an MP4 animation to
`output/` by default. Use `--output-dir` to select another directory. Use
`--no-show-field` or `--no-show-target` to focus on reconstructed zero contours
or omit the target outline.
Use `--no-show-contours` to suppress zero-contour overlays. Use
`--absolute-square` to display `|d_N|^2` instead of the signed reconstruction
field; projection coefficients, reconstruction errors, and contour extraction
remain based on the signed field. The default artistic visualization is the
smooth `silhouette` mapping; `continuous` and `binary` are also available.

Important options:

- `--letter`, `--font`, `--letter-size`, `--letter-center`: target glyph.
- `--domain-scale`: scale the random FEM domain relative to the glyph; the
  default `1.5` makes the outer shape larger around the letter.
- `--seed`: reproducible random outer boundary.
- `--with-hole`: restore the optional randomly perturbed central hole.
- `--hole-min-radius`, `--hole-max-radius`: bounds for the optional hole.
- `--n-modes`: number of FEM eigenmodes to compute and use.
- `--mode-counts`: partial reconstructions shown in the static comparison.
- `--modes-per-frame`: spectral resolution of the animation.
- `--target-type signed_distance|tanh_distance`: choose the original or smooth
  target; `tanh_distance` is the default.
- `--transition-alpha`: transition width as a fraction of letter height.
- `--transition-alphas`: widths used for the fixed-mode transition comparison.
- `--transition-comparison-modes`: fixed mode count for that comparison.
- `--visualization continuous|binary|silhouette`: reconstruction display style.
- `--silhouette-scale`: width of the smooth silhouette mapping.
- `--reconstruction-method projection|random_background|nullspace|stroke_nullspace`:
  select direct projection, weighted random-background least squares, filled
  glyph nullspace, or single-stroke nullspace.
- `--background-sigma`: boundary-weight width as a fraction of letter height.
- `--background-lambda`: background penalty; larger values preserve more
  background.
- `--background-amplitude`, `--background-seed`: random background strength and
  reproducibility controls.
- `--lambda-start`, `--lambda-end`: lambda range for the random-background
  animation.
- `--regularization`: normal-equation regularization for robustness.
- `--nullspace-constraint-points`, `--nullspace-tolerance`: number of sampled
  boundary constraints and relative SVD rank tolerance.
- `--constraint-point-counts`, `--constraint-comparison-modes`: settings for
  the nullspace constraint-count comparison.
- `--stroke-letter`, `--stroke-scale`, `--stroke-width`: configure the initial
  manually defined single-stroke `S` and its thin diagnostic target buffer.
- `--stroke-constraint-points`, `--stroke-constraint-tolerance`: configure
  centerline constraints and SVD rank tolerance.
- `--stroke-background-seed`, `--stroke-background-amplitude`: control the
  reproducible stroke-nullspace background.
- `--stroke-background-variation`: vary backgrounds in the stroke animation
  while retaining the same centerline constraints.
- `--show-target`: overlay the original letter outline.
- `--show-mesh`: show the FEM mesh in the target panel.
- `--quality-plot`: path for the L2/IoU quality figure.
- `--transition-comparison`: path for the transition-width comparison figure.
- `--mesh-size`: Gmsh mesh size; smaller values produce a finer, more expensive mesh.

The FEM problem uses the existing Dirichlet boundary conditions. Consequently,
the eigenfunctions vanish at the outer domain boundary while the signed-distance
target generally does not, so boundary artifacts are expected. The field error
is a mass-weighted L2 measure. The additional area-weighted negative-region IoU
focuses on silhouette quality rather than vertex density. Smaller transition
widths preserve sharper boundaries but generally require more modes; larger
widths are smoother and often more recognizable at low mode counts.

The `random_background` method minimizes a weighted quadratic objective: near
the letter boundary it follows the target, while away from the boundary it
follows a seeded random eigenmode field. Its animation varies lambda from
`--lambda-start` to `--lambda-end`, so large lambda shows more background and
small lambda emphasizes the letter.

The `nullspace` method samples the glyph boundary, evaluates the FEM modes at
those arbitrary points, and projects a seeded random coefficient vector into
the SVD nullspace of the resulting constraint matrix. The program reports the
effective rank, nullspace dimension, sampled and dense boundary residuals, and
skips mode counts with no nontrivial nullspace. A positive nullspace guarantees
the sampled nodal constraints, not necessarily a recognizable letter or the
absence of other zero contours.

The `stroke_nullspace` method applies the same construction to an ordered,
approximately arc-length-uniform centerline. The initial implementation
provides a manually defined uppercase `S`; it is intentionally not a general
font skeletonizer. A nodal line may continue beyond the endpoints of an open
stroke, and satisfying centerline constraints alone does not guarantee that
the desired stroke is the only zero contour.

Font conversion is shared through `src/chladni_eigenmodes/font_utils.py` and
preserves multiple glyph components and interior holes. The experiment reuses
`random_shape.py` and `fem_solver.py`; it does not require the notebook to be
executed first.
