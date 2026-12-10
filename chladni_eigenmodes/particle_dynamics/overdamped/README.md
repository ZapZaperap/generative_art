# Overdamped particle dynamics

This experiment reads an existing vibration-field HDF5 file and evolves
particles with

```text
dr = mobility * (-attraction * grad(I) + interactions + wall) * dt
     + sqrt(2 * D * dt) * dW
```

The default `noise_model=none` is deterministic. Set
`noise_model=brownian` and `diffusion_coefficient=D` to add independent
Euler–Maruyama displacements. In two dimensions, an unconstrained particle
has mean squared displacement `4 * D * t`. `noise_seed` gives reproducible
noise independently of the particle initialization seed. The legacy
`diffusion` argument remains accepted by `simulate.py` as an alias.

`interaction=none` gives
independent particles; `interaction=soft_repulsion` uses a short-range
harmonic overlap force found with `scipy.spatial.cKDTree`. `boundary=hard`
uses a fast endpoint-first confinement check, while `boundary=soft` adds a
wall force and retains a hard finite-radius safeguard. Use
`boundary_confinement=full` is the default and validates complete segments in
non-convex domains. Use `--boundary-confinement endpoint` for the faster
endpoint-only mode; it checks only proposed endpoints and projects outside
endpoints to the boundary, so it intentionally permits leave-and-re-enter
movements in non-convex domains. The legacy `--strict-boundary-path` option is
still accepted by `simulate.py` and forces full checks.

Confinement is evaluated in batches with prepared/vectorized Shapely
predicates. Convex domains retain the endpoint-fast path; non-convex domains
validate complete segments before accepting proposals, so particles cannot
leave and re-enter through a concavity undetected.

Compare the two confinement modes on identical proposals with:

```bash
python particle_dynamics/overdamped/benchmark_confinement.py \
  --particles 500 --steps 1200 --diagnose-endpoint
```

The optional diagnostic counts endpoint-only movements that full path checks
would reject; it is separate from production simulation.

Run both initial experiments, generating the field and reusing it for both
particle variants:

```bash
python particle_dynamics/overdamped/run_experiment.py
```

Or run a different simulation against an existing field:

```bash
python particle_dynamics/overdamped/simulate.py \
  particle_dynamics/overdamped/output/vibration_field_S_to_C.h5 \
  --n-particles 250 --mobility 1 --attraction 0.01 \
  --diffusion 0 --interaction soft_repulsion \
  --particle-radius 0.015 --repulsion-strength 1 \
  --boundary hard --dt 0.02 --output-interval 0.1
```

The simulation writes a `_params.json` sidecar. Pass it back with
`--params-json PATH` (or `--json-params PATH`) to rerun the configuration;
explicit command-line values take precedence. This also supplies the
positional field path, so the field argument can be omitted when it is present
in the saved JSON. When replaying a saved run, its `trajectory_file` and
`movie_file` paths are reused, so those outputs are overwritten instead of
creating new timestamped files. If either is absent, its path is inferred from
the input JSON name and directory. The input JSON is never overwritten; run
metadata is not written during replay unless `--parameter-file` is explicitly
supplied. Use `--trajectory-file`, `--movie-file`, or `--parameter-file` to
override these paths.

To visualize convergence from a random initial configuration toward the
low-intensity structure of a fixed `S`, use:

```bash
python particle_dynamics/overdamped/run_fixed_letter.py \
  --letter S --boundary-condition dirichlet --duration 24 --attraction 0.25 \
  --kappa 500 --sigma 0.04 --omega 8 \
  --bandwidth 1 --gamma 0.02
```

This uses the same Gaussian-response solver as the field generator, but takes a
static shortcut: it assembles the `S` potential once, solves the 25-frequency
response once, and stores only two identical field frames at the start and end
of the experiment. It then starts particles from a seeded random
configuration, uses deterministic dynamics with soft repulsion, and enables
trajectory trails only when `--trails` is explicitly supplied. By default the
movie has no trails and reuses one static background and one scatter artist.
If trails are enabled, they are rendered with one `LineCollection` instead of
one Matplotlib line artist per particle.

The fixed-letter command also accepts the field forcing options
`--force-profile {point,gaussian,uniform}`, `--force-x`, `--force-y`,
`--force-sigma`, `--force-amplitude`, and `--force-normalization`.

Particle trails are enabled with `--trails`. By default they retain the full
history. To render only a fading recent history, set
`--trail-duration SECONDS`; segments older than that duration are removed from
the rendered collection. `--trail-alpha`, `--trail-width`, and
`--trail-fade-power` control the maximum opacity, line width, and opacity
falloff respectively. For example:

```bash
python particle_dynamics/overdamped/simulate.py \
  --json-params particle_dynamics/overdamped/output/noninteraction_exp_03.json \
  --trails --trail-duration 5 --trail-fade-power 1.5
```

For artwork-oriented output, use `--clean`. This removes the title, axes,
annotations, and colorbar while retaining the field, particles, and optional
trails. Clean output uses a transparent background by default. The field
palette is selected with `--field-colormap`, independently of the numeric
normalization selected by `--color-scale`; `--particle-color` controls the
particles and trails. When no movie path is supplied, clean or transparent
output defaults to WebP; otherwise the output format is selected from the
movie filename (`.mp4`, `.webp`, `.gif`, or `.apng`). For example:

```bash
python particle_dynamics/overdamped/simulate.py \
  --params-json particle_dynamics/overdamped/output/noninteraction_exp_03.json \
  --clean --field-colormap viridis --particle-color white \
  --movie-file particle_dynamics/overdamped/output/noninteraction_exp_03_clean.webp
```

WebP is recommended for compact looping website artwork. GIF is more widely
supported but has limited color and transparency quality; MP4 does not retain
the transparent background.

It also accepts `--noise-model {none,brownian}`,
`--diffusion-coefficient`, and `--noise-seed`. For example, to compare
deterministic and Brownian runs using the same precomputed field and initial
positions:

```bash
FIELD=particle_dynamics/overdamped/output/vibration_field_S_to_C.h5
INITIAL=particle_dynamics/overdamped/output/initial_positions.npy

python particle_dynamics/overdamped/simulate.py "$FIELD" \
  --initial-positions "$INITIAL" --n-particles 250 \
  --noise-model none --output-dir particle_dynamics/overdamped/output

python particle_dynamics/overdamped/simulate.py "$FIELD" \
  --initial-positions "$INITIAL" --n-particles 250 \
  --noise-model brownian --diffusion-coefficient 0.002 --noise-seed 123 \
  --output-dir particle_dynamics/overdamped/output
```

Noise is added to the complete proposed displacement before the existing
boundary-confinement step. The vibration-field generator is not involved in
noise generation.

Particle integration and MP4 rendering display in-place progress lines with
percentage, elapsed time, and estimated remaining time.

To profile only particle integration in the fixed-letter experiment, add
`--profile` (field generation and MP4 rendering are excluded):

```bash
python particle_dynamics/overdamped/run_fixed_letter.py \
  --n-particles 500 --profile
```

The raw cProfile data and a text report sorted by cumulative and self time are
written to `particle_dynamics/overdamped/output/` with sortable names beginning
with the run timestamp, such as `2026-11-22_18-29-10_overdamped_profile.txt`.
The standalone `simulate.py` entry point accepts the same flag.

The command prints progress for mesh construction, potential assembly, every
stored vibration frame, particle integration, and MP4 rendering. Each message
includes elapsed time; field frames also include an estimated remaining time.

The trajectory HDF5 file stores physical output times, stable particle IDs and
positions. The MP4 uses fixed spatial limits and a single intensity range.
The vibration-gradient force is phenomenological; it is not a complete model
of granular friction, vibration-dependent diffusion, or inertial bouncing.

Unless overridden with `--output-dir` or `--field-output`, all files are
written to `particle_dynamics/overdamped/output/`, independent of the current
working directory.
