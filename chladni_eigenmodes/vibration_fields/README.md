# Reusable vibration fields

This subproject generates Gaussian-frequency-weighted vibration intensity on
one fixed FEM mesh and stores it in HDF5. The field is independent of particle
dynamics, so it can be reused for many simulations.

There are two field-generation workflows:

1. [`generate_text_morph.py`](./generate_text_morph.py) creates a timeline that
   holds and morphs between multiple glyph potentials.
2. [`run_fixed_letter.py`](../particle_dynamics/overdamped/run_fixed_letter.py)
   uses the same response solver to create a two-frame static field for one
   letter and can immediately run particles on it.

Both workflows write the same reusable HDF5 field format. Once an HDF5 field
exists, use [`simulate.py`](../particle_dynamics/overdamped/simulate.py) to
run particles on either a fixed field or a timeline. Particle-specific
workflow and rendering options are documented in
[`particle_dynamics/overdamped/README.md`](../particle_dynamics/overdamped/README.md).

Generate the default initial → S → hold S → C → hold C experiment with:

```bash
python vibration_fields/generate.py \
  --letter-s S --letter-c C \
  --boundary-condition dirichlet \
  --seed 42 --kappa 500 --initial-kappa 0 --sigma 0.04 \
  --omega 8 --bandwidth 1 --frequency-samples 25 --frequency-span 4 \
  --gamma 0.02 --mesh-size 0.05
```

Use `--field-normalization max` to normalize every generated frame so its
largest nodal intensity is one. Use `--field-normalization integral` to
normalize each frame so the FEM integral over the domain is one. The default
is `none`; normalization is performed during field generation, before the HDF5
frames are written, so particle simulations use the same normalized field.

The HDF5 schema is:

- `mesh/points`, `mesh/triangles`: fixed FEM mesh;
- `time/values`: physical times in seconds;
- `time/morph_parameter`: `0` for the initial state, `1` for S, `2` for C;
- `time/stage`: stage labels;
- `fields/intensity`: unnormalized weighted squared amplitudes.

The selected FEM boundary condition is stored in the HDF5 metadata as
`boundary_condition`. Particle simulations retain their own geometric outer
boundary confinement and do not need to select this setting again.

Field generation accepts the same `--force-profile`, `--force-x`, `--force-y`,
`--force-sigma`, `--force-amplitude`, and `--force-normalization` options as
the internal-potential CLI. The default is the original point force.

Use `--start-at-s` for a three-stage S-hold → S-to-C morph → C-hold timeline.
The stage durations are controlled by `--hold-s-duration`,
`--morph-sc-duration`, and `--hold-c-duration`. Potential interpolation can be
selected with `--morph-interpolation {linear,smoothstep,sigmoid}`; `sigmoid`
uses a normalized logistic curve with gentler start and end transitions.

To morph through an arbitrary uppercase text string, use
[`generate_text_morph.py`](./generate_text_morph.py). It uses the default
DejaVu Sans glyph outlines, caches repeated letters, ignores whitespace, and
accepts equal hold and morph durations. The default timeline starts at the
first letter; use `--no-start-at-first --initial-duration 4` to add an initial
empty-to-first-letter stage:

```bash
python vibration_fields/generate_text_morph.py \
  --text "GENERATIVE ART" \
  --hold-duration 5 --morph-duration 5 \
  --start-at-first --morph-interpolation sigmoid \
  --boundary-condition neumann --force-profile gaussian \
  --force-normalization integral --verbose
```

The text generator uses a random solid domain by default. For a reproducible
circular domain, use `--domain-shape circle`; its radius can be set with
`--circle-radius` (default `1.55`):

```bash
python vibration_fields/generate_text_morph.py \
  --text "GENERATIVE ART" --domain-shape circle --circle-radius 1.55
```

The text experiment stores a numeric letter index in
`time/morph_parameter`: integer values are held letters and intervals between
integers are morphs. Spaces are omitted from the sequence, so the example
contains thirteen letter stages and twelve transitions.

Every generated field also has a `_params.json` sidecar. Any generator can be
rerun from that file with `--params-json PATH`; values explicitly supplied on
the command line override the saved values. For example:

```bash
python vibration_fields/generate.py \
  --params-json vibration_fields/output/<run>_params.json \
  --output vibration_fields/output/rerun.h5
```

By default, `generate_text_morph.py` also writes one combined diagnostic image
beside the HDF5 output. It contains a response panel and an internal-potential
panel for every unique letter, with the imprinted glyph outline overlaid and an
independent colorbar for every panel. Use `--plot-color-scale log` for
logarithmic panels or `--no-plot-letter-responses` to disable the image; use
`--plot-output PATH` to choose its filename.

Frames are chunked and gzip-compressed, and generation writes them one at a
time. `VibrationField` reads only the two neighboring time frames required for
linear temporal interpolation. Spatial interpolation is P1 barycentric
interpolation; its gradient is constant within each triangle and may jump at
triangle boundaries.
