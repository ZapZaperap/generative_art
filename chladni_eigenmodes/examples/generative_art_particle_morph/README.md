# Generative-art particle morph example

This example shows the complete workflow from a text-morphing vibration field
to a clean particle artwork. The committed WebP is
[`generative_art_particle_morph.webp`](./generative_art_particle_morph.webp).
The generated vibration-field HDF5 and particle trajectory are intentionally
not committed; both are reproducible from the parameter files in this
directory.

Run the commands from the `chladni_eigenmodes/` directory.

## 1. Generate the vibration timeline

The field generator uses a filled, finite-area glyph potential on a random
solid FEM domain and morphs through `GENERATIVE ART`:

```bash
python vibration_fields/generate_text_morph.py \
  --params-json examples/generative_art_particle_morph/vibration_field_params.json
```

This writes the reusable field to
`vibration_fields/output/generative_art_particle_morph_field.h5`.

## 2. Run the particle simulation and render the artwork

The particle experiment uses independent Brownian particles, a logarithmic
field normalization, the Plasma colormap, white particles, and a transparent
clean WebP renderer:

```bash
python particle_dynamics/overdamped/simulate.py \
  --params-json examples/generative_art_particle_morph/particle_simulation_params.json
```

The trajectory is written to the ignored particle output directory, while the
WebP is written to this example directory. Re-running the command overwrites
the existing trajectory and WebP.

The canonical generator remains
[`vibration_fields/generate_text_morph.py`](../../vibration_fields/generate_text_morph.py);
it is referenced rather than copied here so that the example cannot drift
from the implementation.
