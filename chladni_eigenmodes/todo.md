# TODO

## Remove the legacy particle-diffusion parameter

The overdamped particle simulation now uses `diffusion_coefficient` as the
canonical Brownian diffusion parameter. The older `diffusion` parameter is
still retained as a compatibility alias for existing command lines,
parameter JSON files, and direct `ParticleParameters` callers.

Plan:

- [ ] Decide on and document a deprecation window for old `diffusion` inputs.
- [ ] Update examples and documentation to use only
      `--noise-model brownian --diffusion-coefficient D`.
- [ ] Ensure parameter replay accepts old JSON files during the deprecation
      window, while newly written parameter files contain only the canonical
      field.
- [ ] Fix and test CLI precedence/conflict handling so a legacy
      `--diffusion` value can be translated reliably without conflicting with
      the canonical default.
- [ ] Add a deprecation warning for `--diffusion` and for direct construction
      with `ParticleParameters(diffusion=...)` where practical.
- [ ] Search the repository and any experiment scripts for remaining legacy
      uses, and migrate them to `diffusion_coefficient`.
- [ ] After the deprecation window, remove the `diffusion` CLI option, the
      dataclass field, the fallback in `resolved_noise()`, and related
      validation/serialization code.
- [ ] Remove compatibility tests only after replacing them with tests that
      verify old inputs are intentionally rejected and canonical inputs retain
      identical simulation behavior.
- [ ] Update the overdamped-particle README and rerun representative
      deterministic and Brownian simulations to verify the migration.

Completion criteria:

- No production code, documentation, examples, or new parameter files use
  `diffusion` as a separate parameter.
- `diffusion_coefficient` is the sole source of Brownian diffusion behavior.
- Existing experiment results remain reproducible from their archived
  canonical parameter files.
