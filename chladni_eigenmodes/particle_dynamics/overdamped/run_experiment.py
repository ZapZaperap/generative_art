"""Run the initial S-to-C vibration and particle experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

from vibration_fields.generate import _parser as field_parser, generate_field
from particle_dynamics.overdamped.model import ParticleParameters, simulate
from particle_dynamics.overdamped.visualize import render_movie


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Output directory")
    parser.add_argument("--field-output", type=Path, default=OUTPUT_DIR / "vibration_field_S_to_C.h5", help="HDF5 path for the generated S-to-C field")
    parser.add_argument("--n-particles", type=int, default=250, help="Number of particles in each comparison run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for field and particle initialization")
    parser.add_argument("--noise-model", choices=("none", "brownian"), default="none", help="Particle noise model")
    parser.add_argument("--diffusion-coefficient", type=float, default=0.0, help="Brownian diffusion coefficient")
    parser.add_argument("--noise-seed", type=int, default=None, help="Optional seed for Brownian noise")
    parser.add_argument("--boundary-confinement", choices=("full", "endpoint"), default="full",
                        help="Particle boundary mode; full preserves segment safety")
    parser.add_argument("--color-scale", choices=("linear", "log"), default="linear",
                        help="Colorbar scale for the vibration-field background")
    args = parser.parse_args()
    field_args = field_parser().parse_args([])
    field_args.output = args.field_output
    field_args.seed = args.seed
    field_path = generate_field(field_args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for interaction in ("none", "soft_repulsion"):
        parameters = ParticleParameters(
            n_particles=args.n_particles, seed=args.seed, interaction=interaction,
            attraction=0.01, particle_radius=0.015, repulsion_strength=1.0,
            dt=0.02, output_interval=0.1, diffusion=0.0,
            noise_model=args.noise_model,
            diffusion_coefficient=args.diffusion_coefficient,
            noise_seed=args.noise_seed,
            boundary_confinement=args.boundary_confinement,
        )
        stem = f"overdamped_particles_S_to_C_{interaction}"
        trajectories = simulate(
            field_path, parameters, args.output_dir / f"{stem}_trajectories.h5", progress=True
        )
        movie = render_movie(
            field_path, trajectories, args.output_dir / f"{stem}.mp4", fps=12, progress=True,
            color_scale=args.color_scale
        )
        print(f"Saved {movie}")


if __name__ == "__main__":
    main()
