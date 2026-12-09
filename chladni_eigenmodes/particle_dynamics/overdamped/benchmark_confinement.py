"""Benchmark full and endpoint-only confinement on identical proposals."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
from shapely import contains_xy
from shapely.geometry import Polygon

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from particle_dynamics.overdamped.model import (
    _confine_batch,
    count_endpoint_path_violations,
)


def _run_mode(domain, initial, increments, mode, diagnose=False):
    positions = initial.copy()
    history = np.empty((len(increments) + 1, *positions.shape), dtype=float)
    history[0] = positions
    violations = 0
    for step, increment in enumerate(increments, start=1):
        candidates = positions + increment
        if diagnose and mode == "endpoint":
            violations += count_endpoint_path_violations(domain, positions, candidates)
        positions = _confine_batch(domain, positions, candidates, boundary_confinement=mode)
        history[step] = positions
    return history, violations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--particles", type=int, default=500, help="Number of particles in the benchmark")
    parser.add_argument("--steps", type=int, default=1200, help="Number of integration steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for identical proposals")
    parser.add_argument("--diagnose-endpoint", action="store_true",
                        help="Count endpoint-only movements rejected by full path checks")
    args = parser.parse_args()

    domain = Polygon([
        (0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (1.4, 2.0),
        (1.4, 0.8), (0.6, 0.8), (0.6, 2.0), (0.0, 2.0),
    ])
    rng = np.random.default_rng(args.seed)
    initial = []
    while len(initial) < args.particles:
        batch = rng.uniform(0.05, 1.95, size=(args.particles, 2))
        inside = contains_xy(domain, batch[:, 0], batch[:, 1])
        initial.extend(batch[inside])
    initial = np.asarray(initial[:args.particles])
    increments = rng.normal(scale=0.01, size=(args.steps, args.particles, 2))

    started = time.perf_counter()
    full, _ = _run_mode(domain, initial, increments, "full")
    full_time = time.perf_counter() - started

    started = time.perf_counter()
    endpoint, violations = _run_mode(
        domain, initial, increments, "endpoint", args.diagnose_endpoint
    )
    endpoint_time = time.perf_counter() - started

    difference = float(np.max(np.abs(full - endpoint)))
    print(f"full_seconds={full_time:.6f}")
    print(f"endpoint_seconds={endpoint_time:.6f}")
    print(f"endpoint_speedup={full_time / endpoint_time:.3f}x")
    print(f"max_trajectory_difference={difference:.3e}")
    if args.diagnose_endpoint:
        print(f"endpoint_path_violations={violations}")


if __name__ == "__main__":
    main()
