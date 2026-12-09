"""Optional cProfile support for the overdamped particle simulation."""

from __future__ import annotations

import cProfile
from pathlib import Path
import pstats
from typing import Any, Callable


def profile_simulation(
    simulation: Callable[..., Any],
    simulation_args: tuple[Any, ...],
    simulation_kwargs: dict[str, Any],
    output_dir: str | Path,
    run_id: str,
) -> tuple[Any, Path, Path]:
    """Run only ``simulation`` under cProfile and save raw/text reports."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_path = output_dir / f"{run_id}_overdamped_profile.prof"
    report_path = output_dir / f"{run_id}_overdamped_profile.txt"

    profiler = cProfile.Profile()
    result = profiler.runcall(simulation, *simulation_args, **simulation_kwargs)
    profiler.dump_stats(profile_path)

    with report_path.open("w", encoding="utf-8") as report:
        report.write("Overdamped particle simulation cProfile report\n")
        report.write(f"Raw profile: {profile_path}\n\n")
        report.write("Sorted by cumulative time:\n")
        stats = pstats.Stats(profiler, stream=report)
        stats.strip_dirs().sort_stats("cumulative").print_stats(50)
        report.write("\nSorted by total function time:\n")
        stats.sort_stats("time").print_stats(30)
        report.write("\nRelevant simulation operations:\n")
        stats.sort_stats("cumulative").print_stats(
            r"evaluate|interaction_forces|_confine|_valid_path|_wall_forces|"
            r"query_pairs|KDTree|covers|Point"
        )
        report.write("\nUse the .prof file with: python -m pstats <file>\n")

    return result, profile_path, report_path
