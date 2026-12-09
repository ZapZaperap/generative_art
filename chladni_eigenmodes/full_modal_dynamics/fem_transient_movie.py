"""Entry point for the existing full second-order modal dynamics model."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path


if __name__ == "__main__":
    if "--output" not in sys.argv:
        sys.argv.extend(["--output", str(Path(__file__).parent / "output" / "full_modal_dynamics_transient_rms.mp4")])
    runpy.run_path(str(Path(__file__).parents[1] / "fem_transient_movie.py"), run_name="__main__")
