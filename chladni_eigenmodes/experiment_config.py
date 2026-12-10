"""Helpers for rerunning experiments from saved parameter JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def add_params_json_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--params-json",
        "--json-params",
        type=Path,
        default=None,
        help="Load run parameters from this JSON file; explicit CLI arguments override them",
    )


def parse_args_with_params(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse CLI arguments, using a saved JSON as defaults when requested."""
    preliminary, _ = parser.parse_known_args(argv)
    params_path = preliminary.params_json
    if params_path is not None:
        with params_path.open(encoding="utf-8") as parameter_file:
            saved = json.load(parameter_file)
        if not isinstance(saved, dict):
            raise ValueError(f"parameter JSON must contain an object: {params_path}")

        actions = {action.dest: action for action in parser._actions}
        defaults = {}
        for key, value in saved.items():
            if key == "diffusion" and "diffusion_coefficient" in saved:
                # Saved runs may contain both names; the canonical field wins.
                continue
            if key == "output_file" and "output" in actions and "output" not in saved:
                key = "output"
            action = actions.get(key)
            if action is None or key == "params_json" or value is None:
                continue
            if action.type is not None and not isinstance(value, action.type):
                value = action.type(value)
            defaults[key] = value
        if "output_dir" in actions and "output_dir" not in saved:
            defaults["output_dir"] = params_path.parent
        parser.set_defaults(**defaults)
    return parser.parse_args(argv)


def replay_output_path(params_json: Path | None, suffix: str) -> Path | None:
    """Infer a replay output path beside the parameter JSON, if provided."""
    if params_json is None:
        return None
    stem = params_json.stem.removesuffix("_params")
    return params_json.parent / f"{stem}{suffix}"


def parameter_output_path(
    params_json: Path | None,
    default: Path,
    explicit: Path | None = None,
) -> Path:
    """Return an optional parameter-output path without overwriting input JSON."""
    if params_json is None:
        return explicit or default
    if explicit is not None and explicit.resolve() != params_json.resolve():
        return explicit
    return None
