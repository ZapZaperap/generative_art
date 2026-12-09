"""Helpers for rerunning experiments from saved parameter JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


def add_params_json_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--params-json",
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
            action = actions.get(key)
            if action is None or key == "params_json" or value is None:
                continue
            if action.type is not None and not isinstance(value, action.type):
                value = action.type(value)
            defaults[key] = value
        parser.set_defaults(**defaults)
    return parser.parse_args(argv)
