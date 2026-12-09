"""Stage-based timelines for potential morphing experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Timeline:
    """Sampled physical timeline with morph parameters and stage labels."""

    times: np.ndarray
    morph_parameter: np.ndarray
    stages: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.times.ndim != 1 or self.morph_parameter.ndim != 1:
            raise ValueError("timeline arrays must be one-dimensional")
        if len(self.times) < 2 or len(self.times) != len(self.morph_parameter):
            raise ValueError("timeline arrays must contain matching values and at least two samples")
        if np.any(~np.isfinite(self.times)) or np.any(np.diff(self.times) <= 0):
            raise ValueError("timeline times must be finite and strictly increasing")
        if len(self.stages) != len(self.times):
            raise ValueError("there must be one stage label per timeline sample")

    @property
    def duration(self) -> float:
        return float(self.times[-1])


def _stage_samples(start: float, end: float, duration: float, sample_interval: float, label: str):
    if duration <= 0 or sample_interval <= 0:
        raise ValueError("stage durations and sample_interval must be positive")
    offsets = np.arange(0.0, duration, sample_interval, dtype=float)
    offsets = np.concatenate((offsets, [duration]))
    fraction = offsets / duration
    values = start + (end - start) * fraction
    return offsets, values, [label] * len(values)


def build_timeline(
    morph_duration: float = 4.0,
    hold_s_duration: float = 4.0,
    morph_sc_duration: float = 4.0,
    hold_c_duration: float = 4.0,
    sample_interval: float = 0.1,
    start_at_s: bool = False,
) -> Timeline:
    """Build a letter timeline, optionally starting immediately at S.

    The default has initial-to-S, S-hold, S-to-C and C-hold stages. With
    ``start_at_s=True``, it has only S-hold, S-to-C and C-hold stages. The
    morph parameter is 0 for the initial potential, 1 for S, and 2 for C.
    """
    if start_at_s:
        stages = [
            _stage_samples(1.0, 1.0, hold_s_duration, sample_interval, "hold_S"),
        ]
    else:
        stages = [
            _stage_samples(0.0, 1.0, morph_duration, sample_interval, "morph_initial_to_S"),
            _stage_samples(1.0, 1.0, hold_s_duration, sample_interval, "hold_S"),
        ]
    stages.extend([
        _stage_samples(1.0, 2.0, morph_sc_duration, sample_interval, "morph_S_to_C"),
        _stage_samples(2.0, 2.0, hold_c_duration, sample_interval, "hold_C"),
    ])
    times = []
    morph = []
    labels = []
    elapsed = 0.0
    for index, (offsets, values, stage_labels) in enumerate(stages):
        if index:
            offsets = offsets[1:]
            values = values[1:]
            stage_labels = stage_labels[1:]
        times.extend(elapsed + offsets)
        morph.extend(values)
        labels.extend(stage_labels)
        elapsed += stages[index][0][-1]
    return Timeline(np.asarray(times), np.asarray(morph), tuple(labels))


def build_text_timeline(
    letter_count: int,
    hold_duration: float = 4.0,
    morph_duration: float = 4.0,
    sample_interval: float = 0.1,
    start_at_first: bool = True,
    initial_duration: float = 4.0,
) -> Timeline:
    """Build a timeline for sequentially morphing through ``letter_count`` letters.

    Morph parameters are ``0, 1, ...`` for the letters.  When
    ``start_at_first`` is false, parameter ``-1`` denotes an empty potential
    and the first letter is introduced over ``initial_duration``.
    """
    if letter_count < 1:
        raise ValueError("letter_count must be positive")
    if hold_duration <= 0 or morph_duration <= 0 or sample_interval <= 0:
        raise ValueError("hold_duration, morph_duration and sample_interval must be positive")
    if not start_at_first and initial_duration <= 0:
        raise ValueError("initial_duration must be positive when start_at_first is false")
    stages = []
    if not start_at_first:
        stages.append(_stage_samples(-1.0, 0.0, initial_duration, sample_interval, "morph_initial_to_first"))
    stages.append(_stage_samples(0.0, 0.0, hold_duration, sample_interval, "hold_0"))
    for index in range(1, letter_count):
        stages.append(_stage_samples(index - 1.0, float(index), morph_duration, sample_interval, f"morph_{index - 1}_to_{index}"))
        stages.append(_stage_samples(float(index), float(index), hold_duration, sample_interval, f"hold_{index}"))
    times = []
    morph = []
    labels = []
    elapsed = 0.0
    for index, (offsets, values, stage_labels) in enumerate(stages):
        if index:
            offsets = offsets[1:]
            values = values[1:]
            stage_labels = stage_labels[1:]
        times.extend(elapsed + offsets)
        morph.extend(values)
        labels.extend(stage_labels)
        elapsed += stages[index][0][-1]
    return Timeline(np.asarray(times), np.asarray(morph), tuple(labels))
