"""Normalization helpers for stored vibration-field frames."""

from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.sparse import csr_matrix

FieldNormalization = Literal["none", "max", "integral"]


def normalize_intensity(
    intensity: np.ndarray,
    mass_matrix: csr_matrix,
    normalization: str,
) -> np.ndarray:
    """Normalize one non-negative FEM intensity frame.

    ``max`` scales the largest nodal value to one. ``integral`` scales the
    integral of the P1 field over the FEM domain to one using the mass matrix.
    A zero frame is returned unchanged because it has no meaningful scale.
    """
    if normalization not in {"none", "max", "integral"}:
        raise ValueError("normalization must be 'none', 'max' or 'integral'")
    values = np.asarray(intensity, dtype=float)
    if values.ndim != 1 or values.shape[0] != mass_matrix.shape[0]:
        raise ValueError("intensity must be a vector matching the FEM mass matrix")
    if not np.all(np.isfinite(values)):
        raise ValueError("intensity must contain only finite values")
    if normalization == "none":
        return values
    if normalization == "max":
        scale = float(np.max(values))
    else:
        scale = float(np.ones(values.shape[0]) @ (mass_matrix @ values))
    if scale <= np.finfo(float).eps:
        return values.copy()
    return values / scale
