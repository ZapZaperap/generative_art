"""Single-stroke letter nullspace reconstruction."""

from __future__ import annotations

import numpy as np


def stroke_constraint_matrix(evaluator, stroke_points: np.ndarray, eigenvectors: np.ndarray) -> np.ndarray:
    """Evaluate mass-normalized FEM modes at sampled stroke points."""
    return np.vstack(
        [evaluator.modal_values(point, eigenvectors) for point in np.asarray(stroke_points)]
    )


def project_background_to_nullspace(
    constraint_matrix: np.ndarray,
    eigenvectors: np.ndarray,
    background_coefficients: np.ndarray,
    tolerance: float = 1e-8,
    amplitude: float = 1.0,
):
    """Project background coefficients into the numerical nullspace of C."""
    matrix = np.asarray(constraint_matrix, dtype=float)
    modes = np.asarray(eigenvectors, dtype=float)
    background = np.asarray(background_coefficients, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(background):
        raise ValueError("constraint matrix and background dimensions do not match")
    if modes.ndim != 2 or modes.shape[0] != len(background):
        raise ValueError("eigenvectors and background dimensions do not match")
    if tolerance <= 0 or not np.isfinite(tolerance):
        raise ValueError("tolerance must be finite and positive")
    _, singular_values, vh = np.linalg.svd(matrix, full_matrices=True)
    scale = max(float(singular_values[0]), np.finfo(float).eps) if len(singular_values) else 1.0
    rank = int(np.count_nonzero(singular_values > tolerance * scale))
    nullity = matrix.shape[1] - rank
    if nullity <= 0:
        raise ValueError(
            f"no nontrivial nullspace (constraints={matrix.shape[0]}, modes={matrix.shape[1]}, rank={rank})"
        )
    basis = vh[rank:].T
    coefficients = basis @ (basis.T @ background)
    field = coefficients @ modes
    peak = max(float(np.max(np.abs(field))), np.finfo(float).eps)
    coefficients = coefficients * (amplitude / peak)
    field = coefficients @ modes
    return {
        "coefficients": coefficients,
        "field": field,
        "basis": basis,
        "singular_values": singular_values,
        "rank": rank,
        "nullity": nullity,
        "residual": float(np.max(np.abs(matrix @ coefficients))),
    }

