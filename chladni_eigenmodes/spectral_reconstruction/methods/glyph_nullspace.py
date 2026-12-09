"""Filled-glyph nullspace reconstruction primitives."""

import numpy as np


def project_background(constraint_matrix, eigenvectors, background_coefficients, tolerance=1e-8, amplitude=1.0):
    """Project coefficients onto the numerical nullspace of a glyph constraint matrix."""
    matrix = np.asarray(constraint_matrix, dtype=float)
    _, singular_values, vh = np.linalg.svd(matrix, full_matrices=True)
    scale = max(float(singular_values[0]), np.finfo(float).eps) if len(singular_values) else 1.0
    rank = int(np.count_nonzero(singular_values > tolerance * scale))
    nullity = matrix.shape[1] - rank
    if nullity <= 0:
        raise ValueError(f"no nontrivial nullspace (rank={rank}, modes={matrix.shape[1]})")
    basis = vh[rank:].T
    coefficients = basis @ (basis.T @ np.asarray(background_coefficients)[: matrix.shape[1]])
    field = coefficients @ np.asarray(eigenvectors)[: matrix.shape[1]]
    peak = max(float(np.max(np.abs(field))), np.finfo(float).eps)
    coefficients *= amplitude / peak
    return coefficients, coefficients @ np.asarray(eigenvectors)[: matrix.shape[1]], basis, singular_values

