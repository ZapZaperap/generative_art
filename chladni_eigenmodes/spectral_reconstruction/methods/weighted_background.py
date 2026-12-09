"""Weighted random-background reconstruction."""

import numpy as np

from chladni_eigenmodes.spectral_reconstruction import solve_weighted_background_reconstruction


def reconstruct_weighted_background(
    eigenvectors,
    mass_matrix,
    target,
    background,
    letter_weight,
    background_lambda,
    mode_counts,
    regularization=1e-10,
):
    """Solve the weighted background problem for several mode counts."""
    return np.asarray(
        [
            solve_weighted_background_reconstruction(
                eigenvectors,
                mass_matrix,
                target,
                background,
                letter_weight,
                background_lambda,
                n_modes=count,
                regularization=regularization,
            )
            for count in mode_counts
        ]
    )

