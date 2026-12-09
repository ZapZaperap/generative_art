"""Direct spectral projection reconstruction."""

import numpy as np

from chladni_eigenmodes.spectral_reconstruction import project_field, reconstruct_field


def reconstruct_projection(eigenvectors, mass_matrix, target, mode_counts):
    """Project one target field and reconstruct it at several mode counts."""
    coefficients = project_field(eigenvectors, mass_matrix, target)
    fields = np.asarray(
        [reconstruct_field(eigenvectors, coefficients, count) for count in mode_counts]
    )
    return coefficients, fields

