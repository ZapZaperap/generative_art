import unittest

import numpy as np
from scipy.sparse import diags
from shapely.geometry import Polygon

from chladni_eigenmodes.font_utils import text_to_shapely
from chladni_eigenmodes.spectral_reconstruction import (
    project_field,
    reconstruction_errors,
    reconstruct_field,
    signed_distance_to_geometry,
)


class SpectralReconstructionTests(unittest.TestCase):
    def test_signed_distance_signs_and_hole(self):
        geometry = Polygon(
            [(0, 0), (4, 0), (4, 4), (0, 4)],
            holes=[[(1, 1), (3, 1), (3, 3), (1, 3)]],
        )
        samples = np.array([[0.5, 0.5], [0.5, 2.0], [2.0, 2.0], [5.0, 2.0]])
        distance = signed_distance_to_geometry(samples, geometry)
        self.assertLess(distance[0], 0.0)
        self.assertLess(distance[1], 0.0)
        self.assertGreater(distance[2], 0.0)
        self.assertGreater(distance[3], 0.0)

    def test_projection_and_reconstruction(self):
        modes = np.eye(3)
        mass = diags([2.0, 3.0, 4.0])
        target = np.array([1.0, -2.0, 0.5])
        coefficients = project_field(modes, mass, target)
        self.assertTrue(np.allclose(coefficients, mass.diagonal() * target))
        self.assertTrue(np.allclose(reconstruct_field(modes, coefficients), coefficients))

    def test_mass_weighted_error_does_not_increase_with_modes(self):
        modes = np.diag([1.0, 1.0 / np.sqrt(2.0), 0.5])
        mass = diags([1.0, 2.0, 4.0])
        target = np.array([1.0, 2.0, 3.0])
        coefficients = project_field(modes, mass, target)
        fields = np.array([
            reconstruct_field(modes, coefficients, 1),
            reconstruct_field(modes, coefficients, 2),
            reconstruct_field(modes, coefficients, 3),
        ])
        errors = reconstruction_errors(target, fields, mass)
        self.assertTrue(np.all(np.diff(errors) <= 1e-12))

    def test_font_geometry_preserves_holes(self):
        glyph = text_to_shapely("O", font="DejaVu Sans", size=1.0)
        self.assertTrue(glyph.is_valid)
        self.assertGreater(glyph.area, 0.0)
        self.assertGreater(sum(len(polygon.interiors) for polygon in getattr(glyph, "geoms", [glyph])), 0)


if __name__ == "__main__":
    unittest.main()
