import unittest

import numpy as np

from chladni_eigenmodes.harmonic_response import (
    integrate_envelope,
    quasistatic_amplitudes,
    spatial_amplitude_fields,
    stationary_path,
)
from chladni_eigenmodes.transient_dynamics import ModalSystem


class HarmonicResponseTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        self.triangles = np.array([[0, 1, 2]])
        self.system = ModalSystem(
            self.points,
            self.triangles,
            np.array([4.0, 9.0]),
            np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 0.0]]),
            np.ones(2),
        )
        self.times = np.linspace(0.0, 80.0, 801)

    def test_quasistatic_formula_and_nodal_force(self):
        drive = 1.5
        damping = 0.2
        response = quasistatic_amplitudes(
            self.system, stationary_path((0.4, 0.1)), 2.0, drive, damping, self.times
        )
        expected = 2.0 * np.array([1.0, 0.5 - 0.4]) / (
            np.array([4.0, 9.0]) - drive**2 + 2j * damping * drive
        )
        self.assertTrue(np.allclose(response.amplitudes[0], expected))
        nodal = quasistatic_amplitudes(
            self.system, stationary_path((0.4, 0.2)), 2.0, drive, damping, self.times
        )
        self.assertAlmostEqual(abs(nodal.amplitudes[1, 1]), 0.0, places=12)

    def test_envelope_equilibrium_matches_quasistatic(self):
        drive = 1.5
        damping = 0.2
        path = stationary_path((0.4, 0.1))
        steady = quasistatic_amplitudes(self.system, path, 2.0, drive, damping, self.times)
        response = integrate_envelope(
            self.system, path, 2.0, drive, damping, 80.0,
            samples=len(self.times), integration_dt=0.02,
        )
        self.assertTrue(np.allclose(response.amplitudes[-1], steady.amplitudes[-1], atol=2e-5))

    def test_zero_forcing_homogeneous_decay(self):
        initial = np.array([1.0 + 0.5j, -0.2j])
        response = integrate_envelope(
            self.system, stationary_path((0.4, 0.2)), 0.0, 1.5, 0.2, 2.0,
            samples=101, integration_dt=0.01, initial_amplitudes=initial,
        )
        coefficient = -(
            self.system.frequencies**2 - 1.5**2 + 2j * 0.2 * 1.5
        ) / (2 * 0.2 + 2j * 1.5)
        expected = initial[None, :] * np.exp(response.times[:, None] * coefficient[None, :])
        self.assertTrue(np.allclose(response.amplitudes, expected, atol=2e-7))

    def test_spatial_fields_are_finite_and_nonnegative(self):
        response = quasistatic_amplitudes(
            self.system, stationary_path((0.4, 0.1)), 1.0, 1.5, 0.1, self.times
        )
        fields = spatial_amplitude_fields(self.system, response)
        self.assertTrue(np.all(np.isfinite(fields)))
        self.assertTrue(np.all(fields >= 0.0))


if __name__ == "__main__":
    unittest.main()
