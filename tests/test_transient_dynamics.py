import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from chladni_eigenmodes.transient_dynamics import (
    ModalSystem,
    PointLoadEvaluator,
    cycle_averaged_rms,
    integrate_modal_response,
    load_modal_system,
    stationary_path,
)


class TransientDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        self.triangles = np.array([[0, 1, 2]])
        self.system = ModalSystem(
            self.points,
            self.triangles,
            np.array([4.0]),
            np.ones((1, 3)),
            np.ones(1),
        )
        self.point = np.array([0.4, 0.2])

    def test_barycentric_point_evaluation_and_nodal_force(self):
        evaluator = PointLoadEvaluator(self.points, self.triangles)
        self.assertTrue(np.allclose(evaluator.modal_values(self.point, self.system.eigenvectors), 1.0))
        nodal_system = ModalSystem(
            self.points,
            self.triangles,
            np.array([4.0]),
            np.array([[1.0, -1.0, 0.0]]),
            np.ones(1),
        )
        response = integrate_modal_response(
            nodal_system,
            stationary_path(self.point),
            force_amplitude=1.0,
            drive_frequency=1.5,
            damping=0.1,
            total_time=2.0,
        )
        self.assertLess(np.max(np.abs(response.q)), 1e-10)

    def test_stationary_response_approaches_harmonic_steady_state(self):
        drive = 1.5
        damping = 0.2
        response = integrate_modal_response(
            self.system,
            stationary_path(self.point),
            force_amplitude=1.0,
            drive_frequency=drive,
            damping=damping,
            total_time=60.0,
            samples_per_cycle=48,
        )
        force = 1.0
        expected_amplitude = force / np.sqrt((4.0 - drive**2) ** 2 + (2.0 * damping * drive) ** 2)
        late = response.q[-int(len(response.q) * 0.1) :, 0]
        measured_amplitude = (late.max() - late.min()) / 2.0
        self.assertAlmostEqual(measured_amplitude, expected_amplitude, delta=0.02)

    def test_zero_force_free_decay(self):
        response = integrate_modal_response(
            self.system,
            stationary_path(self.point),
            force_amplitude=0.0,
            drive_frequency=1.5,
            damping=0.2,
            total_time=5.0,
            initial_q=np.array([1.0]),
        )
        self.assertAlmostEqual(response.q[0, 0], 1.0, places=8)
        self.assertLess(np.max(np.abs(response.q[-20:, 0])), 1.0)

    def test_integration_timestep_refinement(self):
        coarse = integrate_modal_response(
            self.system,
            stationary_path(self.point),
            force_amplitude=1.0,
            drive_frequency=1.5,
            damping=0.2,
            total_time=5.0,
            integration_dt=0.05,
        )
        fine = integrate_modal_response(
            self.system,
            stationary_path(self.point),
            force_amplitude=1.0,
            drive_frequency=1.5,
            damping=0.2,
            total_time=5.0,
            integration_dt=0.025,
        )
        self.assertLess(abs(coarse.q[-1, 0] - fine.q[-1, 0]), 1e-5)

    def test_mass_normalization_and_rms_properties(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = Path(directory) / "test_fem.h5"
            with h5py.File(filename, "w") as file:
                file.create_group("mesh")
                file.create_group("modes")
                file.create_dataset("mesh/points", data=self.points)
                file.create_dataset("mesh/triangles", data=self.triangles)
                file.create_dataset("modes/eigenvalues", data=np.array([4.0]))
                file.create_dataset("modes/eigenvectors", data=np.ones((1, 3)))
            system = load_modal_system(filename, 1)
        self.assertTrue(np.allclose(system.mass_norms_before_normalization, 0.5))
        response = integrate_modal_response(
            system,
            stationary_path(self.point),
            force_amplitude=1.0,
            drive_frequency=1.5,
            damping=0.2,
            total_time=2.0,
        )
        rms = cycle_averaged_rms(
            system, response, 1.5, np.linspace(0.0, 2.0, 5)
        )
        self.assertTrue(np.all(np.isfinite(rms)))
        self.assertTrue(np.all(rms >= 0.0))


if __name__ == "__main__":
    unittest.main()
