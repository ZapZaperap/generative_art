"""Tests for overdamped particle mechanics."""

import h5py
import numpy as np
import pytest
from shapely.geometry import Point, Polygon

from particle_dynamics.overdamped.model import (
    ParticleParameters,
    _confine,
    _confine_batch,
    _confine_reference,
    count_endpoint_path_violations,
    interaction_forces,
    mesh_boundary,
    noise_increment,
    simulate,
)
from vibration_fields.storage import VibrationFieldWriter


def _field(tmp_path):
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    path = tmp_path / "field.h5"
    with VibrationFieldWriter(path, points, triangles, [0.0, 0.5], [0.0, 1.0], ["a", "b"], {}) as writer:
        writer.write_frame(0, np.zeros(4))
        writer.write_frame(1, np.zeros(4))
    return path


def test_repulsion_is_equal_and_opposite():
    positions = np.array([[0.0, 0.0], [0.01, 0.0]])
    forces = interaction_forces(positions, 0.01, 2.0, "soft_repulsion")
    np.testing.assert_allclose(forces[0], -forces[1])
    assert forces[0, 0] > 0


def test_zero_force_particles_stay_stationary(tmp_path):
    field = _field(tmp_path)
    output = tmp_path / "trajectory.h5"
    initial = np.array([[0.25, 0.25], [0.75, 0.75]])
    simulate(field, ParticleParameters(n_particles=2, dt=0.1, output_interval=0.1), output, initial)
    with h5py.File(output, "r") as file:
        positions = np.asarray(file["particles/positions"])
    np.testing.assert_allclose(positions, initial[None, :, :])


def test_zero_noise_matches_explicit_zero_brownian_noise(tmp_path):
    field = _field(tmp_path)
    initial = np.array([[0.25, 0.25], [0.75, 0.75]])
    none_path = tmp_path / "none.h5"
    zero_path = tmp_path / "zero.h5"
    simulate(field, ParticleParameters(n_particles=2, dt=0.1, output_interval=0.1), none_path, initial)
    simulate(
        field,
        ParticleParameters(
            n_particles=2, dt=0.1, output_interval=0.1,
            noise_model="brownian", diffusion_coefficient=0.0,
        ),
        zero_path,
        initial,
    )
    with h5py.File(none_path, "r") as first, h5py.File(zero_path, "r") as second:
        np.testing.assert_array_equal(first["particles/positions"], second["particles/positions"])


def test_brownian_noise_seed_reproduces_trajectory(tmp_path):
    field = _field(tmp_path)
    initial = np.array([[0.25, 0.25], [0.75, 0.75]])
    first_path = tmp_path / "first.h5"
    second_path = tmp_path / "second.h5"
    parameters = ParticleParameters(
        n_particles=2, dt=0.05, output_interval=0.1,
        noise_model="brownian", diffusion_coefficient=0.01, noise_seed=17,
        boundary_confinement="endpoint",
    )
    simulate(field, parameters, first_path, initial)
    simulate(field, parameters, second_path, initial)
    with h5py.File(first_path, "r") as first, h5py.File(second_path, "r") as second:
        np.testing.assert_array_equal(first["particles/positions"], second["particles/positions"])


def test_brownian_increment_has_zero_mean_and_expected_msd():
    rng = np.random.default_rng(123)
    increments = noise_increment("brownian", 0.2, 1.0, (100_000, 2), rng)
    np.testing.assert_allclose(increments.mean(axis=0), 0.0, atol=0.004)
    np.testing.assert_allclose(np.mean(np.sum(increments**2, axis=1)), 0.8, rtol=0.03)


def test_brownian_noise_scales_with_timestep():
    rng = np.random.default_rng(456)
    first = noise_increment("brownian", 0.2, 0.01, (100_000, 2), rng)
    second = noise_increment("brownian", 0.2, 0.04, (100_000, 2), rng)
    assert np.mean(np.sum(second**2, axis=1)) / np.mean(np.sum(first**2, axis=1)) == pytest.approx(4.0, rel=0.03)


def test_brownian_particles_remain_confined(tmp_path):
    field = _field(tmp_path)
    output = tmp_path / "brownian.h5"
    simulate(
        field,
        ParticleParameters(
            n_particles=16, dt=0.01, output_interval=0.1,
            noise_model="brownian", diffusion_coefficient=0.5, noise_seed=9,
            boundary_confinement="endpoint",
        ),
        output,
        np.full((16, 2), 0.5),
    )
    with h5py.File(output, "r") as file:
        positions = np.asarray(file["particles/positions"])
    assert np.all(positions >= 0.0)
    assert np.all(positions <= 1.0)


def test_mesh_boundary_is_inside_unit_square():
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    assert mesh_boundary(points, triangles).area == 1.0


def test_endpoint_first_confinement_accepts_inside_candidate():
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    domain = mesh_boundary(points, triangles)
    start = np.array([0.25, 0.25])
    candidate = np.array([0.26, 0.26])
    np.testing.assert_allclose(_confine(domain, start, candidate), candidate)


def test_batch_confinement_preserves_boundary_points():
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    domain = mesh_boundary(points, triangles)
    starts = np.array([[0.25, 0.25], [0.5, 0.5]])
    candidates = np.array([[0.0, 0.5], [1.0, 0.5]])
    result = _confine_batch(domain, starts, candidates)
    np.testing.assert_allclose(result, candidates)


def test_batch_confinement_matches_reference_for_crossing_and_clipping():
    domain = Polygon([
        (0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (2.0, 3.0),
        (2.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0),
    ])
    starts = np.array([[0.5, 2.0], [0.5, 0.5], [0.5, 2.0]])
    candidates = np.array([[2.5, 2.0], [2.5, 0.5], [0.75, 2.0]])
    expected = np.asarray([
        _confine_reference(domain, start, candidate, strict_path=True)
        for start, candidate in zip(starts, candidates)
    ])
    actual = _confine_batch(domain, starts, candidates)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_batch_confinement_matches_reference_on_random_proposals():
    domain = Polygon([(0, 0), (2, 0), (2, 2), (1.2, 2), (1.2, 0.8), (0.8, 0.8), (0.8, 2), (0, 2)])
    rng = np.random.default_rng(42)
    starts = rng.uniform(-0.5, 2.5, size=(100, 2))
    candidates = starts + rng.normal(scale=0.8, size=(100, 2))
    expected = np.asarray([
        _confine_reference(domain, start, candidate, strict_path=True)
        for start, candidate in zip(starts, candidates)
    ])
    actual = _confine_batch(domain, starts, candidates, strict_path=True)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_endpoint_mode_skips_path_checks_for_non_convex_crossing():
    domain = Polygon([
        (0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (2.0, 3.0),
        (2.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0),
    ])
    starts = np.array([[0.5, 2.0]])
    candidates = np.array([[2.5, 2.0]])
    result = _confine_batch(domain, starts, candidates, boundary_confinement="endpoint")
    np.testing.assert_allclose(result, candidates)
    assert count_endpoint_path_violations(domain, starts, candidates) == 1


def test_endpoint_mode_projects_outside_endpoints_without_path_geometry():
    domain = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    starts = np.array([[0.5, 0.5]])
    candidates = np.array([[1.5, 0.5]])
    result = _confine_batch(domain, starts, candidates, boundary_confinement="endpoint")
    assert domain.covers(Point(result[0]))
    np.testing.assert_allclose(result[0], [1.0, 0.5], atol=1e-12)
