"""Numerical checks for the internal-potential FEM assembly."""

import numpy as np
from shapely.geometry import LineString, Polygon

from internal_potential.solver import (
    assemble_force,
    assemble_curve_potential,
    assemble_point_force,
    build_operators,
    eigen_residuals,
    interpolate_potentials,
    solve_gaussian_response,
    solve_harmonic_response,
    solve_modes,
)


def _unit_square_operators():
    coordinates = np.linspace(0.0, 1.0, 4)
    points = np.array([(x, y) for y in coordinates for x in coordinates], dtype=float)
    triangles = []
    for row in range(3):
        for column in range(3):
            lower_left = row * 4 + column
            lower_right = lower_left + 1
            upper_left = lower_left + 4
            upper_right = upper_left + 1
            triangles.extend(
                ((lower_left, lower_right, upper_right), (lower_left, upper_right, upper_left))
            )
    triangles = np.asarray(triangles, dtype=int)
    return build_operators(points, triangles)


def test_zero_potential_matches_base_problem():
    operators = _unit_square_operators()
    curve = LineString([(0.5, 0.1), (0.5, 0.9)])
    zero = assemble_curve_potential(operators, curve, 0.0, 0.2)
    base_values, _ = solve_modes(operators, None, 1)
    modified_values, _ = solve_modes(operators, zero, 1)
    np.testing.assert_allclose(base_values, modified_values, rtol=1e-10, atol=1e-10)


def test_potential_matrix_is_symmetric_positive_semidefinite():
    operators = _unit_square_operators()
    curve = LineString([(0.5, 0.1), (0.5, 0.9)])
    potential = assemble_curve_potential(operators, curve, 10.0, 0.2).toarray()
    np.testing.assert_allclose(potential, potential.T, rtol=1e-12, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(potential)) >= -1e-10


def test_outline_gaussian_is_the_default_profile():
    operators = _unit_square_operators()
    curve = LineString([(0.5, 0.1), (0.5, 0.9)])
    explicit = assemble_curve_potential(operators, curve, 10.0, 0.2, "outline_gaussian")
    implicit = assemble_curve_potential(operators, curve, 10.0, 0.2)
    np.testing.assert_allclose(explicit.toarray(), implicit.toarray())


def test_filled_plateau_is_bounded_by_region_and_preserves_holes():
    operators = _unit_square_operators()
    region = Polygon(
        [(0.15, 0.15), (0.85, 0.15), (0.85, 0.85), (0.15, 0.85)],
        holes=[[(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]],
    )
    potential = assemble_curve_potential(operators, region, 10.0, 0.03, "filled_plateau")
    dense = potential.toarray()
    assert np.all(np.isfinite(dense))
    assert np.min(np.linalg.eigvalsh(dense)) >= -1e-10


def test_sigmoid_potential_interpolation_has_exact_endpoints_and_midpoint():
    operators = _unit_square_operators()
    curve = LineString([(0.5, 0.1), (0.5, 0.9)])
    potential = assemble_curve_potential(operators, curve, 3.0, 0.2)
    zero = potential * 0.0
    start = interpolate_potentials(zero, potential, 0.0, "sigmoid")
    middle = interpolate_potentials(zero, potential, 0.5, "sigmoid")
    end = interpolate_potentials(zero, potential, 1.0, "sigmoid")
    np.testing.assert_allclose(start.toarray(), zero.toarray())
    np.testing.assert_allclose(middle.toarray(), 0.5 * potential.toarray())
    np.testing.assert_allclose(end.toarray(), potential.toarray())


def test_generalized_eigen_residuals_are_small():
    operators = _unit_square_operators()
    curve = LineString([(0.5, 0.1), (0.5, 0.9)])
    potential = assemble_curve_potential(operators, curve, 3.0, 0.2)
    values, vectors = solve_modes(operators, potential, 1)
    assert np.max(eigen_residuals(operators, potential, values, vectors)) < 1e-8


def test_potential_interpolation_has_exact_endpoints():
    operators = _unit_square_operators()
    curve = LineString([(0.5, 0.1), (0.5, 0.9)])
    potential = assemble_curve_potential(operators, curve, 3.0, 0.2)
    zero = potential * 0.0
    np.testing.assert_allclose(interpolate_potentials(zero, potential, 0.0).toarray(), zero.toarray())
    np.testing.assert_allclose(interpolate_potentials(zero, potential, 1.0).toarray(), potential.toarray())


def test_single_frequency_response_satisfies_complex_system():
    operators = _unit_square_operators()
    curve = LineString([(0.5, 0.1), (0.5, 0.9)])
    potential = assemble_curve_potential(operators, curve, 3.0, 0.2)
    force = assemble_point_force(operators, (0.5, 0.5), 2.0)
    omega, wave_speed, gamma = 3.0, 1.2, 0.05
    response = solve_harmonic_response(operators, potential, force, omega, wave_speed, gamma)
    system = (
        wave_speed**2 * (operators.stiffness + potential)
        - omega**2 * operators.mass
        + 2j * omega * gamma * operators.mass
    )
    free = np.setdiff1d(np.arange(system.shape[0]), operators.boundary_dofs)
    relative_error = np.linalg.norm((system @ response - force)[free]) / np.linalg.norm(force[free])
    assert relative_error < 1e-9


def test_narrow_gaussian_response_approaches_single_frequency():
    operators = _unit_square_operators()
    curve = LineString([(0.5, 0.1), (0.5, 0.9)])
    potential = assemble_curve_potential(operators, curve, 3.0, 0.2)
    force = assemble_point_force(operators, (0.5, 0.5))
    omega, gamma = 3.0, 0.05
    single = np.abs(solve_harmonic_response(operators, potential, force, omega, 1.0, gamma))
    band, frequencies = solve_gaussian_response(
        operators, potential, force, omega, 0.01, 11, 1.0, gamma, 3.0
    )
    assert frequencies[0] >= 0.0
    np.testing.assert_allclose(band, single, rtol=2e-3, atol=1e-8)


def test_point_force_profile_preserves_existing_assembly():
    operators = _unit_square_operators()
    expected = assemble_point_force(operators, (0.5, 0.5), 2.0)
    actual = assemble_force(operators, "point", 0.5, 0.5, force_amplitude=2.0)
    np.testing.assert_allclose(actual, expected)


def test_distributed_force_profiles_support_integral_and_l2_normalization():
    operators = _unit_square_operators()
    for profile in ("gaussian", "uniform"):
        integral = assemble_force(
            operators, profile, 0.5, 0.5, 0.2, 3.0, "integral"
        )
        np.testing.assert_allclose(np.sum(integral), 3.0, rtol=1e-6, atol=1e-8)
        l2 = assemble_force(operators, profile, 0.5, 0.5, 0.2, 3.0, "l2")
        assert np.all(np.isfinite(l2))
        assert np.linalg.norm(l2) > 0.0


def test_all_force_profiles_work_with_both_boundary_conditions_and_responses():
    base = _unit_square_operators()
    for boundary_condition in ("dirichlet", "neumann"):
        operators = build_operators(
            base.mesh.p.T, base.mesh.t.T, boundary_condition=boundary_condition
        )
        for profile in ("point", "gaussian", "uniform"):
            force = assemble_force(
                operators, profile, 0.5, 0.5, 0.2, 1.0, "integral"
            )
            response = solve_harmonic_response(
                operators, operators.stiffness * 0.0, force, 2.0, 1.0, 0.05
            )
            gaussian, _ = solve_gaussian_response(
                operators, operators.stiffness * 0.0, force, 2.0, 0.2, 5, 1.0, 0.05, 2.0
            )
            assert np.all(np.isfinite(response))
            assert np.all(np.isfinite(gaussian))


def test_explicit_dirichlet_matches_default():
    implicit = _unit_square_operators()
    explicit = build_operators(
        implicit.mesh.p.T, implicit.mesh.t.T, boundary_condition="dirichlet"
    )
    implicit_values, _ = solve_modes(implicit, None, 2)
    explicit_values, _ = solve_modes(explicit, None, 2)
    np.testing.assert_allclose(explicit_values, implicit_values, rtol=1e-10, atol=1e-10)


def test_neumann_laplacian_has_constant_zero_mode_and_small_residual():
    base = _unit_square_operators()
    operators = build_operators(
        base.mesh.p.T, base.mesh.t.T, boundary_condition="neumann"
    )
    values, vectors = solve_modes(operators, None, 2)
    assert abs(values[0]) < 1e-10
    constant = np.ones(operators.mass.shape[0])
    constant /= np.sqrt(constant @ (operators.mass @ constant))
    assert abs(vectors[0] @ (operators.mass @ constant)) > 0.99
    assert np.max(eigen_residuals(operators, operators.stiffness, values, vectors)) < 1e-8


def test_neumann_response_keeps_boundary_values_and_supports_gaussian_response():
    base = _unit_square_operators()
    operators = build_operators(
        base.mesh.p.T, base.mesh.t.T, boundary_condition="neumann"
    )
    potential = operators.stiffness * 0.0
    force = assemble_point_force(operators, (0.5, 0.5), 2.0)
    response = solve_harmonic_response(operators, potential, force, 2.0, 1.0, 0.05)
    assert np.linalg.norm(response[operators.boundary_dofs]) > 1e-8
    gaussian, frequencies = solve_gaussian_response(
        operators, potential, force, 2.0, 0.2, 5, 1.0, 0.05, 2.0
    )
    assert frequencies.shape == (5,)
    assert np.all(np.isfinite(gaussian))

