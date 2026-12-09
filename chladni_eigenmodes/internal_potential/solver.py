"""Assembly and solution helpers for the internal-potential experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh, spsolve
from scipy.special import erf
from shapely.geometry import Point
from skfem import Basis, ElementTriP1, MeshTri, asm, condense
from skfem.models.poisson import laplace, mass
from skfem import BilinearForm, LinearForm

BoundaryCondition = Literal["dirichlet", "neumann"]
ForceProfile = Literal["point", "gaussian", "uniform"]
ForceNormalization = Literal["none", "integral", "l2"]
PotentialProfile = Literal["outline_gaussian", "filled_plateau"]


def _validate_boundary_condition(boundary_condition: str) -> BoundaryCondition:
    if boundary_condition not in {"dirichlet", "neumann"}:
        raise ValueError("boundary_condition must be 'dirichlet' or 'neumann'")
    return cast(BoundaryCondition, boundary_condition)


def _validate_force_options(
    force_profile: str, force_normalization: str, amplitude: float, sigma: float
) -> tuple[ForceProfile, ForceNormalization]:
    if force_profile not in {"point", "gaussian", "uniform"}:
        raise ValueError("force_profile must be 'point', 'gaussian' or 'uniform'")
    if force_normalization not in {"none", "integral", "l2"}:
        raise ValueError("force_normalization must be 'none', 'integral' or 'l2'")
    if not np.isfinite(amplitude):
        raise ValueError("force_amplitude must be finite")
    if force_profile == "gaussian" and (sigma <= 0 or not np.isfinite(sigma)):
        raise ValueError("force_sigma must be finite and positive for Gaussian forcing")
    return cast(ForceProfile, force_profile), cast(ForceNormalization, force_normalization)


@dataclass
class FEMOperators:
    """Fixed mesh and base FEM operators shared by all potential values."""

    mesh: MeshTri
    basis: Basis
    stiffness: csr_matrix
    mass: csr_matrix
    boundary_dofs: np.ndarray
    boundary_condition: BoundaryCondition = "dirichlet"


def build_operators(
    points: np.ndarray,
    triangles: np.ndarray,
    intorder: int = 4,
    boundary_condition: BoundaryCondition = "dirichlet",
) -> FEMOperators:
    """Build the P1 stiffness and mass matrices for a fixed triangular mesh."""
    boundary_condition = _validate_boundary_condition(boundary_condition)
    mesh = MeshTri(np.ascontiguousarray(np.asarray(points, dtype=float).T),
                   np.ascontiguousarray(np.asarray(triangles, dtype=int).T))
    basis = Basis(mesh, ElementTriP1(), intorder=intorder)
    return FEMOperators(
        mesh=mesh,
        basis=basis,
        stiffness=asm(laplace, basis).tocsr(),
        mass=asm(mass, basis).tocsr(),
        boundary_dofs=np.asarray(basis.get_dofs().all(), dtype=int),
        boundary_condition=boundary_condition,
    )


def free_dofs(operators: FEMOperators) -> np.ndarray:
    """Return DOFs retained by the selected homogeneous boundary condition."""
    if operators.boundary_condition == "neumann":
        return np.arange(operators.mass.shape[0], dtype=int)
    return np.setdiff1d(np.arange(operators.mass.shape[0]), operators.boundary_dofs)


def _quadrature_curve_distances(basis: Basis, curve) -> np.ndarray:
    """Evaluate curve distance at every scikit-fem quadrature point."""
    coordinates = np.asarray(basis.global_coordinates(), dtype=float)
    flat_coordinates = coordinates.reshape(2, -1).T
    distances = np.fromiter(
        (curve.distance(Point(float(x), float(y))) for x, y in flat_coordinates),
        dtype=float,
        count=len(flat_coordinates),
    )
    return distances.reshape(coordinates.shape[1:])


def evaluate_potential_values(
    points: np.ndarray,
    curve,
    kappa: float,
    sigma: float,
    potential_profile: PotentialProfile = "outline_gaussian",
) -> np.ndarray:
    """Evaluate a letter potential at arbitrary ``(x, y)`` points."""
    if kappa < 0 or not np.isfinite(kappa):
        raise ValueError("kappa must be finite and non-negative")
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("sigma must be finite and positive")
    if potential_profile not in {"outline_gaussian", "filled_plateau"}:
        raise ValueError("potential_profile must be 'outline_gaussian' or 'filled_plateau'")
    coordinates = np.asarray(points, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    if potential_profile == "outline_gaussian":
        distances = np.fromiter(
            (curve.distance(Point(float(x), float(y))) for x, y in coordinates),
            dtype=float,
            count=len(coordinates),
        )
        return kappa * np.exp(-0.5 * (distances / sigma) ** 2)

    region = curve if curve.geom_type in {"Polygon", "MultiPolygon"} else curve.buffer(0.12)
    values = np.empty(len(coordinates), dtype=float)
    for index, (x, y) in enumerate(coordinates):
        point = Point(float(x), float(y))
        distance = region.boundary.distance(point)
        signed_distance = distance if region.covers(point) else -distance
        values[index] = 0.5 * kappa * (
            1.0 + erf(signed_distance / (np.sqrt(2.0) * sigma))
        )
    return values


def assemble_curve_potential(
    operators: FEMOperators,
    curve,
    kappa: float,
    sigma: float,
    potential_profile: PotentialProfile = "outline_gaussian",
) -> csr_matrix:
    """Assemble a smooth letter potential matrix by FEM quadrature.

    ``outline_gaussian`` uses unsigned distance to a curve.  For
    ``filled_plateau``, ``curve`` should be a Polygon or MultiPolygon and the
    signed distance is positive inside the region (including correct hole
    handling).  LineStrings are buffered into a narrow filled stroke so the
    legacy single-stroke S/C generators remain usable with the new profile.
    """
    coordinates = np.asarray(operators.basis.global_coordinates(), dtype=float)
    flat_coordinates = coordinates.reshape(2, -1).T
    values = evaluate_potential_values(
        flat_coordinates, curve, kappa, sigma, potential_profile
    ).reshape(coordinates.shape[1:])

    @BilinearForm
    def potential_form(u, v, w):
        return w.potential * u * v

    return asm(potential_form, operators.basis, potential=values).tocsr()


def interpolate_potentials(
    potential_a: csr_matrix,
    potential_b: csr_matrix,
    alpha: float,
    interpolation: str = "smoothstep",
) -> csr_matrix:
    """Interpolate two fixed-mesh potential matrices."""
    if not 0.0 <= alpha <= 1.0 or not np.isfinite(alpha):
        raise ValueError("alpha must be finite and between zero and one")
    if interpolation == "smoothstep":
        weight = alpha * alpha * (3.0 - 2.0 * alpha)
    elif interpolation == "sigmoid":
        # A normalized logistic curve keeps both endpoints exact while giving
        # a gentler start and finish than linear interpolation.
        steepness = 10.0
        raw = 1.0 / (1.0 + np.exp(-steepness * (alpha - 0.5)))
        lower = 1.0 / (1.0 + np.exp(steepness / 2.0))
        upper = 1.0 / (1.0 + np.exp(-steepness / 2.0))
        weight = (raw - lower) / (upper - lower)
    elif interpolation == "linear":
        weight = alpha
    else:
        raise ValueError("interpolation must be 'smoothstep', 'sigmoid' or 'linear'")
    return ((1.0 - weight) * potential_a + weight * potential_b).tocsr()


def assemble_point_force(
    operators: FEMOperators,
    position: tuple[float, float],
    amplitude: float = 1.0,
) -> np.ndarray:
    """Create a P1 point-load vector by evaluating basis functions at a point."""
    if not np.isfinite(amplitude):
        raise ValueError("amplitude must be finite")
    coordinates = np.asarray(position, dtype=float).reshape(2, 1)
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("position must contain finite coordinates")
    probes = operators.basis.probes(coordinates)
    return np.asarray(probes.T @ np.array([amplitude], dtype=float)).ravel()


def assemble_force(
    operators: FEMOperators,
    force_profile: ForceProfile = "point",
    force_x: float = 0.0,
    force_y: float = 0.0,
    force_sigma: float = 0.1,
    force_amplitude: float = 1.0,
    force_normalization: ForceNormalization = "none",
) -> np.ndarray:
    """Assemble a fixed spatial force vector for all response solves.

    ``none`` preserves the point-force behavior and interprets distributed
    amplitudes as peak force densities. ``integral`` scales a distributed
    profile so its integrated force equals ``force_amplitude``; ``l2`` scales
    its spatial density to have L2 norm ``abs(force_amplitude)``.
    Gaussian centers may be outside the mesh, in which case the truncated
    Gaussian is used; point forcing outside the mesh raises ``ValueError``.
    """
    profile, normalization = _validate_force_options(
        force_profile, force_normalization, force_amplitude, force_sigma
    )
    center = np.asarray((force_x, force_y), dtype=float)
    if center.shape != (2,) or not np.all(np.isfinite(center)):
        raise ValueError("force_x and force_y must be finite")
    if profile == "point":
        if normalization in {"none", "integral"}:
            try:
                vector = assemble_point_force(operators, tuple(center), force_amplitude)
            except (ValueError, IndexError) as error:
                raise ValueError("point force location must lie inside the FEM domain") from error
            if not np.any(vector):
                raise ValueError("point force location must lie inside the FEM domain")
            return vector
        vector = assemble_point_force(operators, tuple(center), 1.0)
        norm = np.linalg.norm(vector)
        if norm == 0.0:
            raise ValueError("cannot normalize a zero point-force vector")
        return vector * (force_amplitude / norm)

    coordinates = np.asarray(operators.basis.global_coordinates(), dtype=float)
    if profile == "gaussian":
        distance_squared = np.sum((coordinates - center[:, None, None]) ** 2, axis=0)
        density = np.exp(-0.5 * distance_squared / force_sigma**2)
    else:
        density = np.ones(coordinates.shape[1:], dtype=float)
    if normalization == "integral":
        scale = float(np.sum(density * operators.basis.dx))
        if scale <= 0.0:
            raise ValueError("cannot integral-normalize a force with zero support")
        density = density / scale
    elif normalization == "l2":
        scale = float(np.sqrt(np.sum(density**2 * operators.basis.dx)))
        if scale <= 0.0:
            raise ValueError("cannot L2-normalize a force with zero support")
        density = density / scale

    @LinearForm
    def distributed_force(v, w):
        return w.density * v

    return np.asarray(asm(distributed_force, operators.basis, density=density)).ravel() * force_amplitude


def solve_harmonic_response(
    operators: FEMOperators,
    potential: csr_matrix,
    force: np.ndarray,
    omega: float,
    wave_speed: float = 1.0,
    gamma: float = 0.02,
) -> np.ndarray:
    """Solve the damped complex steady-state response at one angular frequency."""
    if omega < 0 or not np.isfinite(omega):
        raise ValueError("omega must be finite and non-negative")
    if wave_speed <= 0 or not np.isfinite(wave_speed):
        raise ValueError("wave_speed must be finite and positive")
    if gamma < 0 or not np.isfinite(gamma):
        raise ValueError("gamma must be finite and non-negative")
    force = np.asarray(force, dtype=complex).ravel()
    if force.shape != (operators.mass.shape[0],):
        raise ValueError("force must have one entry per FEM degree of freedom")
    stiffness = operators.stiffness + potential
    system = (
        wave_speed**2 * stiffness
        - omega**2 * operators.mass
        + (2j * omega * gamma) * operators.mass
    ).tocsr()
    retained_dofs = free_dofs(operators)
    response = np.zeros(system.shape[0], dtype=complex)
    response[retained_dofs] = spsolve(
        system[retained_dofs][:, retained_dofs], force[retained_dofs]
    )
    return response


def solve_gaussian_response(
    operators: FEMOperators,
    potential: csr_matrix,
    force: np.ndarray,
    omega_center: float,
    bandwidth: float,
    n_frequencies: int = 9,
    wave_speed: float = 1.0,
    gamma: float = 0.02,
    frequency_span: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the incoherent Gaussian-band amplitude and sampled frequencies."""
    if omega_center < 0 or not np.isfinite(omega_center):
        raise ValueError("omega_center must be finite and non-negative")
    if bandwidth <= 0 or not np.isfinite(bandwidth):
        raise ValueError("bandwidth must be finite and positive")
    if n_frequencies < 2:
        raise ValueError("n_frequencies must be at least two")
    if frequency_span <= 0 or not np.isfinite(frequency_span):
        raise ValueError("frequency_span must be finite and positive")
    lower = max(0.0, omega_center - frequency_span * bandwidth)
    upper = omega_center + frequency_span * bandwidth
    frequencies = np.linspace(lower, upper, n_frequencies)
    weights = np.exp(-0.5 * ((frequencies - omega_center) / bandwidth) ** 2)
    responses = np.asarray([
        solve_harmonic_response(
            operators, potential, force, float(omega), wave_speed, gamma
        )
        for omega in frequencies
    ])
    intensity = np.trapezoid(weights[:, None] * np.abs(responses) ** 2, frequencies, axis=0)
    normalization = np.trapezoid(weights, frequencies)
    return np.sqrt(intensity / max(normalization, np.finfo(float).eps)), frequencies


def solve_modes(
    operators: FEMOperators,
    potential: csr_matrix | None,
    n_modes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve and mass-normalize the generalized modified eigenproblem."""
    if n_modes < 1:
        raise ValueError("n_modes must be positive")
    operator = operators.stiffness if potential is None else operators.stiffness + potential
    if operators.boundary_condition == "dirichlet":
        reduced_operator, reduced_mass, _, interior = condense(
            operator, operators.mass, D=operators.boundary_dofs
        )
        solver_kwargs = {"sigma": 0.0, "which": "LM"}
    else:
        reduced_operator = operator
        reduced_mass = operators.mass
        interior = free_dofs(operators)
        # ``which='SM'`` retains the constant zero mode of the pure Neumann
        # Laplacian; shift-invert at sigma=0 would be singular in that case.
        solver_kwargs = {"which": "SM"}
    if n_modes >= reduced_operator.shape[0]:
        raise ValueError("n_modes must be smaller than the number of free FEM degrees of freedom")
    eigenvalues, reduced_vectors = eigsh(reduced_operator, M=reduced_mass, k=n_modes, **solver_kwargs)
    order = np.argsort(eigenvalues)
    eigenvalues = np.asarray(eigenvalues[order], dtype=float)
    reduced_vectors = np.asarray(reduced_vectors[:, order], dtype=float)
    vectors = np.zeros((operators.mass.shape[0], n_modes), dtype=float)
    vectors[interior, :] = reduced_vectors
    norms = np.sqrt(np.maximum(np.sum(vectors * (operators.mass @ vectors), axis=0), np.finfo(float).eps))
    vectors /= norms
    return eigenvalues, vectors.T


def eigen_residuals(
    operators: FEMOperators,
    potential: csr_matrix,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
) -> np.ndarray:
    """Return relative residuals of the condensed generalized eigenproblem.

    ``solve_modes`` returns one eigenvector per row, with shape
    ``(n_modes, n_dofs)``.  Keep that orientation here so each sparse
    matrix-vector product receives a full FEM vector.
    """
    operator = operators.stiffness + potential
    retained_dofs = free_dofs(operators)
    residuals = []
    for value, vector in zip(eigenvalues, eigenvectors):
        lhs = (operator @ vector - value * (operators.mass @ vector))[retained_dofs]
        residuals.append(np.linalg.norm(lhs) / max(np.linalg.norm(operator @ vector), np.finfo(float).eps))
    return np.asarray(residuals)


def align_modes(previous: np.ndarray, current: np.ndarray, mass_matrix: csr_matrix) -> np.ndarray:
    """Permute and sign-align current M-orthonormal modes to a previous frame."""
    from scipy.optimize import linear_sum_assignment

    overlaps = np.abs(previous @ (mass_matrix @ current.T))
    rows, columns = linear_sum_assignment(-overlaps)
    permutation = np.empty(len(columns), dtype=int)
    permutation[rows] = columns
    aligned = current[permutation].copy()
    signed_overlaps = np.sum(previous * (mass_matrix @ aligned.T).T, axis=1)
    aligned[signed_overlaps < 0] *= -1.0
    return aligned

