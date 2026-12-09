"""Numerical helpers for spectral reconstruction on a FEM mesh."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import diags
from shapely import contains, distance, points
from skfem import Basis, ElementTriP1, MeshTri, asm
from skfem.models.poisson import mass

from chladni_eigenmodes.transient_dynamics import ModalSystem


def assemble_mass_matrix(system: ModalSystem) -> csr_matrix:
    """Assemble the P1 FEM mass matrix in the HDF5 vertex ordering."""
    mesh = MeshTri(np.ascontiguousarray(system.points.T), np.ascontiguousarray(system.triangles.T))
    return asm(mass, Basis(mesh, ElementTriP1())).tocsr()


def signed_distance_to_geometry(points_xy: np.ndarray, geometry) -> np.ndarray:
    """Return negative-inside, positive-outside distance to a Shapely geometry."""
    coordinates = np.asarray(points_xy, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("points_xy must have shape (n_points, 2)")
    shapely_points = points(coordinates)
    values = np.asarray(distance(geometry.boundary, shapely_points), dtype=float)
    inside = np.asarray(contains(geometry, shapely_points), dtype=bool)
    values[inside] *= -1.0
    return values


def tanh_distance(signed_distance: np.ndarray, epsilon: float) -> np.ndarray:
    """Smoothly saturate a signed-distance field around its zero contour."""
    values = np.asarray(signed_distance, dtype=float)
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be a finite positive value")
    return np.tanh(values / epsilon)


def project_field(
    eigenvectors: np.ndarray,
    mass_matrix: csr_matrix,
    target: np.ndarray,
) -> np.ndarray:
    """Project a nodal target onto mass-normalized modes: ``Phi.T M d``."""
    modes = np.asarray(eigenvectors, dtype=float)
    values = np.asarray(target, dtype=float)
    if modes.ndim != 2 or values.shape != (modes.shape[1],):
        raise ValueError("target must have one value per mesh vertex")
    coefficients = modes @ (mass_matrix @ values)
    return np.asarray(coefficients, dtype=float)


def reconstruct_field(eigenvectors: np.ndarray, coefficients: np.ndarray, n_modes: int | None = None) -> np.ndarray:
    """Reconstruct a nodal field from the first ``n_modes`` modal terms."""
    modes = np.asarray(eigenvectors, dtype=float)
    values = np.asarray(coefficients, dtype=float)
    if modes.ndim != 2 or values.shape != (modes.shape[0],):
        raise ValueError("coefficients must have one value per eigenmode")
    count = modes.shape[0] if n_modes is None else int(n_modes)
    if not 1 <= count <= len(values):
        raise ValueError(f"n_modes must be between 1 and {len(values)}")
    return values[:count] @ modes[:count]


def reconstruction_errors(
    target: np.ndarray,
    reconstructions: np.ndarray,
    mass_matrix: csr_matrix,
) -> np.ndarray:
    """Return mass-weighted relative L2 errors for a stack of fields."""
    target_values = np.asarray(target, dtype=float)
    fields = np.asarray(reconstructions, dtype=float)
    if fields.ndim != 2 or fields.shape[1] != len(target_values):
        raise ValueError("reconstructions must have shape (n_reconstructions, n_vertices)")
    denominator = float(target_values @ (mass_matrix @ target_values))
    if denominator <= 0 or not np.isfinite(denominator):
        raise ValueError("target has an invalid mass-weighted norm")
    errors = np.empty(len(fields), dtype=float)
    for index, field in enumerate(fields):
        difference = target_values - field
        errors[index] = np.sqrt(max(float(difference @ (mass_matrix @ difference)), 0.0) / denominator)
    return errors


def area_weighted_iou(
    target: np.ndarray,
    reconstructions: np.ndarray,
    points: np.ndarray,
    triangles: np.ndarray,
) -> np.ndarray:
    """Estimate negative-region IoU using area-weighted triangle quadrature."""
    target_values = np.asarray(target, dtype=float)
    fields = np.asarray(reconstructions, dtype=float)
    coordinates = np.asarray(points, dtype=float)
    cells = np.asarray(triangles, dtype=int)
    if fields.ndim != 2 or fields.shape[1] != len(target_values):
        raise ValueError("reconstructions must have shape (n_reconstructions, n_vertices)")
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("points must have shape (n_points, 2)")
    if cells.ndim != 2 or cells.shape[1] != 3:
        raise ValueError("triangles must have shape (n_triangles, 3)")
    if len(target_values) != len(coordinates):
        raise ValueError("target must have one value per point")

    vertices = coordinates[cells]
    signed_areas = (
        (vertices[:, 1, 0] - vertices[:, 0, 0]) * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 2, 0] - vertices[:, 0, 0]) * (vertices[:, 1, 1] - vertices[:, 0, 1])
    )
    areas = 0.5 * np.abs(signed_areas)
    barycentric = np.array(
        [[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
         [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
         [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]]
    )
    target_quadrature = barycentric @ target_values[cells].T
    target_negative = target_quadrature < 0
    iou = np.empty(len(fields), dtype=float)
    for index, field in enumerate(fields):
        field_quadrature = barycentric @ field[cells].T
        reconstructed_negative = field_quadrature < 0
        intersection = np.sum(areas * np.mean(target_negative & reconstructed_negative, axis=0))
        union = np.sum(areas * np.mean(target_negative | reconstructed_negative, axis=0))
        iou[index] = 1.0 if union == 0 else intersection / union
    return iou


def weighted_nodal_mass_matrix(mass_matrix: csr_matrix, weights: np.ndarray) -> csr_matrix:
    """Approximate ``∫ w u v`` with nodal weights and the FEM mass matrix."""
    values = np.asarray(weights, dtype=float)
    if values.ndim != 1 or len(values) != mass_matrix.shape[0]:
        raise ValueError("weights must have one value per FEM vertex")
    if not np.all(np.isfinite(values)):
        raise ValueError("weights must be finite")
    diagonal = diags(values, format="csr")
    return (diagonal @ mass_matrix @ diagonal).tocsr()


def solve_weighted_background_reconstruction(
    eigenvectors: np.ndarray,
    mass_matrix: csr_matrix,
    target: np.ndarray,
    background: np.ndarray,
    letter_weight: np.ndarray,
    background_weight: float,
    n_modes: int | None = None,
    regularization: float = 1e-10,
) -> np.ndarray:
    """Solve the weighted linear least-squares reconstruction problem."""
    modes = np.asarray(eigenvectors, dtype=float)
    target_values = np.asarray(target, dtype=float)
    background_values = np.asarray(background, dtype=float)
    weights = np.asarray(letter_weight, dtype=float)
    count = modes.shape[0] if n_modes is None else int(n_modes)
    if modes.ndim != 2 or target_values.shape != (modes.shape[1],):
        raise ValueError("target must have one value per mesh vertex")
    if background_values.shape != target_values.shape or weights.shape != target_values.shape:
        raise ValueError("background and letter_weight must match target shape")
    if not 1 <= count <= modes.shape[0]:
        raise ValueError(f"n_modes must be between 1 and {modes.shape[0]}")
    if background_weight < 0 or not np.isfinite(background_weight):
        raise ValueError("background_weight must be finite and non-negative")
    if regularization < 0 or not np.isfinite(regularization):
        raise ValueError("regularization must be finite and non-negative")

    phi = modes[:count].T
    letter_mass = weighted_nodal_mass_matrix(mass_matrix, weights)
    background_mass = weighted_nodal_mass_matrix(mass_matrix, 1.0 - weights)
    normal = phi.T @ (letter_mass @ phi)
    normal += background_weight * (phi.T @ (background_mass @ phi))
    right_hand_side = phi.T @ (letter_mass @ target_values)
    right_hand_side += background_weight * (phi.T @ (background_mass @ background_values))
    scale = max(float(np.trace(normal)) / max(count, 1), 1.0)
    normal += (regularization * scale) * np.eye(count)
    try:
        coefficients = np.linalg.solve(normal, right_hand_side)
    except np.linalg.LinAlgError:
        coefficients = np.linalg.lstsq(normal, right_hand_side, rcond=None)[0]
    return np.asarray(coefficients @ modes[:count], dtype=float)


__all__ = [
    "assemble_mass_matrix",
    "project_field",
    "reconstruction_errors",
    "reconstruct_field",
    "signed_distance_to_geometry",
    "tanh_distance",
    "area_weighted_iou",
    "weighted_nodal_mass_matrix",
    "solve_weighted_background_reconstruction",
]
