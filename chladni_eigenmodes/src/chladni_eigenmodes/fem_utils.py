import h5py
import matplotlib
import numpy as np
import meshio
import tempfile
import os
from pathlib import Path
from skfem import MeshTri
import matplotlib.pyplot as plt
from matplotlib import tri

from shapely.geometry import Polygon
from shapely.geometry import Point, LineString
from shapely.ops import polygonize, unary_union, nearest_points
from shapely.prepared import prep

def meshio_to_points_triangles(m):
    """Convert meshio mesh to points and triangles arrays."""
    tri_blocks = [c.data for c in m.cells if c.type == "triangle"]
    if not tri_blocks:
        raise ValueError("No triangle cells found.")

    triangles = np.vstack(tri_blocks)
    used = np.unique(triangles.ravel())

    new_index = -np.ones(m.points.shape[0], dtype=int)
    new_index[used] = np.arange(len(used))

    points = m.points[used, :2]
    triangles = new_index[triangles]

    points = np.ascontiguousarray(points)
    triangles = np.ascontiguousarray(triangles)

    return points, triangles


def mesh_to_points_triangles(mesh):
    """Extract points and triangles from a meshio or skfem mesh."""
    if hasattr(mesh, "p") and hasattr(mesh, "t"):
        points = np.asarray(mesh.p.T)
        triangles = np.asarray(mesh.t.T)
    elif isinstance(mesh, meshio.Mesh):
        points, triangles = meshio_to_points_triangles(mesh)
    else:
        raise TypeError(f"Unsupported mesh type for export: {type(mesh)}")
    return points, triangles


def hdf5_filename_for_source(mesh_file, output_dir=None):
    path = Path(mesh_file)
    name = path.stem + "_fem.h5"
    if output_dir is not None:
        return Path(output_dir) / name
    return path.with_name(name)


def save_fem_solution_hdf5(output_file, mesh, eigenvalues, eigenvectors, source_mesh_file=None):
    points, triangles = mesh_to_points_triangles(mesh)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_file, "w") as f:
        mesh_grp = f.create_group("mesh")
        mesh_grp.create_dataset("points", data=points, compression="gzip")
        mesh_grp.create_dataset("triangles", data=triangles, compression="gzip")

        modes_grp = f.create_group("modes")
        modes_grp.create_dataset("eigenvalues", data=np.asarray(eigenvalues), compression="gzip")
        modes_grp.create_dataset("eigenvectors", data=np.asarray(eigenvectors), compression="gzip")

        if source_mesh_file is not None:
            f.attrs["source_mesh_file"] = str(source_mesh_file)
            f.attrs["source_mesh_name"] = Path(source_mesh_file).stem
        f.attrs["n_points"] = points.shape[0]
        f.attrs["n_triangles"] = triangles.shape[0]
        f.attrs["n_modes"] = np.asarray(eigenvectors).shape[0]

    return output_file


def load_fem_solution_hdf5(filename):
    with h5py.File(filename, "r") as f:
        points = np.array(f["mesh/points"])
        triangles = np.array(f["mesh/triangles"])
        eigenvalues = np.array(f["modes/eigenvalues"])
        eigenvectors = np.array(f["modes/eigenvectors"])
        metadata = {
            "source_mesh_file": f.attrs.get("source_mesh_file", ""),
            "source_mesh_name": f.attrs.get("source_mesh_name", ""),
            "n_points": int(f.attrs.get("n_points", points.shape[0])),
            "n_triangles": int(f.attrs.get("n_triangles", triangles.shape[0])),
            "n_modes": int(f.attrs.get("n_modes", eigenvectors.shape[0])),
        }
    return {
        "points": points,
        "triangles": triangles,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "metadata": metadata,
    }


def track_eigenmode_by_derivative(
    eigenvalues,
    initial_mode,
    time=None,
    max_index_step=1,
    energy_gap_tolerance=None,
    overlaps=None,
):
    """Track an eigenvalue branch using its local derivative.

    Parameters
    ----------
    eigenvalues : array-like, shape (n_times, n_modes)
        Eigenvalues at each time, with modes ordered by the eigensolver at each
        time independently.
    initial_mode : int
        Mode index to follow at the first time step.
    time : array-like, optional
        Time coordinates. Uniform unit spacing is used when omitted.
    max_index_step : int, optional
        Maximum index change allowed between neighboring time steps. The
        default considers the current mode and its adjacent modes.
    energy_gap_tolerance : float, optional
        Maximum absolute energy gap for considering a neighboring mode as a
        crossing candidate. The current mode is always retained as a candidate.
        ``None`` disables this guard.
    overlaps : array-like, shape (n_times - 1, n_modes, n_modes), optional
        Absolute overlaps between modes in consecutive frames. Entry
        ``overlaps[t, i, j]`` compares mode ``i`` at time ``t`` with mode ``j``
        at time ``t + 1``. When supplied, overlap is the primary decision
        criterion among close-gap candidates and the derivative is the
        tie-breaker.

    Returns
    -------
    numpy.ndarray
        Integer mode index selected at every time step.

    Notes
    -----
    At each step, only neighboring candidates with a sufficiently small energy
    gap are considered. If overlaps are supplied, the candidate most similar
    to the previously selected eigenmode is chosen. The local derivative is
    used as a tie-breaker and as a fallback when overlaps are unavailable. The
    derivative is taken in the forward evolution direction; this avoids a
    centered-difference derivative becoming zero exactly at a sampled
    crossing. This follows a branch through a crossing by continuity of its
    local slope, rather than by keeping the eigensolver's instantaneous index
    fixed. A crossing exactly between two samples cannot be resolved from
    eigenvalues alone when the local slopes are identical.
    Ties retain the current index when possible.
    """
    values = np.asarray(eigenvalues, dtype=float)
    if values.ndim != 2:
        raise ValueError("eigenvalues must be a two-dimensional array")
    n_times, n_modes = values.shape
    if n_times == 0 or n_modes == 0:
        raise ValueError("eigenvalues must contain at least one time and one mode")
    if not np.all(np.isfinite(values)):
        raise ValueError("eigenvalues must contain only finite values")
    if not isinstance(initial_mode, (int, np.integer)):
        raise TypeError("initial_mode must be an integer")
    if not 0 <= initial_mode < n_modes:
        raise ValueError(f"initial_mode must be between 0 and {n_modes - 1}")
    if not isinstance(max_index_step, (int, np.integer)) or max_index_step < 1:
        raise ValueError("max_index_step must be a positive integer")
    if energy_gap_tolerance is not None and energy_gap_tolerance < 0:
        raise ValueError("energy_gap_tolerance must be non-negative")

    if time is None:
        time_values = np.arange(n_times, dtype=float)
    else:
        time_values = np.asarray(time, dtype=float)
        if time_values.ndim != 1 or len(time_values) != n_times:
            raise ValueError("time must have one entry for each time step")
        if not np.all(np.isfinite(time_values)) or np.any(np.diff(time_values) <= 0):
            raise ValueError("time must be finite and strictly increasing")

    derivatives = np.empty_like(values)
    if n_times == 1:
        derivatives[0] = 0.0
    else:
        time_deltas = np.diff(time_values)
        derivatives[:-1] = np.diff(values, axis=0) / time_deltas[:, None]
        derivatives[-1] = derivatives[-2]

    if overlaps is not None:
        overlap_values = np.asarray(overlaps, dtype=float)
        expected_shape = (max(0, n_times - 1), n_modes, n_modes)
        if overlap_values.shape != expected_shape:
            raise ValueError(f"overlaps must have shape {expected_shape}")
        if not np.all(np.isfinite(overlap_values)):
            raise ValueError("overlaps must contain only finite values")
    else:
        overlap_values = None

    tracked = np.empty(n_times, dtype=int)
    tracked[0] = initial_mode
    previous_derivative = derivatives[0, initial_mode]

    for step in range(1, n_times):
        current = tracked[step - 1]
        lower = max(0, current - max_index_step)
        upper = min(n_modes, current + max_index_step + 1)
        candidates = np.arange(lower, upper, dtype=int)
        # Put the current index first so exact derivative ties are stable.
        candidates = np.concatenate(([current], candidates[candidates != current]))

        if energy_gap_tolerance is not None:
            gaps = np.abs(values[step, candidates] - values[step, current])
            candidates = candidates[gaps <= energy_gap_tolerance]

        derivative_error = np.abs(derivatives[step, candidates] - previous_derivative)
        if overlap_values is not None and len(candidates) > 1:
            similarity = overlap_values[step - 1, current, candidates]
            best_similarity = np.max(similarity)
            tied = candidates[np.isclose(similarity, best_similarity, rtol=1e-10, atol=1e-12)]
            selected = int(tied[np.argmin(np.abs(derivatives[step, tied] - previous_derivative))])
        else:
            selected = int(candidates[np.argmin(derivative_error)])
        tracked[step] = selected
        previous_derivative = derivatives[step, selected]

    return tracked


def eigenmode_overlap_matrix(
    previous_points,
    previous_triangles,
    previous_eigenvectors,
    current_points,
    current_eigenvectors,
):
    """Estimate absolute eigenmode overlaps between two FEM meshes.

    The previous-frame eigenmodes are linearly interpolated at current-frame
    mesh points that lie in the previous domain. The resulting normalized dot
    products are useful for matching modes across independently remeshed FEM
    solutions. The returned matrix has shape ``(previous_modes, current_modes)``.
    """
    old_points = np.asarray(previous_points)
    old_triangles = np.asarray(previous_triangles)
    old_vectors = np.asarray(previous_eigenvectors)
    new_points = np.asarray(current_points)
    new_vectors = np.asarray(current_eigenvectors)
    if old_vectors.ndim != 2 or new_vectors.ndim != 2:
        raise ValueError("eigenvectors must have shape (n_modes, n_points)")
    if old_vectors.shape[1] != len(old_points) or new_vectors.shape[1] != len(new_points):
        raise ValueError("eigenvector point dimensions must match mesh points")

    interpolated = []
    valid = np.ones(len(new_points), dtype=bool)
    old_triangulation = tri.Triangulation(
        old_points[:, 0], old_points[:, 1], old_triangles
    )
    for vector in old_vectors:
        values = tri.LinearTriInterpolator(old_triangulation, vector)(
            new_points[:, 0], new_points[:, 1]
        )
        valid &= ~np.ma.getmaskarray(values)
        interpolated.append(np.ma.filled(values, np.nan))

    if not np.any(valid):
        return np.zeros((len(old_vectors), len(new_vectors)))

    old_sampled = np.asarray(interpolated)[:, valid]
    new_sampled = new_vectors[:, valid]
    old_norms = np.linalg.norm(old_sampled, axis=1)
    new_norms = np.linalg.norm(new_sampled, axis=1)
    denominator = old_norms[:, None] * new_norms[None, :]
    overlaps = np.zeros((len(old_vectors), len(new_vectors)))
    nonzero = denominator > 0
    overlaps[nonzero] = np.abs(old_sampled @ new_sampled.T)[nonzero] / denominator[nonzero]
    return overlaps


def load_skfem_mesh_from_hdf5(filename):
    data = load_fem_solution_hdf5(filename)
    points = np.ascontiguousarray(data["points"].T)
    triangles = np.ascontiguousarray(data["triangles"].T)
    return MeshTri(points, triangles)


def plot_eigenmode_on_axes(
    ax,
    mesh,
    eigenvectors,
    mode_indices,
    show_zero_contours=True,
    cmap_name="YlGn",
    scale=None,
):
    """Render one eigenmode or a sum of modes on an existing Matplotlib axis.

    This is the shared renderer used by the static plotter and evolution movie
    tools. The axis is cleared by the caller, allowing the function to be used
    repeatedly for animation frames.
    """
    points, triangles = mesh_to_points_triangles(mesh)
    if isinstance(mode_indices, int):
        u = eigenvectors[mode_indices, :]
    else:
        u = np.sum(eigenvectors[mode_indices], axis=0)

    triangulation = tri.Triangulation(points[:, 0], points[:, 1], triangles)
    cmap = matplotlib.colormaps[cmap_name]
    diverging_cmaps = {
        "RdBu", "RdYlBu", "PiYG", "PRGn", "BrBG", "PuOr", "RdGy",
        "RdYlGn", "Spectral", "coolwarm", "bwr", "seismic",
    }

    value_scale = np.percentile(np.abs(u), 99.5)
    if value_scale == 0:
        value_scale = 1.0

    if cmap_name in diverging_cmaps:
        compression = 0.02 if scale is None else scale
        u_plot = np.arcsinh(u / (compression * value_scale))
        plot_limit = np.percentile(np.abs(u_plot), 99.5)
        if plot_limit == 0:
            plot_limit = 1.0
        ax.tricontourf(
            triangulation,
            u_plot,
            levels=100,
            cmap=cmap,
            vmin=-plot_limit,
            vmax=plot_limit,
        )
    else:
        compression = 0.05 if scale is None else scale
        amplitude_plot = np.arcsinh(np.abs(u) / (compression * value_scale))
        plot_limit = np.percentile(amplitude_plot, 99.5)
        if plot_limit == 0:
            plot_limit = 1.0
        ax.tricontourf(
            triangulation,
            amplitude_plot,
            levels=100,
            cmap=cmap,
            vmin=0.0,
            vmax=plot_limit,
        )

    if show_zero_contours and np.min(u) <= -1e-5 and np.max(u) >= 1e-5:
        ax.tricontour(
            triangulation,
            u,
            levels=[-1e-5, 1e-5],
            colors=[cmap(1.0)],
            linewidths=1.0,
        )

    ax.set_aspect("equal")
    ax.set_axis_off()
    xmin, xmax = points[:, 0].min(), points[:, 0].max()
    ymin, ymax = points[:, 1].min(), points[:, 1].max()
    margin = 0.01 * max(xmax - xmin, ymax - ymin)
    ax.set_xlim(xmin - margin, xmax + margin)
    ax.set_ylim(ymin - margin, ymax + margin)
    return u

def plot_mesh(m, lines=True, triangles=True, points=True):
    """
    Plot a meshio mesh object.

    Parameters
    ----------
    m : meshio.Mesh
        Mesh to plot
    """
    _, ax = plt.subplots()
    if points:
        ax.scatter(m.points[:, 0], m.points[:, 1], s=1)
    if "line" in m.cells_dict and lines:
        for l in m.cells_dict["line"]:
            ax.plot(m.points[l, 0], m.points[l, 1], "k-", lw=0.5)
    if "triangle" in m.cells_dict and triangles:
        for t in m.cells_dict["triangle"]:
            ax.plot(m.points[t[[0, 1, 2, 0]], 0], m.points[t[[0, 1, 2, 0]], 1], "r-", lw=0.5)

    ax.set_aspect("equal")
    plt.show()

class EigenmodePotentialField:
    """
    Piecewise-linear representation of an eigenmode over a mesh, with precomputed
    triangle coefficients and gradient data for the potential V = |psi|^2.
    """
    #TODO: Unify with definition in particle_simulations.ipynb and move to a common module
    def __init__(self, points, triangles, eigenvector):
        self.points = points
        self.triangles = triangles
        self.eigenvector = eigenvector
        self.V = np.abs(self.eigenvector) ** 2

        self.triang = tri.Triangulation(points[:, 0], points[:, 1], triangles)
        self.trifinder = self.triang.get_trifinder()
        self.triangle_data = self._precompute_triangle_data()

    def _precompute_triangle_data(self):
        data = []
        for tri_indices in self.triangles:
            p = self.points[tri_indices]
            psi = self.eigenvector[tri_indices]

            A = np.column_stack([np.ones(3), p[:, 0], p[:, 1]])
            a, b, c = np.linalg.solve(A, psi)

            data.append({
                "coeff": np.array([a, b, c]),
                "grad_psi": np.array([b, c]),
            })

        return data

    def _find_triangle(self, x, y):
        return self.trifinder(x, y)

    def psi_at(self, x, y):
        tri_idx = self._find_triangle(x, y)
        if tri_idx == -1:
            return 0.0

        a, b, c = self.triangle_data[tri_idx]["coeff"]
        return a + b * x + c * y

    def gradient(self, x, y):
        tri_idx = self._find_triangle(x, y)
        if tri_idx == -1:
            return np.zeros(2)

        psi_xy = self.psi_at(x, y)
        grad_psi = self.triangle_data[tri_idx]["grad_psi"]
        return 2 * np.real(np.conj(psi_xy) * grad_psi)

    def force_at(self, x, y):
        return -self.gradient(x, y)

class MeshDomain:
    def __init__(self, geometry):
        """
        geometry: shapely Polygon or MultiPolygon.
        May contain holes.
        """
        self.geometry = geometry
        self.boundary = geometry.boundary
        self.prepared = prep(geometry)
        self.minx, self.miny, self.maxx, self.maxy = geometry.bounds

    def contains(self, p):
        return self.prepared.contains(Point(float(p[0]), float(p[1])))

    def signed_distance(self, p):
        point = Point(float(p[0]), float(p[1]))
        d = point.distance(self.boundary)

        if self.prepared.contains(point):
            return d
        else:
            return -d

    def sample(self, n):
        pts = []
        while len(pts) < n:
            p = np.array([
                np.random.uniform(self.minx, self.maxx),
                np.random.uniform(self.miny, self.maxy),
            ])
            if self.contains(p):
                pts.append(p)

        return np.array(pts)

    def nearest_boundary_direction(self, p):
        """
        Returns approximate inward normal direction using nearest boundary point.
        """
        point = Point(float(p[0]), float(p[1]))
        _, nearest = nearest_points(point, self.boundary)

        q = np.array([nearest.x, nearest.y])
        v = np.asarray(p) - q
        norm = np.linalg.norm(v)

        if norm < 1e-12:
            return np.zeros(2)

        # If p is inside, v points inward away from boundary.
        # If p is outside, -v usually points back toward boundary/interior.
        if self.contains(p):
            return v / norm
        else:
            return -v / norm

    def draw(self, ax):
        """
        Draw polygon / multipolygon including holes.
        """

        geometries = getattr(self.geometry, "geoms", [self.geometry])

        for geom in geometries:

            # Outer boundary
            x, y = geom.exterior.xy
            ax.plot(x, y, color="black")

            # Holes
            for interior in geom.interiors:
                xh, yh = interior.xy
                ax.plot(xh, yh, color="black")

        ax.set_aspect("equal")

        pad_x = 0.05 * (self.maxx - self.minx)
        pad_y = 0.05 * (self.maxy - self.miny)

        ax.set_xlim(self.minx - pad_x, self.maxx + pad_x)
        ax.set_ylim(self.miny - pad_y, self.maxy + pad_y)

def load_domain_from_msh(filename, simplify_tol=0.0):
    mesh = meshio.read(filename)
    points = mesh.points[:, :2]

    triangles = []
    for cell_block in mesh.cells:
        if cell_block.type == "triangle":
            triangles.append(cell_block.data)

    if not triangles:
        raise ValueError("No triangle cells found in mesh.")

    triangles = np.vstack(triangles)

    tri_polygons = []
    for tri in triangles:
        coords = points[tri]
        poly = Polygon(coords)

        if poly.is_valid and poly.area > 0:
            tri_polygons.append(poly)

    if not tri_polygons:
        raise RuntimeError("No valid triangle polygons constructed.")

    geometry = unary_union(tri_polygons)

    if simplify_tol > 0:
        geometry = geometry.simplify(simplify_tol, preserve_topology=True)

    if not geometry.is_valid:
        geometry = geometry.buffer(0)

    return MeshDomain(geometry)
