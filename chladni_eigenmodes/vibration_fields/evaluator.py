"""Lazy spatial and temporal evaluation of stored P1 vibration fields."""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.tri as mtri
import numpy as np


class VibrationField:
    """Evaluate intensity and piecewise-constant P1 gradients from HDF5."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.file = h5py.File(self.path, "r")
        self.points = np.asarray(self.file["mesh/points"])
        self.triangles = np.asarray(self.file["mesh/triangles"], dtype=int)
        self.times = np.asarray(self.file["time/values"])
        self.intensity = self.file["fields/intensity"]
        self.metadata = {}
        if "metadata_json" in self.file.attrs:
            import json
            self.metadata = json.loads(self.file.attrs["metadata_json"])
        self.is_static = bool(self.metadata.get("static", False))
        self._triangulation = mtri.Triangulation(
            self.points[:, 0], self.points[:, 1], self.triangles
        )
        self._trifinder = self._triangulation.get_trifinder()
        vectors = self.points[self.triangles[:, 1:]] - self.points[self.triangles[:, 0], None, :]
        self._inverse = np.linalg.inv(np.transpose(vectors, (0, 2, 1)))
        self._static_vertex_values = None
        self._static_gradients = None
        if self.is_static:
            self._static_vertex_values = np.asarray(self.intensity[0])
            differences = np.column_stack((
                self._static_vertex_values[self.triangles[:, 1]]
                - self._static_vertex_values[self.triangles[:, 0]],
                self._static_vertex_values[self.triangles[:, 2]]
                - self._static_vertex_values[self.triangles[:, 0]],
            ))
            self._static_gradients = np.einsum(
                "nij,nj->ni",
                np.transpose(self._inverse, (0, 2, 1)),
                differences,
            )

    @property
    def duration(self) -> float:
        return float(self.times[-1])

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def contains(self, positions) -> np.ndarray:
        points = np.asarray(positions, dtype=float).reshape(-1, 2)
        return self._trifinder(points[:, 0], points[:, 1]) >= 0

    def vertex_values(self, time: float) -> np.ndarray:
        if self.is_static:
            return self._static_vertex_values.copy()
        lower, upper, fraction = self._time_bracket(time)
        values = np.asarray(self.intensity[lower])
        if upper != lower:
            values = (1.0 - fraction) * values + fraction * np.asarray(self.intensity[upper])
        return values

    def evaluate(self, positions, time: float) -> tuple[np.ndarray, np.ndarray]:
        points = np.asarray(positions, dtype=float).reshape(-1, 2)
        triangles = self._trifinder(points[:, 0], points[:, 1])
        if np.any(triangles < 0):
            raise ValueError("all positions must lie inside the FEM domain")
        coordinates = self.points[self.triangles[triangles]]
        relative = points - coordinates[:, 0, :]
        barycentric = np.einsum("nij,nj->ni", self._inverse[triangles], relative)
        weights = np.column_stack((1.0 - barycentric.sum(axis=1), barycentric))
        if self.is_static:
            values = self._static_vertex_values[self.triangles[triangles]]
            return np.sum(weights * values, axis=1), self._static_gradients[triangles]
        lower, upper, fraction = self._time_bracket(time)
        values_lower = np.asarray(self.intensity[lower])[self.triangles[triangles]]
        values_upper = values_lower if upper == lower else np.asarray(self.intensity[upper])[self.triangles[triangles]]
        values = (1.0 - fraction) * values_lower + fraction * values_upper
        intensity = np.sum(weights * ((1.0 - fraction) * values_lower + fraction * values_upper), axis=1)
        differences = np.column_stack((values[:, 1] - values[:, 0], values[:, 2] - values[:, 0]))
        gradients = np.einsum("nij,nj->ni", np.transpose(self._inverse[triangles], (0, 2, 1)), differences)
        return intensity, gradients

    def _time_bracket(self, time: float) -> tuple[int, int, float]:
        if not np.isfinite(time):
            raise ValueError("time must be finite")
        time = float(np.clip(time, self.times[0], self.times[-1]))
        upper = int(np.searchsorted(self.times, time, side="right"))
        if upper == 0:
            return 0, 0, 0.0
        if upper >= len(self.times):
            last = len(self.times) - 1
            return last, last, 0.0
        lower = upper - 1
        fraction = (time - self.times[lower]) / (self.times[upper] - self.times[lower])
        return lower, upper, float(fraction)
