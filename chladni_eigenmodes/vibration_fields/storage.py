"""Chunked HDF5 storage for reusable vibration fields."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


class VibrationFieldWriter:
    """Incrementally write one fixed-mesh vibration field to HDF5."""

    def __init__(self, path: str | Path, points, triangles, times, morph_parameter, stages, metadata):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self.path, "w")
        points = np.asarray(points, dtype=float)
        triangles = np.asarray(triangles, dtype=np.int32)
        times = np.asarray(times, dtype=float)
        morph_parameter = np.asarray(morph_parameter, dtype=float)
        if len(times) != len(morph_parameter) or len(times) != len(stages):
            raise ValueError("timeline arrays must have matching lengths")
        mesh = self._file.create_group("mesh")
        mesh.create_dataset("points", data=points, compression="gzip")
        mesh.create_dataset("triangles", data=triangles, compression="gzip")
        time_group = self._file.create_group("time")
        time_group.create_dataset("values", data=times, compression="gzip")
        time_group.create_dataset("morph_parameter", data=morph_parameter, compression="gzip")
        time_group.create_dataset("stage", data=np.asarray(stages, dtype="S32"), compression="gzip")
        fields = self._file.create_group("fields")
        self.intensity = fields.create_dataset(
            "intensity", shape=(len(times), len(points)), dtype="f8",
            chunks=(1, min(len(points), 4096)), compression="gzip",
        )
        self._written = 0
        self._file.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)
        self._file.attrs["schema_version"] = "1"

    def write_frame(self, index: int, intensity) -> None:
        if index != self._written:
            raise ValueError(f"frames must be written in order; expected {self._written}")
        values = np.asarray(intensity, dtype=float)
        if values.shape != (self.intensity.shape[1],) or not np.all(np.isfinite(values)):
            raise ValueError("intensity must be finite and match the mesh vertex count")
        self.intensity[index] = values
        self._written += 1

    def close(self) -> None:
        if self._file is not None:
            if self._written != self.intensity.shape[0]:
                self._file.close()
                self._file = None
                raise ValueError("not all vibration frames were written")
            self._file.close()
            self._file = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._file is not None:
            self._file.close()


def read_metadata(path: str | Path) -> dict:
    with h5py.File(path, "r") as file:
        return json.loads(file.attrs["metadata_json"])
