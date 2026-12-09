"""Tests for vibration-field storage, timelines and lazy evaluation."""

import numpy as np

from vibration_fields.evaluator import VibrationField
from vibration_fields.normalization import normalize_intensity
from vibration_fields.storage import VibrationFieldWriter
from vibration_fields.timeline import build_text_timeline, build_timeline


def _square_mesh():
    points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    triangles = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    return points, triangles


def _square_mass_matrix():
    from scipy.sparse import diags

    return diags([0.25, 0.25, 0.25, 0.25], format="csr")


def test_field_normalization_by_max():
    values = np.array([1.0, 3.0, 2.0, 0.0])
    normalized = normalize_intensity(values, _square_mass_matrix(), "max")
    np.testing.assert_allclose(normalized, values / 3.0)


def test_field_normalization_by_integral():
    values = np.array([1.0, 3.0, 2.0, 0.0])
    normalized = normalize_intensity(values, _square_mass_matrix(), "integral")
    np.testing.assert_allclose(normalized, values / 1.5)


def test_timeline_has_expected_stage_sequence():
    timeline = build_timeline(1.0, 1.0, 1.0, 1.0, 0.5)
    assert timeline.times[0] == 0.0
    assert timeline.times[-1] == 4.0
    assert timeline.morph_parameter.min() == 0.0
    assert timeline.morph_parameter.max() == 2.0
    assert timeline.stages[0] == "morph_initial_to_S"
    assert "hold_S" in timeline.stages
    assert "morph_S_to_C" in timeline.stages
    assert timeline.stages[-1] == "hold_C"


def test_timeline_can_start_immediately_at_s():
    timeline = build_timeline(1.0, 1.0, 1.0, 1.0, 0.5, start_at_s=True)
    assert timeline.times[-1] == 3.0
    assert timeline.morph_parameter[0] == 1.0
    assert timeline.morph_parameter.max() == 2.0
    assert timeline.stages == ("hold_S", "morph_S_to_C", "hold_C")


def test_text_timeline_holds_each_letter_and_can_start_at_first():
    timeline = build_text_timeline(3, hold_duration=2.0, morph_duration=1.0, sample_interval=0.5)
    assert timeline.times[0] == 0.0
    assert timeline.morph_parameter[0] == 0.0
    assert timeline.times[-1] == 8.0
    assert timeline.morph_parameter[-1] == 2.0
    assert timeline.stages[0] == "hold_0"
    assert timeline.stages[-1] == "hold_2"


def test_text_timeline_can_include_initial_empty_stage():
    timeline = build_text_timeline(
        2, hold_duration=1.0, morph_duration=1.0, sample_interval=0.5,
        start_at_first=False, initial_duration=2.0,
    )
    assert timeline.morph_parameter[0] == -1.0
    assert timeline.morph_parameter[np.where(timeline.times == 2.0)[0][0]] == 0.0
    assert timeline.times[-1] == 5.0


def test_hdf5_field_evaluation_interpolates_time_and_gradient(tmp_path):
    points, triangles = _square_mesh()
    path = tmp_path / "field.h5"
    with VibrationFieldWriter(path, points, triangles, [0.0, 1.0], [0.0, 1.0], ["a", "b"], {"seed": 1}) as writer:
        writer.write_frame(0, points[:, 0] + 2.0 * points[:, 1])
        writer.write_frame(1, 2.0 * (points[:, 0] + 2.0 * points[:, 1]))
    with VibrationField(path) as field:
        values, gradients = field.evaluate([[0.25, 0.25]], 0.5)
        np.testing.assert_allclose(values, [0.75])
        np.testing.assert_allclose(gradients, [[1.5, 3.0]])
        np.testing.assert_allclose(field.vertex_values(0.0), points[:, 0] + 2.0 * points[:, 1])


def test_static_field_caches_values_and_gradients(tmp_path):
    points, triangles = _square_mesh()
    path = tmp_path / "static_field.h5"
    values = points[:, 0] + 2.0 * points[:, 1]
    with VibrationFieldWriter(
        path, points, triangles, [0.0, 10.0], [0.0, 0.0],
        ["static", "static"], {"static": True},
    ) as writer:
        writer.write_frame(0, values)
        writer.write_frame(1, values)
    with VibrationField(path) as field:
        assert field.is_static
        evaluated, gradients = field.evaluate([[0.25, 0.25]], 7.5)
        np.testing.assert_allclose(evaluated, [0.75])
        np.testing.assert_allclose(gradients, [[1.0, 2.0]])
        np.testing.assert_allclose(field.vertex_values(7.5), values)
