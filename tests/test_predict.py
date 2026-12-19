import numpy as np
import pytest

from src.predict import (
    MODEL_PATH,
    explain_one,
    input_frame,
    load_bundle,
    score,
    validate_inputs,
)
from src.schema import BINARY_OR_COUNT, FEATURES, NUMERIC, ONE_HOT


def sample_inputs(bundle):
    stats = bundle["metadata"]["feature_stats"]
    values = {name: float(stats[name]["median"]) for name in NUMERIC}
    for group in (BINARY_OR_COUNT, ONE_HOT):
        for name, _definition in group.items():
            values[name] = float(stats[name]["mode"])
    return values


@pytest.fixture(scope="module")
def bundle():
    if not MODEL_PATH.exists():
        pytest.skip("Run `python -m src.train` before prediction tests.")
    return load_bundle()


def test_validate_rejects_invalid_codes_and_bounds():
    values = {name: 1.0 for name in FEATURES}
    values.update({"age": -1.0, "cp": 9.0})
    errors = validate_inputs(values)
    assert any("Age" in error for error in errors)
    assert any("Chest-pain" in error for error in errors)


def test_score_is_finite_probability_and_explanation_is_additive(bundle):
    values = sample_inputs(bundle)
    errors = validate_inputs(values)
    assert errors == []
    frame = input_frame(values)
    assert list(frame.columns) == FEATURES
    model_score = score(frame, bundle)
    assert np.isfinite(model_score)
    assert 0.0 <= model_score <= 1.0

    explanation = explain_one(frame, bundle)
    values_array = np.asarray(explanation.values)
    if values_array.ndim == 2:
        values_array = values_array[0]
    base_values = np.asarray(explanation.base_values)
    base_value = float(base_values.reshape(-1)[0])
    reconstructed = base_value + float(np.sum(values_array))
    assert np.isclose(reconstructed, model_score, atol=1e-4)
    assert len(values_array) == len(explanation.feature_names)
