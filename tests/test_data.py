from pathlib import Path

import pytest

from src.data import DEFAULT_DATA_PATH, load_dataset, split_dataset
from src.schema import FEATURES


def test_data_schema_and_target():
    if not DEFAULT_DATA_PATH.exists():
        pytest.skip("Place the official processed.cleveland.data file in data/raw/ first.")
    X, y = load_dataset()
    assert X.shape == (303, 13)
    assert list(X.columns) == FEATURES
    assert len(y) == 303
    assert set(y.unique()) == {0, 1}
    assert "target" not in X.columns
    assert X.isna().sum().to_dict()["ca"] == 4
    assert X.isna().sum().to_dict()["thal"] == 2


def test_split_is_stratified_and_reproducible():
    if not DEFAULT_DATA_PATH.exists():
        pytest.skip("Place the official processed.cleveland.data file in data/raw/ first.")
    X, y = load_dataset()
    split_a = split_dataset(X, y)
    split_b = split_dataset(X, y)
    assert len(split_a[0]) == 242
    assert len(split_a[1]) == 61
    assert split_a[0].equals(split_b[0])
    assert split_a[1].equals(split_b[1])
