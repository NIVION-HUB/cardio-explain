"""Dataset loading, schema validation, and deterministic train/test split."""
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import BINARY_OR_COUNT, COLUMNS, FEATURES, ONE_HOT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "processed.cleveland.data"
RANDOM_STATE = 42


def load_dataset(path: Path | str = DEFAULT_DATA_PATH) -> Tuple[pd.DataFrame, pd.Series]:
    """Load the original 303-row Cleveland file and enforce the v2 spec checks."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download processed.cleveland.data from the UCI Heart Disease dataset page "
            "and place it in data/raw/. See data/README.md."
        )

    frame = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")
    frame = frame.apply(pd.to_numeric, errors="raise").astype(float)

    assert frame.shape == (303, 14), (
        f"Expected Cleveland data shape (303, 14), received {frame.shape}. "
        "Stop and inspect the dataset file; do not alter this assertion."
    )
    assert not frame.duplicated().any(), "Duplicate rows found; inspect the source file."

    expected_missing = {"ca": 4, "thal": 2}
    observed_missing = frame.isna().sum()
    for column in COLUMNS[:-1]:
        expected = expected_missing.get(column, 0)
        assert int(observed_missing[column]) == expected, (
            f"Unexpected missing-value count for {column}: "
            f"expected {expected}, found {int(observed_missing[column])}."
        )

    allowed_codes = {}
    for name, (_, codes) in {**BINARY_OR_COUNT, **ONE_HOT}.items():
        allowed_codes[name] = {float(code) for code in codes}
    for column, valid_values in allowed_codes.items():
        present = set(frame[column].dropna().astype(float).unique())
        assert present.issubset(valid_values), (
            f"Unexpected category code(s) in {column}: {sorted(present - valid_values)}"
        )

    original_target_counts = frame["target"].value_counts().to_dict()
    assert set(original_target_counts).issubset({0.0, 1.0, 2.0, 3.0, 4.0})
    y = (frame["target"] > 0).astype(int).rename("target")
    counts = y.value_counts().to_dict()
    assert counts.get(0, 0) == 164 and counts.get(1, 0) == 139, (
        "Unexpected binary target counts; expected 164 negatives and 139 positives, "
        f"received {counts}. Stop and inspect the file."
    )

    X = frame.loc[:, FEATURES].astype(float)
    assert "target" not in X.columns
    assert len(X) == len(y)
    return X, y


def split_dataset(X: pd.DataFrame, y: pd.Series):
    """Create the locked stratified 80/20 split."""
    return train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )
