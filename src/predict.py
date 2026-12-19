"""Shared inference and explanation functions used by Streamlit and tests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.explain import create_tree_explainer, positive_class_explanation
from src.schema import BINARY_OR_COUNT, FEATURES, NUMERIC, ONE_HOT

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "artifacts" / "heart_model.joblib"
METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"


def load_bundle() -> dict:
    """Load the project-owned model and metadata; fail clearly on version drift."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Model artifacts are missing. Run `python -m src.train` first.")
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    expected = metadata.get("versions", {}).get("sklearn")
    if expected != sklearn.__version__:
        raise RuntimeError(
            "The installed scikit-learn version does not match the version used to train "
            f"this model (model: {expected}; installed: {sklearn.__version__}). "
            "Run `python -m src.train` first to retrain the model in this environment."
        )
    pipeline = joblib.load(MODEL_PATH)
    explainer = create_tree_explainer(pipeline)
    return {"pipeline": pipeline, "metadata": metadata, "explainer": explainer}


def validate_inputs(inputs: Mapping) -> list[str]:
    """Return human-readable validation errors; never silently clamp inputs."""
    errors = []
    missing = [feature for feature in FEATURES if feature not in inputs]
    if missing:
        errors.append(f"Missing required field(s): {', '.join(missing)}.")
        return errors

    for name, (label, minimum, maximum, _unit) in NUMERIC.items():
        try:
            value = float(inputs[name])
            if not np.isfinite(value):
                raise ValueError
            if value < minimum or value > maximum:
                errors.append(f"{label} must be between {minimum} and {maximum}.")
        except (TypeError, ValueError):
            errors.append(f"{label} must be a finite number.")

    for group in (BINARY_OR_COUNT, ONE_HOT):
        for name, (label, code_map) in group.items():
            try:
                value = float(inputs[name])
                valid = {float(code) for code in code_map}
                if not np.isfinite(value) or value not in valid:
                    errors.append(f"Choose a valid option for {label}.")
            except (TypeError, ValueError):
                errors.append(f"Choose a valid option for {label}.")
    return errors


def input_frame(inputs: Mapping) -> pd.DataFrame:
    """Create a one-row numeric frame in the locked schema feature order."""
    return pd.DataFrame([[float(inputs[name]) for name in FEATURES]], columns=FEATURES)


def score(df: pd.DataFrame, bundle: dict | None = None) -> float:
    """Return the model score for the dataset's positive class (not clinical risk)."""
    bundle = bundle or load_bundle()
    ordered = df.loc[:, FEATURES].astype(float)
    probabilities = bundle["pipeline"].predict_proba(ordered)
    classes = list(bundle["pipeline"].named_steps["classifier"].classes_)
    positive_index = classes.index(1)
    return float(probabilities[0, positive_index])


def explain_one(df: pd.DataFrame, bundle: dict | None = None):
    """Explain one row for class 1 using the fitted preprocessor and TreeExplainer."""
    bundle = bundle or load_bundle()
    ordered = df.loc[:, FEATURES].astype(float)
    pipeline = bundle["pipeline"]
    transformed = pipeline[:-1].transform(ordered)
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    return positive_class_explanation(bundle["explainer"], transformed, feature_names)


def top_drivers(explanation, k: int = 3) -> str:
    """Describe the largest absolute SHAP contributions without causal language."""
    values = np.asarray(explanation.values)
    if values.ndim == 2:
        values = values[0]
    names = list(explanation.feature_names)
    if len(values) != len(names):
        raise ValueError("SHAP contribution count does not match feature names.")
    indices = np.argsort(np.abs(values))[::-1][:k]
    descriptions = []
    for index in indices:
        value = float(values[index])
        if abs(value) < 1e-12:
            continue
        direction = "up" if value > 0 else "down"
        descriptions.append(f"{names[index]} pushed the model score {direction}")
    if not descriptions:
        return "No individual feature had a material SHAP contribution for this row."
    return "Model explanation: " + "; ".join(descriptions) + "."


def out_of_range(inputs: Mapping, metadata: dict) -> list[str]:
    """Warn if a value is outside the corresponding training-data min/max."""
    warnings = []
    stats = metadata.get("feature_stats", {})
    labels = {}
    for group in (NUMERIC, BINARY_OR_COUNT, ONE_HOT):
        for feature, definition in group.items():
            labels[feature] = definition[0]
    for feature in FEATURES:
        if feature not in inputs or feature not in stats:
            continue
        value = float(inputs[feature])
        low = stats[feature].get("min")
        high = stats[feature].get("max")
        if low is not None and high is not None and (value < low or value > high):
            warnings.append(
                f"{labels.get(feature, feature)} is outside the training data range "
                f"({low:g} to {high:g}); the model may be unreliable for this input."
            )
    return warnings
