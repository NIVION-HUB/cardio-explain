"""SHAP helpers for global and individual Random Forest explanations."""
from __future__ import annotations

import numpy as np
import shap

from src.schema import display_feature_name


def create_tree_explainer(fitted_pipeline):
    """Create a TreeExplainer for the fitted Random Forest estimator."""
    return shap.TreeExplainer(fitted_pipeline.named_steps["classifier"])


def positive_class_explanation(explainer, transformed_values, feature_names):
    """Return a SHAP Explanation for class 1, handling SHAP output shapes."""
    raw = explainer(transformed_values, check_additivity=False)

    if isinstance(raw, list):
        if len(raw) < 2:
            raise ValueError("SHAP returned fewer than two class explanations.")
        selected = raw[1]
        values = np.asarray(selected.values)
        base_values = np.asarray(selected.base_values)
        data_values = np.asarray(selected.data)
    else:
        values = np.asarray(raw.values)
        base_values = np.asarray(raw.base_values)
        data_values = np.asarray(raw.data)
        if values.ndim == 3:
            if values.shape[-1] < 2:
                raise ValueError(f"Unexpected SHAP class dimension: {values.shape}")
            values = values[:, :, 1]
            if base_values.ndim == 2:
                base_values = base_values[:, 1]
        elif values.ndim != 2:
            raise ValueError(f"Unexpected SHAP values shape: {values.shape}")

    readable_names = [display_feature_name(name) for name in feature_names]
    return shap.Explanation(
        values=values,
        base_values=base_values,
        data=data_values,
        feature_names=readable_names,
    )


def make_global_shap_plot(explainer, transformed_training_data, feature_names, output_path):
    """Save mean absolute SHAP importance for the positive class."""
    explanation = positive_class_explanation(
        explainer, transformed_training_data, feature_names
    )
    mean_abs = np.mean(np.abs(explanation.values), axis=0)
    order = np.argsort(mean_abs)[-15:]
    labels = np.asarray(explanation.feature_names, dtype=object)[order]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, max(4, len(order) * 0.35)))
    ax.barh(labels, mean_abs[order])
    ax.set_title("Global SHAP feature contribution (positive class)")
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_ylabel("Model feature")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return explanation
