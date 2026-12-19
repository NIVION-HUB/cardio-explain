"""Thin Streamlit interface; all model logic lives in src/predict.py."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st

from src.predict import (
    PROJECT_ROOT,
    explain_one,
    input_frame,
    load_bundle,
    out_of_range,
    score,
    top_drivers,
    validate_inputs,
)
from src.schema import BINARY_OR_COUNT, FEATURES, NUMERIC, ONE_HOT

DISCLAIMER = (
    "**Educational prototype — not a medical device.** The output is a model score "
    "for a public-dataset label, not a diagnosis or clinical risk. A low score never "
    "means ‘safe’. Seek a clinician for any symptoms."
)

st.set_page_config(
    page_title="Explainable Heart-Disease Model Demo",
    page_icon="🫀",
    layout="wide",
)

st.title("Explainable Heart-Disease Model Demo")
st.caption("Random Forest • SHAP explanations • UCI Cleveland dataset")
st.warning(DISCLAIMER)


@st.cache_resource
def get_bundle():
    return load_bundle()


bundle = None
load_error = None
try:
    bundle = get_bundle()
except (FileNotFoundError, RuntimeError, ValueError) as exc:
    load_error = str(exc)

predict_tab, about_tab = st.tabs(["Predict", "About"])

with predict_tab:
    if bundle is None:
        st.error(load_error or "Model could not be loaded.")
        st.info("After placing the dataset in data/raw/, run `python -m src.train` first.")
    else:
        metadata = bundle["metadata"]
        st.subheader("Model input")
        st.caption(
            "Enter values taken from appropriate clinical records. This form uses "
            "legacy UCI dataset fields and codes; it is not a substitute for clinical assessment."
        )
        defaults = metadata["feature_stats"]
        submitted_values = {}
        with st.form("patient_input_form"):
            left, right = st.columns(2)
            for index, feature in enumerate(FEATURES):
                container = left if index % 2 == 0 else right
                with container:
                    if feature in NUMERIC:
                        label, ui_min, ui_max, unit = NUMERIC[feature]
                        value = float(defaults[feature]["median"])
                        step = 0.1 if feature == "oldpeak" else 1.0
                        submitted_values[feature] = st.number_input(
                            f"{label}" + (f" ({unit})" if unit else ""),
                            min_value=float(ui_min),
                            max_value=float(ui_max),
                            value=value,
                            step=step,
                            key=f"input_{feature}",
                            help="Training-data default. UI limits are input bounds, not medical recommendations.",
                        )
                    elif feature in BINARY_OR_COUNT:
                        label, code_map = BINARY_OR_COUNT[feature]
                        options = [float(code) for code in code_map]
                        default = float(defaults[feature]["mode"])
                        default_index = options.index(default) if default in options else 0
                        selected = st.selectbox(
                            label,
                            options=options,
                            index=default_index,
                            format_func=lambda code, mapping=code_map: mapping[int(code)],
                            key=f"input_{feature}",
                        )
                        submitted_values[feature] = selected
                    else:
                        label, code_map = ONE_HOT[feature]
                        options = [float(code) for code in code_map]
                        default = float(defaults[feature]["mode"])
                        default_index = options.index(default) if default in options else 0
                        selected = st.selectbox(
                            label,
                            options=options,
                            index=default_index,
                            format_func=lambda code, mapping=code_map: mapping[int(code)],
                            key=f"input_{feature}",
                        )
                        submitted_values[feature] = selected
            submitted = st.form_submit_button("Generate model score and explanation", type="primary")

        if submitted:
            errors = validate_inputs(submitted_values)
            if errors:
                for error in errors:
                    st.error(error)
            else:
                patient_frame = input_frame(submitted_values)
                model_score = score(patient_frame, bundle)
                explanation = explain_one(patient_frame, bundle)
                st.divider()
                st.subheader("Model output")
                st.metric("Model score", f"{model_score * 100:.1f}%")
                cutoff_note = "above" if model_score >= 0.5 else "below"
                st.write(
                    f"This score is {cutoff_note} the model's fixed 0.5 cutoff for the "
                    "dataset label. It is not a clinical risk estimate."
                )
                st.info(top_drivers(explanation, k=3))
                st.subheader("Why did the model produce this score?")
                fig, ax = plt.subplots(figsize=(9, 5))
                plt.sca(ax)
                shap.plots.waterfall(explanation[0], max_display=8, show=False)
                st.pyplot(fig, clear_figure=True)
                plt.close(fig)
                warnings = out_of_range(submitted_values, metadata)
                if warnings:
                    st.subheader("Training-range warnings")
                    for warning in warnings:
                        st.warning(warning)
                st.caption(DISCLAIMER)

with about_tab:
    st.subheader("About this project")
    st.write(
        "This educational project compares Logistic Regression with a Random Forest "
        "on the Cleveland subset of the UCI Heart Disease dataset. The Random Forest "
        "is the model served in the demonstration; SHAP describes the fitted model's "
        "feature contributions, not medical causes."
    )
    st.markdown("**Dataset source:** [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)")
    metrics_path = PROJECT_ROOT / "reports" / "metrics.json"
    shap_path = PROJECT_ROOT / "reports" / "shap_global.png"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        st.subheader("Cross-validation summary")
        rows = []
        for model_name, model_metrics in metrics["cross_validation"]["models"].items():
            for metric_name, values in model_metrics.items():
                rows.append({
                    "Model": model_name.replace("_", " ").title(),
                    "Metric": metric_name.upper(),
                    "Mean": values["mean"],
                    "Std. dev.": values["std"],
                })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        rf_test = metrics["held_out_test"]["models"].get("random_forest", {})
        if rf_test:
            st.subheader("Random Forest — held-out test results")
            test_rows = []
            for metric_name, value in rf_test["metrics"].items():
                ci = rf_test["bootstrap_95_ci"][metric_name]
                test_rows.append({
                    "Metric": metric_name.upper(),
                    "Value": value,
                    "95% CI lower": ci["lower_95"],
                    "95% CI upper": ci["upper_95"],
                })
            st.dataframe(pd.DataFrame(test_rows), use_container_width=True, hide_index=True)
            st.caption(f"Held-out test rows: {metrics['held_out_test']['test_count']}; class counts: {metrics['held_out_test']['class_counts']}.")
    else:
        st.info("Training metrics will appear here after `python -m src.train` completes.")
    if shap_path.exists():
        st.subheader("Global SHAP summary")
        st.image(str(shap_path), use_container_width=True)
    st.subheader("Important limitations")
    st.markdown(
        "- The Cleveland dataset is small and historical (303 rows; originally collected in the late 1980s).\n"
        "- It has not been validated for Indian patients or any specific current population.\n"
        "- The displayed score is not a calibrated clinical risk or diagnosis.\n"
        "- SHAP explains how this model responds to inputs; it does not establish causation.\n"
        "- Never use a low score to delay care or ignore symptoms."
    )
    st.warning(DISCLAIMER)
