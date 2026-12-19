"""Train, compare, evaluate, explain, and save the v1 Cleveland XAI model."""
from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

from src.data import DEFAULT_DATA_PATH, PROJECT_ROOT, load_dataset, split_dataset
from src.explain import create_tree_explainer, make_global_shap_plot
from src.schema import (
    BINARY_OR_COUNT,
    FEATURES,
    NUMERIC,
    ONE_HOT,
    SCHEMA_VERSION,
)

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
SEED = 42
THRESHOLD = 0.5
RF_PARAMS = {
    "n_estimators": 300,
    "min_samples_leaf": 2,
    "random_state": 42,
    "n_jobs": -1,
}


def build_pipeline(model_kind: str) -> Pipeline:
    """Create leakage-safe preprocessing plus the requested classifier."""
    if model_kind not in {"logistic_regression", "random_forest"}:
        raise ValueError(f"Unsupported model kind: {model_kind}")

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if model_kind == "logistic_regression":
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(numeric_steps)

    binary_transformer = SimpleImputer(strategy="most_frequent")
    category_codes = [
        [float(code) for code in ONE_HOT[name][1].keys()]
        for name in ONE_HOT
    ]
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            categories=category_codes,
            sparse_output=False,
            handle_unknown="error",
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, list(NUMERIC)),
            ("bin", binary_transformer, list(BINARY_OR_COUNT)),
            ("cat", categorical_transformer, list(ONE_HOT)),
        ],
        remainder="drop",
        sparse_threshold=0,
        verbose_feature_names_out=True,
    )

    if model_kind == "logistic_regression":
        classifier = LogisticRegression(max_iter=2000, random_state=SEED)
    else:
        classifier = RandomForestClassifier(**RF_PARAMS)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])


def _scoring() -> dict:
    from sklearn.metrics import make_scorer
    return {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
    }


def _metric_values(y_true, y_score, threshold=THRESHOLD) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
    }


def _bootstrap_intervals(y_true, y_score, n_bootstrap=1000, seed=SEED) -> dict:
    """Class-stratified bootstrap CIs; both classes remain present per replicate."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    positive_indices = np.flatnonzero(y_true == 1)
    negative_indices = np.flatnonzero(y_true == 0)
    if len(positive_indices) == 0 or len(negative_indices) == 0:
        raise ValueError("Bootstrap intervals require both target classes in the test set.")

    rng = np.random.default_rng(seed)
    samples = {key: [] for key in _metric_values(y_true, y_score)}
    for _ in range(n_bootstrap):
        sampled_positive = rng.choice(positive_indices, size=len(positive_indices), replace=True)
        sampled_negative = rng.choice(negative_indices, size=len(negative_indices), replace=True)
        indices = np.concatenate([sampled_negative, sampled_positive])
        values = _metric_values(y_true[indices], y_score[indices])
        for key, value in values.items():
            samples[key].append(value)

    return {
        key: {
            "lower_95": float(np.percentile(values, 2.5)),
            "upper_95": float(np.percentile(values, 97.5)),
        }
        for key, values in samples.items()
    }


def _feature_stats(X_train: pd.DataFrame) -> dict:
    stats = {}
    for feature in FEATURES:
        series = X_train[feature].dropna().astype(float)
        mode_values = series.mode().tolist()
        stats[feature] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mode": float(mode_values[0]),
        }
    return stats


def _class_counts(y) -> dict:
    values = pd.Series(y).value_counts().to_dict()
    return {"negative": int(values.get(0, 0)), "positive": int(values.get(1, 0))}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_ready(value):
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _save_evaluation_plots(y_test, test_probabilities: dict, output_dir: Path):
    rf_probability = test_probabilities["random_forest"]
    rf_prediction = (rf_probability >= THRESHOLD).astype(int)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, rf_prediction, labels=[0, 1],
        display_labels=["Dataset label 0", "Dataset label 1"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title("Random Forest — held-out test confusion matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for model_name, probabilities in test_probabilities.items():
        RocCurveDisplay.from_predictions(
            y_test,
            probabilities,
            name=model_name.replace("_", " ").title(),
            ax=ax,
        )
    ax.set_title("Held-out test ROC curves")
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curve.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_dataset(DEFAULT_DATA_PATH)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_summaries = {}
    fitted_models = {}
    test_probabilities = {}
    test_results = {}

    for model_name in ("logistic_regression", "random_forest"):
        print(f"\nTraining and cross-validating {model_name}...")
        pipeline = build_pipeline(model_name)
        cv_result = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=_scoring(),
            return_train_score=False,
            n_jobs=1,
        )
        metric_summary = {}
        for metric in _scoring():
            values = cv_result[f"test_{metric}"]
            metric_summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
            }
        cv_summaries[model_name] = metric_summary
        print("CV mean ROC-AUC:", f"{metric_summary['roc_auc']['mean']:.4f}")

        pipeline.fit(X_train, y_train)
        fitted_models[model_name] = pipeline
        probabilities = pipeline.predict_proba(X_test)[:, list(pipeline.named_steps["classifier"].classes_).index(1)]
        test_probabilities[model_name] = probabilities
        point_metrics = _metric_values(y_test, probabilities)
        intervals = _bootstrap_intervals(y_test, probabilities, n_bootstrap=1000, seed=SEED)
        test_results[model_name] = {
            "metrics": point_metrics,
            "bootstrap_95_ci": intervals,
        }

    rf_pipeline = fitted_models["random_forest"]
    model_path = ARTIFACTS_DIR / "heart_model.joblib"
    joblib.dump(rf_pipeline, model_path)

    # Save diagnostic plots for both baseline and primary model evaluation.
    _save_evaluation_plots(y_test, test_probabilities, REPORTS_DIR)

    # Global SHAP plot uses only training rows and the final fitted Random Forest.
    transformed_train = rf_pipeline[:-1].transform(X_train)
    feature_names = rf_pipeline.named_steps["preprocessor"].get_feature_names_out()
    tree_explainer = create_tree_explainer(rf_pipeline)
    make_global_shap_plot(
        tree_explainer,
        transformed_train,
        feature_names,
        REPORTS_DIR / "shap_global.png",
    )

    source_url = "https://archive.ics.uci.edu/dataset/45/heart+disease"
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "source_url": source_url,
        "source_file": DEFAULT_DATA_PATH.name,
        "file_sha256": _sha256(DEFAULT_DATA_PATH),
        "target_mapping": {"0": 0, "1_to_4": 1, "description": "original target > 0 maps to 1; otherwise 0"},
        "seed": SEED,
        "rf_params": RF_PARAMS,
        "threshold": THRESHOLD,
        "class_counts": {
            "full_dataset": _class_counts(y),
            "training_split": _class_counts(y_train),
            "test_split": _class_counts(y_test),
        },
        "feature_stats": _feature_stats(X_train),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "versions": {
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "shap": shap.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "split": {"test_size": 0.20, "random_state": SEED, "stratified": True},
        "cv": {"folds": 5, "shuffle": True, "random_state": SEED, "primary_metric": "roc_auc"},
    }
    metrics = {
        "threshold": THRESHOLD,
        "cross_validation": {
            "folds": 5,
            "split": "StratifiedKFold(shuffle=True, random_state=42) on training split only",
            "primary_metric": "roc_auc",
            "models": cv_summaries,
        },
        "held_out_test": {
            "test_count": int(len(y_test)),
            "class_counts": _class_counts(y_test),
            "bootstrap": {"method": "class-stratified percentile bootstrap", "resamples": 1000, "seed": SEED},
            "models": test_results,
        },
        "model_selection_note": {
            "served_model": "random_forest",
            "logistic_regression_cv_roc_auc_minus_random_forest": float(
                cv_summaries["logistic_regression"]["roc_auc"]["mean"]
                - cv_summaries["random_forest"]["roc_auc"]["mean"]
            ),
            "note": "If this difference is greater than 0.02, the README must disclose that Logistic Regression had higher mean CV ROC-AUC; the v1 served model remains Random Forest by specification.",
        },
    }

    with (ARTIFACTS_DIR / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(_json_ready(metadata), file, indent=2, allow_nan=False)
    with (REPORTS_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(_json_ready(metrics), file, indent=2, allow_nan=False)

    print("\nCross-validation summary (mean ± standard deviation):")
    for model_name, result in cv_summaries.items():
        print(
            f"{model_name:20s} ROC-AUC: "
            f"{result['roc_auc']['mean']:.4f} ± {result['roc_auc']['std']:.4f}"
        )
    print("\nHeld-out test class counts:", _class_counts(y_test))
    print("Artifacts written to:", ARTIFACTS_DIR)
    print("Reports written to:", REPORTS_DIR)


if __name__ == "__main__":
    main()
