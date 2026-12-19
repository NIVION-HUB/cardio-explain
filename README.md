# Explainable Heart-Disease Model Demo (XAI)

An educational machine-learning prototype built with Python, scikit-learn, Random Forest, SHAP, and Streamlit. It compares a Logistic Regression baseline with a Random Forest classifier on the UCI Cleveland Heart Disease dataset and explains individual and global Random Forest dataset-label scores using SHAP.

> **Medical notice:** This is not a medical device. Its output is a *model score* for a public-dataset label, not a diagnosis or clinical risk. A low score never means “safe”. Seek a clinician for any symptoms.

---

## 1. System Design & Methodology

The project follows a locked specification designed to prevent data leakage, avoid overfitting on a small dataset (303 rows), and separate model inference from UI presentation.

- **Problem framing & target mapping:** Binary classification on the Cleveland subset (`processed.cleveland.data`). Original angiographic narrowing codes `1`–`4` map to `1` (positive dataset label, 139 rows), and code `0` maps to `0` (negative dataset label, 164 rows).
- **Deterministic split:** Stratified 80/20 split (`random_state=42`) performed once before any preprocessing or cross-validation (`242` training rows: `131` negative, `111` positive; `61` held-out test rows: `33` negative, `28` positive).
- **Leakage-safe preprocessing pipelines:** All imputation, scaling (Logistic Regression only), and one-hot encoding live inside `sklearn.pipeline.Pipeline` objects fitted strictly inside each CV fold or on the training split:
  - `NUMERIC` (5 features): `SimpleImputer(strategy="median")` (+ `StandardScaler()` for Logistic Regression).
  - `BINARY_OR_COUNT` (4 features): `SimpleImputer(strategy="most_frequent")`, passed through as float columns.
  - `ONE_HOT` (4 nominal features): `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder` with explicit schema categories (`sparse_output=False`, `handle_unknown="error"`).
  - `ColumnTransformer(..., sparse_threshold=0)` outputs dense arrays for `shap.TreeExplainer`.
- **Model comparison & serving choice:**
  - Models: `LogisticRegression(max_iter=2000, random_state=42)` baseline vs. `RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)` with **no `class_weight`** and **no hyperparameter or threshold tuning**.
  - Evaluation on training split: 5-fold `StratifiedKFold(shuffle=True, random_state=42)` reporting accuracy, precision, recall, specificity (`recall_score(pos_label=0)`), F1, and primary metric ROC-AUC.
  - Served model: Random Forest with a fixed `0.5` cutoff. Spec rule: if Logistic Regression beats Random Forest by `> 0.02` mean CV ROC-AUC, it must be disclosed; regardless of margin, the measured comparison is recorded in `reports/metrics.json` and disclosed below.
- **Explainability methodology:** `shap.TreeExplainer` over the fitted Random Forest estimator for class `1` only. Local predictions display the top 3 features by `|SHAP|` using neutral wording (`"pushed the model score up/down"`) and a waterfall plot (`max_display=8`); global behavior is pre-rendered from training rows (`reports/shap_global.png`).
- **Final held-out evaluation:** Evaluated once on the 61-row test set with 1,000-resample class-stratified percentile bootstrap 95% confidence intervals (`seed=42`).

---

## 2. Dataset & Feature Schema

- **Source:** UCI Machine Learning Repository — Heart Disease (Cleveland `processed.cleveland.data`), [dataset page](https://archive.ics.uci.edu/dataset/45/heart+disease).
- **Verified file integrity:** `303` rows × `14` columns, `0` duplicate rows, missing values (`?`) in `ca` (`4`) and `thal` (`2`), SHA-256 `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`.

All feature names, types, UI bounds, and category mappings are defined once in [`src/schema.py`](src/schema.py):

| Feature | Group | Label | Range / Allowed Codes |
|---|---|---|---|
| `age` | Numeric | Age | `18`–`100` years |
| `trestbps` | Numeric | Resting blood pressure | `80`–`220` mm Hg |
| `chol` | Numeric | Serum cholesterol | `100`–`600` mg/dl |
| `thalach` | Numeric | Maximum heart rate achieved | `60`–`220` bpm |
| `oldpeak` | Numeric | ST depression (exercise vs rest) | `0.0`–`7.0` |
| `sex` | Binary/Count | Sex (dataset code) | `0`: Female, `1`: Male |
| `fbs` | Binary/Count | Fasting blood sugar > 120 mg/dl | `0`: No, `1`: Yes |
| `exang` | Binary/Count | Exercise-induced angina | `0`: No, `1`: Yes |
| `ca` | Binary/Count | Major vessels coloured by fluoroscopy | `0`, `1`, `2`, `3` |
| `cp` | One-Hot | Chest-pain type | `1`: Typical angina, `2`: Atypical angina, `3`: Non-anginal pain, `4`: Asymptomatic |
| `restecg` | One-Hot | Resting ECG | `0`: Normal, `1`: ST-T abnormality, `2`: Left ventricular hypertrophy |
| `slope` | One-Hot | Peak-exercise ST slope | `1`: Upsloping, `2`: Flat, `3`: Downsloping |
| `thal` | One-Hot | Thalassemia test result | `3`: Normal, `6`: Fixed defect, `7`: Reversible defect |

---

## 3. Technology Implementation, Modules & Integration

### Architecture & Data Flow

```mermaid
flowchart LR
    Raw["data/raw/processed.cleveland.data"] --> Data["src/data.py<br/>load_dataset + split_dataset"]
    Schema["src/schema.py<br/>FEATURES, bounds, codes"] --> Data
    Schema --> Train["src/train.py<br/>5-fold CV, fit, bootstrap CIs"]
    Schema --> Predict["src/predict.py<br/>validate_inputs, score, explain_one"]
    Data --> Train
    Train --> Artifacts["artifacts/<br/>heart_model.joblib + model_metadata.json"]
    Train --> Reports["reports/<br/>metrics.json + PNG plots"]
    Explain["src/explain.py<br/>create_tree_explainer, positive_class_explanation"] --> Train
    Explain --> Predict
    Artifacts --> Predict
    Predict --> App["app.py<br/>Streamlit Predict & About tabs"]
    Reports --> App
```

### Modules & Key Logic

| Module | Responsibility | Key Functions & Symbols |
|---|---|---|
| [`src/schema.py`](src/schema.py) | Single source of truth for schema (`SCHEMA_VERSION = "1.0"`) | `COLUMNS`, `NUMERIC`, `BINARY_OR_COUNT`, `ONE_HOT`, `FEATURES`, `display_feature_name()` |
| [`src/data.py`](src/data.py) | Loads CSV (`na_values="?"`), casts all columns to `float`, enforces shape/duplicate/missing/code/class-count assertions, and performs the locked split | `load_dataset()`, `split_dataset()` (`test_size=0.20`, `RANDOM_STATE=42`, `stratify=y`) |
| [`src/train.py`](src/train.py) | Builds leakage-safe pipelines, runs 5-fold CV for LR & RF, fits final models, computes 1,000-resample bootstrap CIs, exports plots/artifacts/metrics | `build_pipeline()`, `_scoring()`, `_metric_values()`, `_bootstrap_intervals()`, `_feature_stats()`, `_save_evaluation_plots()`, `main()` |
| [`src/explain.py`](src/explain.py) | Wraps `shap.TreeExplainer`, normalizes 2-D/3-D/list SHAP return shapes to class `1`, maps `ColumnTransformer` names to readable labels, saves global bar chart | `create_tree_explainer()`, `positive_class_explanation()`, `make_global_shap_plot()` |
| [`src/predict.py`](src/predict.py) | Shared inference & validation layer used by both Streamlit and `pytest`; rejects version drift on load and checks bounds/codes/training-range warnings | `load_bundle()`, `validate_inputs()`, `input_frame()`, `score()`, `explain_one()`, `top_drivers()`, `out_of_range()` |
| [`app.py`](app.py) | Thin Streamlit UI (`@st.cache_resource` bundle cache); **Predict** tab renders schema-driven form, `"Model score"` metric, `0.5` cutoff note, top 3 drivers, waterfall plot, range warnings; **About** tab displays `metrics.json` & `shap_global.png` | `get_bundle()`, `DISCLAIMER`, `predict_tab`, `about_tab` |
| [`tests/`](tests) | Automated contract, reproducibility, validation, SHAP additivity, and Streamlit `AppTest` checks | `tests/test_data.py`, `tests/test_predict.py`, `tests/test_app.py` |

### Integration Details

- **Training-to-serving contract:** `src/train.py` serializes the full RF preprocessing+classifier pipeline (`artifacts/heart_model.joblib`) alongside `artifacts/model_metadata.json` containing training min/max/median/mode statistics, file SHA-256, and runtime library versions. `load_bundle()` verifies that installed `scikit-learn` matches `metadata["versions"]["sklearn"]` before loading the pickle.
- **UI-to-model separation:** `app.py` contains zero ML logic—it builds form defaults from `metadata["feature_stats"]`, validates inputs via `validate_inputs()`, runs `score()` and `explain_one()`, and flags values outside training min/max via `out_of_range()`.

---

## 4. Hardware & Software Setup

### Verified Environment

| Component | Measured Value |
|---|---|
| Operating System | Windows (`Windows-10-10.0.26300-SP0`, `AMD64`) |
| Processor / Compute | `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel`, 12 logical CPUs (CPU-only; no GPU required) |
| Python | `3.11.9` |
| Core ML / XAI Stack | `scikit-learn==1.9.1`, `shap==0.51.0`, `numpy==2.4.6`, `pandas==3.1.2`, `joblib==1.6.0` |
| UI / Plotting / Testing | `streamlit==1.68.0`, `matplotlib==3.11.2`, `pytest==9.2.0` |
| Dependency Lockfile | [`requirements-lock.txt`](requirements-lock.txt) (55 pinned packages from `pip freeze`) |

### Project Structure

```text
heart-disease-xai/
├── data/
│   ├── raw/processed.cleveland.data   # downloaded once from UCI; not bundled in Git
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── schema.py
│   ├── data.py
│   ├── train.py
│   ├── explain.py
│   └── predict.py
├── tests/
│   ├── test_data.py
│   ├── test_predict.py
│   └── test_app.py
├── artifacts/                         # heart_model.joblib (gitignored), model_metadata.json
├── reports/                           # metrics.json + confusion_matrix/roc_curve/shap PNGs
├── app.py
├── pytest.ini
├── requirements.txt
├── requirements-lock.txt
├── README.md
└── .gitignore
```

### Setup, Train, Test & Run Commands (Windows PowerShell)

```powershell
# 1. Create virtual environment and install dependencies
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1        # if blocked, invoke .\.venv\Scripts\python.exe directly
python -m pip install --upgrade pip
pip install -r requirements.txt

# 2. Download dataset once (verify 303 lines)
New-Item -ItemType Directory -Force -Path "data/raw" | Out-Null
Invoke-WebRequest `
  -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data" `
  -OutFile "data/raw/processed.cleveland.data"
(Get-Content data\raw\processed.cleveland.data).Count

# 3. Train, evaluate, and generate artifacts + reports
python -m src.train

# 4. Run automated test suite
pytest -q

# 5. Launch the web application (http://localhost:8501)
streamlit run app.py
```

---

## 5. Evaluation Metrics & Error Analysis

All metrics below are taken directly from [`reports/metrics.json`](reports/metrics.json) (cutoff `0.5`, seed `42`).

### 5-Fold Cross-Validation Summary (Training Split: 242 Rows)

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.839 ± 0.018 | 0.877 ± 0.080 | 0.766 ± 0.050 | 0.900 ± 0.070 | 0.814 ± 0.011 | 0.907 ± 0.020 |
| Random Forest (served) | 0.826 ± 0.032 | 0.831 ± 0.036 | 0.783 ± 0.100 | 0.862 ± 0.045 | 0.802 ± 0.048 | 0.894 ± 0.028 |

> **CV model comparison disclosure:** Logistic Regression scored slightly higher in 5-fold CV (mean ROC-AUC `0.907` vs. `0.894` for Random Forest; exact values `0.9068` vs. `0.8944`, difference `0.0125`, or `0.013` rounded to three decimal places). Because this gap is below the `0.02` threshold, serving the Random Forest follows the v2 specification.

### Held-Out Test Set Summary (61 Rows: 33 Negative, 28 Positive)

Because the held-out test set has only 61 rows, a few predictions can shift these metrics substantially, which is reflected in the 1,000-resample class-stratified bootstrap 95% confidence intervals below:

| Model | Metric | Point Estimate | 95% Bootstrap CI |
|---|---|---|---|
| Random Forest (served) | Accuracy | 0.902 | 0.836 – 0.967 |
| Random Forest (served) | Precision | 0.844 | 0.750 – 0.964 |
| Random Forest (served) | Recall | 0.964 | 0.893 – 1.000 |
| Random Forest (served) | Specificity | 0.848 | 0.727 – 0.970 |
| Random Forest (served) | F1 | 0.900 | 0.833 – 0.966 |
| Random Forest (served) | ROC-AUC | 0.947 | 0.884 – 0.994 |
| Logistic Regression (baseline) | Accuracy | 0.869 | 0.787 – 0.951 |
| Logistic Regression (baseline) | Precision | 0.813 | 0.706 – 0.931 |
| Logistic Regression (baseline) | Recall | 0.929 | 0.821 – 1.000 |
| Logistic Regression (baseline) | Specificity | 0.818 | 0.667 – 0.939 |
| Logistic Regression (baseline) | F1 | 0.867 | 0.781 – 0.949 |
| Logistic Regression (baseline) | ROC-AUC | 0.958 | 0.903 – 0.997 |

### Held-Out Test Error Analysis

Observed confusion matrices at the `0.5` cutoff on the 61 held-out test rows (`TN, FP, FN, TP`):

- **Random Forest:** `TN = 28`, `FP = 5`, `FN = 1`, `TP = 27` (`6` errors total out of `61`).
- **Logistic Regression:** `TN = 27`, `FP = 6`, `FN = 2`, `TP = 26` (`8` errors total out of `61`).

Inspecting all 6 misclassified held-out test cases for the served Random Forest:

| True Label | Predicted Label | Model Score | Key Input Profile | Error Pattern |
|---|---|---|---|---|
| `0` | `1` (FP) | `0.5760` | `age=58`, `sex=1`, `cp=2`, `thalach=144`, `oldpeak=0.4`, `ca=NaN`, `thal=7` | Borderline score above `0.5`; missing `ca` (imputed to `0.0`) paired with `thal=7` (reversible defect) |
| `0` | `1` (FP) | `0.5838` | `age=66`, `sex=1`, `cp=4`, `thalach=138`, `oldpeak=2.3`, `ca=0`, `thal=6` | Borderline FP; asymptomatic chest pain (`cp=4`), elevated `oldpeak=2.3`, fixed defect (`thal=6`) |
| `0` | `1` (FP) | `0.5872` | `age=69`, `sex=1`, `cp=1`, `thalach=131`, `oldpeak=0.1`, `ca=1`, `thal=3` | Borderline FP; older age (`69`) and `ca=1` despite `thal=3` (normal) and low `oldpeak` |
| `0` | `1` (FP) | `0.6800` | `age=59`, `sex=1`, `cp=4`, `thalach=161`, `oldpeak=0.5`, `ca=0`, `thal=7` | Asymptomatic chest pain (`cp=4`) and reversible defect (`thal=7`) pushed score above cutoff |
| `0` | `1` (FP) | `0.9063` | `age=62`, `sex=1`, `cp=3`, `thalach=146`, `oldpeak=1.8`, `ca=3`, `thal=7` | High-confidence FP driven by `ca=3`, `thal=7`, and `oldpeak=1.8` |
| `1` | `0` (FN) | `0.3287` | `age=60`, `sex=1`, `cp=3`, `thalach=155`, `oldpeak=3.0`, `ca=0`, `thal=3` | Normal `thal=3`, `ca=0`, and non-anginal pain (`cp=3`) outweighed high `oldpeak=3.0` |

**Error takeaways:** Three of the five false positives sit in the `0.576`–`0.587` borderline band just above the `0.5` cutoff, and `thal=7` (reversible defect) plus `cp=4` (asymptomatic) appear frequently in false positives, consistent with the top global SHAP features.

---

## 6. Output Visuals & UI Verification

### Generated Model & SHAP Plots (`reports/`)

| Confusion Matrix (Random Forest) | Held-Out ROC Curves |
|---|---|
| ![Random Forest held-out test confusion matrix](reports/confusion_matrix.png) | ![Held-out test ROC curves](reports/roc_curve.png) |

| Global SHAP Feature Contributions (Training Set) | Local SHAP Waterfall Example (Default Input) |
|---|---|
| ![Global SHAP feature contribution](reports/shap_global.png) | ![Local SHAP waterfall example](reports/shap_waterfall_example.png) |

### Streamlit UI Verification (`app.py` / `http://localhost:8501`)

*Note: Automated Chrome DevTools screenshot capture was unavailable in this environment because Chrome remote debugging (`DevToolsActivePort`) was not active; UI behavior was verified directly via Streamlit's `AppTest` harness against `app.py` and `validate_inputs()` while `streamlit run app.py` served `http://localhost:8501`.*

- **Normal input (training median/mode defaults):**
  - **Displayed metric:** `Model score` = `20.2%` (below the fixed `0.5` cutoff for the dataset label)
  - **Displayed explanation:** `Model explanation: Thalassemia test result: Normal pushed the model score down; Major vessels coloured by fluoroscopy pushed the model score down; Thalassemia test result: Reversible defect pushed the model score down.`
  - **Waterfall match:** `E[f(X)] = 0.463` plus feature contributions sums to `f(x) = 0.202` (`reports/shap_waterfall_example.png`).
- **Invalid input (`age = -1`):**
  - **UI widget layer (`app.py`):** `st.number_input` enforces `min_value=18.0, max_value=100.0` for Age, blocking `-1.0` from being accepted by the widget.
  - **Validation layer (`src/predict.py:validate_inputs`):** Passing `age=-1.0` returns `"Age must be between 18 and 100."` without clamping or scoring.

---

## 7. Test Cases & Test Results

Executed `pytest -q` (and `pytest -v`) after the final code/test update: **`5 passed`** (`3` SHAP colormap `PendingDeprecationWarning` notices from `shap/plots/colors/_colors.py`).

| Test Case | File | What It Verifies | Status |
|---|---|---|---|
| `test_data_schema_and_target` | [`tests/test_data.py`](tests/test_data.py) | Asserts `(303, 13)` feature shape, exact `FEATURES` order, binary `{0, 1}` target, `target` excluded from `X`, and exact missing counts (`ca=4`, `thal=2`) | PASSED |
| `test_split_is_stratified_and_reproducible` | [`tests/test_data.py`](tests/test_data.py) | Asserts deterministic `242 / 61` split across repeated calls with `random_state=42` | PASSED |
| `test_validate_rejects_invalid_codes_and_bounds` | [`tests/test_predict.py`](tests/test_predict.py) | Confirms `validate_inputs()` rejects out-of-bounds `age=-1.0` and invalid category `cp=9.0` with human-readable errors | PASSED |
| `test_score_is_finite_probability_and_explanation_is_additive` | [`tests/test_predict.py`](tests/test_predict.py) | Verifies finite score in `[0.0, 1.0]`, feature-count alignment, and SHAP additivity: `base_value + sum(shap_values) ≈ model_score` within `1e-4` | PASSED |
| `test_app_runs_and_valid_form_submission_shows_model_score` | [`tests/test_app.py`](tests/test_app.py) | Runs `app.py` via `AppTest`, clicks `"Generate model score and explanation"`, asserts zero exceptions and a `Model score` metric ending in `%` | PASSED |

---

## 8. Key Takeaways, Limitations, Safety & Next Steps

### Key Takeaways

- **Simpler linear models remain competitive on small tabular clinical data:** Logistic Regression slightly outperformed Random Forest in 5-fold CV ROC-AUC (`0.907` vs. `0.894`), reinforcing the importance of benchmarking a strong linear baseline before choosing tree ensembles.
- **Additivity checks catch SHAP API pitfalls early:** Binary `TreeExplainer` outputs can be 2-D, 3-D, or list-wrapped depending on SHAP/sklearn versions; enforcing `base_value + sum(shap_values) ≈ model_score` in automated tests guarantees the positive class (`1`) is explained consistently.
- **Strict schema & pipeline encapsulation prevents silent drift:** Centralizing bounds/codes in `src/schema.py`, keeping imputation/encoding inside `Pipeline`, and checking `sklearn` version metadata at load time prevent silent inference bugs.

### Limitations & Safety

- **Historical, single-site, small sample:** 303 Cleveland records collected in the late 1980s, with only 61 held-out test rows; results have wide confidence intervals and do not generalize automatically to modern clinical practice or specific populations (including Indian patients).
- **Not calibrated clinical risk:** Model scores are uncalibrated dataset-label scores, not clinical risk probabilities, diagnoses, or screening recommendations.
- **Explanations are not causal:** SHAP attributes how the fitted Random Forest reacts to inputs; it does not identify physiological causes or treatment targets.
- **Privacy & repository hygiene:** Use only public or authorized data; never commit patient-identifiable data, secrets, virtual environments, or `.joblib` binaries (`artifacts/*.joblib` is gitignored).

### Next Steps

- **External & temporal validation:** Evaluate on independent, contemporary cohorts (beyond the 1980s Cleveland sample) before drawing any population conclusions.
- **Calibration assessment:** Measure calibration curves / Brier score (and apply isotonic or Platt scaling if calibrated probabilities are ever required for research).
- **Decision-analytic & subgroup evaluation:** Audit error rates across age and sex subgroups on larger datasets rather than relying on aggregate 61-row test metrics.

---

## 9. Cited Papers, Documentation & Books

- **Dataset:** Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (listed under CC BY 4.0).
- **SHAP:** Lundberg, S. M., & Lee, S.-I. (2017). *A Unified Approach to Interpreting Model Predictions*. Advances in Neural Information Processing Systems (NeurIPS). SHAP documentation: https://shap.readthedocs.io/
- **Random Forests:** Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
- **scikit-learn:** Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research. Official documentation: https://scikit-learn.org/stable/
- **Interpretable ML reference:** Molnar, C. *Interpretable Machine Learning: A Guide for Making Black Box Models Explainable*. https://christophm.github.io/interpretable-ml-book/
- **Statistical learning reference:** Hastie, T., Tibshirani, R., & Friedman, J. *The Elements of Statistical Learning*.
- **Application & testing docs:** Streamlit (`https://docs.streamlit.io/`), pandas (`https://pandas.pydata.org/docs/`), and pytest (`https://docs.pytest.org/`).
