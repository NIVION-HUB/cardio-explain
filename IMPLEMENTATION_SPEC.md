# Explainable Heart-Disease Model Demo (XAI) — Build Spec v2

**Type:** Educational prototype. **Stack:** Python 3.11/3.12, pandas, numpy, scikit-learn, shap, matplotlib, streamlit, joblib, pytest. Nothing else.

> **Medical notice (show in app + README):** Not a medical device. Output is a *model score* for a public-dataset label, not a diagnosis or clinical risk. A low score never means "safe". Seek a clinician for any symptoms.

---

## 0. Rules for any AI model building this (read first)

1. Treat section 1 ("Locked decisions") and section 3 (`schema.py`) as fixed. Do not change or "improve" them.
2. Add no libraries, no database, no Docker, no LLM, no neural nets.
3. Build **one stage at a time** (section 8). Run the stage's check command. If it fails, fix it before continuing.
4. **Never invent** metrics, library versions, URLs, or dataset statistics. Every number shown to users comes from `reports/metrics.json` or `artifacts/model_metadata.json`, written by code.
5. If unsure about a library call, inspect it (`python -c "import shap; help(shap.TreeExplainer)"`) instead of guessing.
6. Output complete files (no `...`, no diffs). Do not edit a test's assertion to make it pass; stop and report instead.
7. Every module imports feature lists/labels/bounds from `src/schema.py`. Never retype them elsewhere.

---

## 1. Locked decisions

| Topic | Decision |
|---|---|
| Data | UCI Heart Disease, **Cleveland** file `processed.cleveland.data` (page: https://archive.ics.uci.edu/dataset/45/heart+disease). Saved locally in `data/raw/`; never auto-downloaded at runtime. |
| Target | `target > 0 → 1`, else `0`. |
| Split | 80/20 stratified, `random_state=42` (≈242 train / 61 test). |
| Model comparison | 5-fold `StratifiedKFold(shuffle=True, random_state=42)` on train only. Primary metric: mean ROC-AUC. |
| Models | Logistic Regression (baseline) and Random Forest. **No hyperparameter search in v1.** |
| RF params | `n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1`. No `class_weight` (classes are near-balanced). |
| Served + explained model | **Random Forest** (explanation-first project). If LR beats RF by >0.02 CV ROC-AUC, the README must state that openly. |
| Threshold | 0.5, fixed. No tuning, no use of test set for choices. |
| Wording | Call the output **"model score"**, never "probability" or "risk" (calibration is not assessed). |
| SHAP | `TreeExplainer`, positive class only, local waterfall + one pre-rendered global bar plot. |
| Test set | Used once, for final metrics, with bootstrap 95% CIs (1000 resamples, seed 42). |

---

## 2. Project structure

```text
heart-disease-xai/
├── data/raw/processed.cleveland.data
├── data/README.md          # source URL, download date, SHA-256 of file, license note (verify on UCI page)
├── src/
│   ├── __init__.py
│   ├── schema.py           # single source of truth (section 3)
│   ├── data.py             # load + validate + split
│   ├── train.py            # pipeline, CV, test eval, save artifacts/reports
│   ├── explain.py          # SHAP helpers
│   └── predict.py          # load bundle, validate input, score, explain (used by app AND tests)
├── tests/ test_data.py  test_predict.py  test_app.py
├── app.py                  # thin UI only; no ML logic
├── artifacts/              # generated: heart_model.joblib, model_metadata.json
├── reports/                # generated: metrics.json, confusion_matrix.png, roc_curve.png, shap_global.png
├── requirements.txt  README.md  .gitignore   # ignore .venv/, __pycache__/, artifacts/*.joblib
```

Run everything from the project root.

---

## 3. `src/schema.py` (write exactly this, then only add display helpers)

Codes/labels follow UCI documentation; verify once against the dataset page.

```python
COLUMNS = ["age","sex","cp","trestbps","chol","fbs","restecg",
           "thalach","exang","oldpeak","slope","ca","thal","target"]

# name: (label, ui_min, ui_max, unit)   defaults = training medians, stored in metadata
NUMERIC = {
    "age":      ("Age", 18, 100, "years"),
    "trestbps": ("Resting blood pressure", 80, 220, "mm Hg"),
    "chol":     ("Serum cholesterol", 100, 600, "mg/dl"),
    "thalach":  ("Maximum heart rate achieved", 60, 220, "bpm"),
    "oldpeak":  ("ST depression (exercise vs rest)", 0.0, 7.0, ""),
}

# name: (label, {code: text})   defaults = training mode, stored in metadata
BINARY_OR_COUNT = {            # kept as single numeric columns (not one-hot)
    "sex":   ("Sex (dataset code)", {0: "Female", 1: "Male"}),
    "fbs":   ("Fasting blood sugar > 120 mg/dl", {0: "No", 1: "Yes"}),
    "exang": ("Exercise-induced angina", {0: "No", 1: "Yes"}),
    "ca":    ("Major vessels coloured by fluoroscopy", {0: "0", 1: "1", 2: "2", 3: "3"}),
}
ONE_HOT = {                    # nominal categories (one-hot, explicit categories)
    "cp":      ("Chest-pain type", {1: "Typical angina", 2: "Atypical angina",
                                    3: "Non-anginal pain", 4: "Asymptomatic"}),
    "restecg": ("Resting ECG", {0: "Normal", 1: "ST-T abnormality",
                                2: "Left ventricular hypertrophy"}),
    "slope":   ("Peak-exercise ST slope", {1: "Upsloping", 2: "Flat", 3: "Downsloping"}),
    "thal":    ("Thalassemia test result", {3: "Normal", 6: "Fixed defect",
                                            7: "Reversible defect"}),
}
FEATURES = list(NUMERIC) + list(BINARY_OR_COUNT) + list(ONE_HOT)   # 13, fixed order
```

---

## 4. Data and pipeline

**`data.py`**
- `pd.read_csv(path, header=None, names=COLUMNS, na_values="?")`; cast all columns to `float`; target → binary; return `X[FEATURES], y`.
- Cast to float everywhere (training, app input) so category codes always match (`1.0` vs `1`).
- Assert on load: shape `(303, 14)`; no duplicate rows; every categorical value is in its schema codes (or NaN). Expected per UCI docs: 4 missing in `ca`, 2 in `thal`, 139 positives / 164 negatives. **If an assertion fails, stop and inspect the file; do not edit the assertion.**

**Pipeline (one `Pipeline` per model; split first, fit only on train)**

| Columns | Steps |
|---|---|
| `NUMERIC` | median impute (+ `StandardScaler` for LR only) |
| `BINARY_OR_COUNT` | most-frequent impute, no encoding |
| `ONE_HOT` | most-frequent impute → `OneHotEncoder(categories=[schema codes as floats], sparse_output=False, handle_unknown="error")` |

Use `ColumnTransformer(..., sparse_threshold=0)` so SHAP gets a dense array. Preprocessing + classifier live in one pipeline.

---

## 5. Training (`python -m src.train`)

1. Load, split, run 5-fold CV for both models (accuracy, precision, recall, specificity via `recall_score(pos_label=0)`, F1, ROC-AUC; report mean ± std).
2. Fit both on full train; evaluate once on test with bootstrap 95% CIs. Report test positive/negative counts.
3. Save: `heart_model.joblib` (full RF pipeline), `model_metadata.json`, `metrics.json`, confusion matrix, ROC curve, and `shap_global.png` (mean |SHAP| bar plot on the training set).
4. `model_metadata.json` must contain: schema version, source URL, file SHA-256, target mapping, seed, RF params, threshold, class counts, training min/max/median/mode per feature, `trained_at`, and versions of python, sklearn, shap, pandas, numpy.

Load joblib files only from this project (untrusted pickles can run code).

---

## 6. Explainability (`explain.py`, `predict.py`)

- `predict.py` exposes: `load_bundle()`, `validate_inputs(dict) -> list[str]`, `score(df)`, `explain_one(df)`, `top_drivers(exp, k=3)`, `out_of_range(inputs, metadata) -> list[str]`.
- `load_bundle()` compares installed sklearn version with metadata; on mismatch raise a clear "retrain the model" error.
- Explain flow: `Xt = pipeline[:-1].transform(df)` → `shap.TreeExplainer(pipeline[-1])` → `exp = explainer(Xt)`. For a binary RF the result may be 3-D `(rows, features, classes)`; if `exp.values.ndim == 3`, take class index 1 (`exp[:, :, 1]`). Do not assume the shape; check it.
- Feature names come from `preprocessor.get_feature_names_out()`, converted to readable names (e.g. `cat__cp_1.0` → "Chest pain: Typical angina") via schema.
- **Correctness check (also a test):** `base_value + sum(shap_values) ≈ model score` (tolerance 1e-4). This catches wrong-class and wrong-shape bugs.
- `top_drivers` builds a plain sentence from the 3 largest |SHAP| values using a fixed template (no LLM). Say "pushed the score up/down", never "caused".
- Build the explainer once per process (`st.cache_resource` in the app).

---

## 7. App (`app.py`, thin UI)

- Banner with the medical notice at the top; repeat it next to the result.
- Two tabs: **Predict** and **About** (dataset, `metrics.json` table, `shap_global.png`, what SHAP means, limitations).
- **Predict tab:** a single `st.form`. Widgets are generated by looping over `schema.py` (number inputs with bounds/units; selectboxes showing labels, never raw codes). Defaults are training medians/modes from metadata. All fields required. Submit → `validate_inputs` → show:
  1. "Model score: X%" with text "above/below the model's 0.5 cutoff for the dataset label" (neutral colours, no traffic-light risk bands).
  2. The `top_drivers` sentence.
  3. SHAP waterfall (`max_display=8`).
  4. Warnings from `out_of_range` ("value outside the training data range; the model may be unreliable"). Never silently clamp.
- Missing model file or version mismatch → clear message: "Run `python -m src.train` first."
- Forbidden wording: "you have heart disease", "you are safe", "healthy", "will have a heart attack".

---

## 8. Build stages and check commands

| # | Build | Done when |
|---|---|---|
| 1 | venv, `requirements.txt` (unpinned names above), folders, data file, `data/README.md` | `python -c "import sklearn, shap, streamlit, pandas"` runs |
| 2 | `schema.py`, `data.py`, `test_data.py` | `pytest tests/test_data.py -q` passes |
| 3 | `train.py` | `python -m src.train` writes all artifacts and reports; prints CV table |
| 4 | `explain.py`, `predict.py`, `test_predict.py` | `pytest tests/test_predict.py -q` passes (incl. SHAP additivity) |
| 5 | `app.py`, `test_app.py` | `pytest tests/test_app.py -q` passes; `streamlit run app.py` opens at the printed local URL |
| 6 | Pin versions, finish README | `pip freeze > requirements-lock.txt`; README numbers copied from `metrics.json` only |

**Environment (pick your OS):**
Windows: `py -3.11 -m venv .venv` → `.\.venv\Scripts\Activate.ps1` (if blocked, call `.\.venv\Scripts\python.exe` directly).
macOS/Linux: `python3 -m venv .venv` → `source .venv/bin/activate`.
Then `python -m pip install --upgrade pip` and `pip install -r requirements.txt`.

---

## 9. Tests (keep small)

- **test_data:** shape/columns, target ∈ {0,1}, codes valid, no `target` in features, missing values handled by pipeline, `X` and `y` lengths match.
- **test_predict:** model saves/loads; one score per row; scores finite and in [0,1]; invalid input (e.g. `cp=9`, `age=-1`) returns errors; SHAP additivity holds; explanation has one value per transformed feature.
- **test_app:** use `streamlit.testing.v1.AppTest`: app runs without exception, valid submit shows a score, invalid value is rejected, missing model shows the error message.

---

## 10. README minimum

Title and purpose; medical notice; dataset source/license note; feature table (from schema); target mapping; install/train/run commands; metrics table (from `metrics.json`, with split + CV method + CIs); one SHAP example; limitations (single-site, 303 rows, 1980s data, not validated for any specific population including Indian patients, model score ≠ calibrated risk, SHAP explains the model, not causes); project structure; credits.

## 11. Acceptance checklist

- [ ] Dataset source, hash, and target mapping documented
- [ ] All preprocessing inside the pipeline; test set untouched until final evaluation
- [ ] LR baseline and RF compared by CV; results reported honestly
- [ ] Metrics include recall, specificity, precision, F1, ROC-AUC, CIs, test class counts
- [ ] SHAP additivity test passes (correct class)
- [ ] App validates inputs, warns on out-of-range, shows disclaimers
- [ ] `pytest -q` passes; app runs locally
- [ ] No secrets or real patient data in Git

## 12. Out of scope for v1

XGBoost, calibration study, subgroup analysis, other datasets, deployment, monitoring, any LLM-generated explanation or medical advice.
