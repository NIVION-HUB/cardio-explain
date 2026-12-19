"""Single source of truth for the Cleveland Heart Disease demo schema."""

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]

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

SCHEMA_VERSION = "1.0"


def display_feature_name(transformed_name: str) -> str:
    """Convert ColumnTransformer output names into readable chart labels."""
    prefix, _, raw_name = transformed_name.partition("__")
    if prefix == "num":
        return NUMERIC.get(raw_name, (raw_name,))[0]
    if prefix == "bin":
        return BINARY_OR_COUNT.get(raw_name, (raw_name,))[0]
    if prefix == "cat":
        feature, _, code_text = raw_name.rpartition("_")
        try:
            code = float(code_text)
            code_map = ONE_HOT[feature][1]
            label = ONE_HOT[feature][0]
            category = code_map.get(int(code), code_map.get(code, str(code)))
            return f"{label}: {category}"
        except (KeyError, ValueError):
            return raw_name
    return raw_name
