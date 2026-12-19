# Dataset setup

This project uses the **Cleveland** subset from the UCI Heart Disease dataset.

- Official dataset page: https://archive.ics.uci.edu/dataset/45/heart+disease
- Required file: `processed.cleveland.data`
- Expected file location: `data/raw/processed.cleveland.data`
- Expected source shape: 303 rows × 14 columns (13 features plus target)
- Target conversion: original target `0` → `0`; original target values `1`–`4` → `1`
- Missing values are marked with `?` in the source file and are imputed inside each training pipeline.
- License shown by UCI: Creative Commons Attribution 4.0 International (CC BY 4.0). Credit the original UCI dataset creators when redistributing the data.

## Download once (Windows PowerShell)

Run this from the project root. The model does **not** download data automatically at runtime.

```powershell
New-Item -ItemType Directory -Force -Path "data/raw" | Out-Null
Invoke-WebRequest `
  -Uri "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data" `
  -OutFile "data/raw/processed.cleveland.data"
```

If the legacy download URL is unavailable, use the download link on the official UCI dataset page above and save the Cleveland processed file under the exact filename shown here.

The training script validates the row count, column count, duplicate rows, missing-value counts, category codes, and binary target counts. If any locked check fails, it stops so the source file can be inspected rather than silently changing the specification.
