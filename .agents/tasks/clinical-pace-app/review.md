# Code Review — PACE Clinical Analysis Streamlit App

## Checklist Results

| # | Item | Result |
|---|------|--------|
| 1 | All required files exist | ✅ Pass |
| 2 | No Python syntax errors | ✅ Pass |
| 3 | All imports reference existing modules or requirements.txt | ⚠️ See finding F1 |
| 4 | Session state keys initialized in app.py and used consistently | ✅ Pass |
| 5 | All 4 PACE pages use `st.rerun()` not `st.experimental_rerun()` | ✅ Pass |
| 6 | File loader handles CSV, xlsx, xls, txt, PDF | ✅ Pass |
| 7 | models.py implements all 4 models with RandomizedSearchCV | ❌ See finding F2 |
| 8 | Elbow method implemented and shown in Paso 3 (and 4) | ✅ Pass |
| 9 | Download buttons in Paso 4 for .pkl and .html | ✅ Pass |
| 10 | Clinical disclaimer shown in app.py | ✅ Pass |

---

## Findings

### F1 — `scipy` absent from `requirements.txt` (non-blocking degradation)

**File:** `utils/visualizations.py` → `plot_distribution`, lines 27–37  
**File:** `requirements.txt`

`plot_distribution` imports `scipy.stats.gaussian_kde` inside a try/except. `scipy` is not listed in `requirements.txt`. A fresh installation using only the requirements file will silently skip the KDE overlay on every numeric histogram. The chart still renders without the KDE line; the try/except swallows the ImportError. This is a visual degradation, not a crash or data correctness failure. Not a release blocker, but the dependency should be declared.

**Correction:** Add `scipy>=1.10.0` to `requirements.txt`.

---

### F2 — `use_label_encoder=False` causes XGBoost to fail on the required `xgboost>=2.0.0` install **(BLOCKER)**

**File:** `utils/models.py`, line 126–127  
**File:** `requirements.txt`, line 5 (`xgboost>=2.0.0`)

```python
XGBClassifier(random_state=42, eval_metric="logloss",
              use_label_encoder=False, verbosity=0),
```

XGBoost removed the `use_label_encoder` parameter in version 2.0. Passing it raises:

```
TypeError: __init__() got an unexpected keyword argument 'use_label_encoder'
```

This exception is caught by the `except Exception as exc` block inside `train_all_models` (models.py ~line 155), which records `{"model": None, ..., "error": str(exc)}` for the XGBoost entry. The model is then skipped when determining the best model and excluded from the comparison table.

**User-visible consequence:** XGBoost is never trained when `xgboost>=2.0.0` is installed (which is every installation from the provided `requirements.txt`). The task explicitly requires XGBoost as one of the four required models.

**Correction:** Remove `use_label_encoder=False` from the `XGBClassifier` constructor in `utils/models.py` line 127. The parameter has been a no-op / deprecated since XGBoost 1.6 and was removed in 2.0.

```python
# Before
XGBClassifier(random_state=42, eval_metric="logloss",
              use_label_encoder=False, verbosity=0),

# After
XGBClassifier(random_state=42, eval_metric="logloss", verbosity=0),
```

---

## Non-blocking observations (out of scope for verdict)

- `run_preprocessing` is decorated with `@st.cache_data` in `3_Construir.py` (line 93) but is never called; `preprocess_for_modeling` is called directly on line 101. The cache decorator is dead code and preprocessing re-runs on every interaction. Performance issue only.
- `README.md` appears to have been saved with incorrect encoding (non-UTF-8), rendering accented Spanish characters as mojibake (e.g. `AnÃ¡lisis` instead of `Análisis`). Does not affect runtime.
