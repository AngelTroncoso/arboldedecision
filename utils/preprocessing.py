"""
utils/preprocessing.py
Data preprocessing and feature engineering utilities for the PACE clinical app.
"""

import re
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------

def get_data_quality_summary(df: pd.DataFrame) -> dict:
    """
    Compute basic data quality metrics for a DataFrame.

    Returns
    -------
    dict with keys:
        missing_per_column : dict  {col_name: missing_count}
        pct_complete       : float  percentage of non-missing cells
        duplicate_rows     : int
        total_rows         : int
        total_cols         : int
    """
    total_cells = df.shape[0] * df.shape[1]
    missing_per_column = df.isnull().sum().to_dict()
    total_missing = sum(missing_per_column.values())
    pct_complete = round(100.0 * (1 - total_missing / total_cells), 2) if total_cells else 100.0

    return {
        "missing_per_column": missing_per_column,
        "pct_complete": pct_complete,
        "duplicate_rows": int(df.duplicated().sum()),
        "total_rows": int(df.shape[0]),
        "total_cols": int(df.shape[1]),
    }


# ---------------------------------------------------------------------------
# Problem-type detection
# ---------------------------------------------------------------------------

def auto_detect_problem_type(series: pd.Series) -> str:
    """
    Heuristically determine whether a target column represents a
    classification or regression problem.

    Returns 'classification' or 'regression'.
    """
    if series.dtype == object or series.dtype.name == "bool" or series.dtype.name == "category":
        return "classification"
    n_unique = series.nunique()
    if n_unique <= 10:
        return "classification"
    return "regression"


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------

def preprocess_for_modeling(df: pd.DataFrame, target_col: str, feature_cols: list):
    """
    Build and fit a preprocessing pipeline for the given DataFrame.

    Steps
    -----
    - Numeric columns: median imputation → StandardScaler
    - Categorical columns: most_frequent imputation → OrdinalEncoder

    Returns
    -------
    X_transformed : np.ndarray
    y             : pd.Series
    preprocessor  : fitted sklearn Pipeline
    """
    X = df[feature_cols].copy()
    y = df[target_col].copy()

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    full_pipeline = Pipeline([("preprocessor", preprocessor)])
    X_transformed = full_pipeline.fit_transform(X)

    return X_transformed, y, full_pipeline


# ---------------------------------------------------------------------------
# Clinical column detection
# ---------------------------------------------------------------------------

_LAB_PATTERNS = [
    r"gluco", r"hemoglo", r"hematocr", r"plaqueta", r"leucocit",
    r"creatinin", r"urea", r"albumin", r"bilirrub", r"colesterol",
    r"triglicer", r"insulina", r"hba1c", r"ferritin", r"sodio",
    r"potasio", r"calcio", r"fosfat", r"magnesio", r"chlor",
    r"wbc", r"rbc", r"hgb", r"hct", r"plt", r"mcv", r"mch",
    r"glucose", r"hemoglobin", r"creatinine", r"cholesterol",
    r"triglyceride", r"albumin", r"bilirubin", r"sodium", r"potassium",
    r"calcium", r"iron", r"ferritin",
]

_VITAL_PATTERNS = [
    r"presion", r"tension", r"sistol", r"diastol", r"frecuencia",
    r"cardiaca", r"pulso", r"temperatura", r"peso", r"talla", r"altura",
    r"imc", r"bmi", r"satur", r"oxigeno", r"respirat",
    r"blood.?pressure", r"heart.?rate", r"temperature", r"weight",
    r"height", r"bmi", r"spo2", r"oxygen", r"respiratory",
    r"bp_sys", r"bp_dia", r"hr", r"sbp", r"dbp",
]

_ICD_PATTERNS = [
    r"^icd", r"cie", r"diagnos", r"codigo_dx", r"dx_code",
    r"diagnosis_code", r"icd10", r"icd9",
]


def _matches_any(col_name: str, patterns: list) -> bool:
    col_lower = col_name.lower()
    return any(re.search(p, col_lower) for p in patterns)


def detect_clinical_columns(df: pd.DataFrame) -> dict:
    """
    Heuristically identify columns that look like clinical entities.

    Returns
    -------
    dict with keys:
        lab_values     : list of column names
        vital_signs    : list of column names
        diagnosis_codes: list of column names
    """
    lab_values = []
    vital_signs = []
    diagnosis_codes = []

    for col in df.columns:
        if _matches_any(col, _ICD_PATTERNS):
            diagnosis_codes.append(col)
        elif _matches_any(col, _VITAL_PATTERNS):
            vital_signs.append(col)
        elif _matches_any(col, _LAB_PATTERNS):
            lab_values.append(col)

    return {
        "lab_values": lab_values,
        "vital_signs": vital_signs,
        "diagnosis_codes": diagnosis_codes,
    }
