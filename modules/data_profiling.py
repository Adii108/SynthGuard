"""
Module 1: Dataset Upload and Profiling.

Accepts a CSV file, validates it, and computes a statistical profile
including column types, missing values, descriptive statistics, and
automatic numerical / categorical column detection.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple


def validate_csv(file_or_path) -> Tuple[bool, pd.DataFrame, List[str], List[str]]:
    """
    Parse and validate a CSV file or buffer.

    Returns:
        (is_valid, dataframe, errors, warnings)
    """
    errors: List[str] = []
    warnings: List[str] = []
    df = pd.DataFrame()

    # --- parse the file ---
    try:
        if hasattr(file_or_path, "read"):
            # Streamlit UploadedFile or BytesIO
            content = file_or_path.read()
            if isinstance(content, bytes):
                content = content.decode("utf-8", errors="replace")
            import io
            df = pd.read_csv(io.StringIO(content))
        else:
            df = pd.read_csv(file_or_path)
    except Exception as e:
        errors.append(f"Failed to parse CSV: {e}")
        return False, df, errors, warnings

    # --- basic checks ---
    if df.empty:
        errors.append("Dataset is empty (0 rows or 0 columns).")
        return False, df, errors, warnings

    rows, cols = df.shape
    if rows < 10:
        errors.append(f"Only {rows} rows found. At least 10 are required.")
    if cols < 2:
        errors.append(f"Only {cols} column(s) found. At least 2 are required.")

    # completely-null columns
    all_null = [c for c in df.columns if df[c].isnull().all()]
    if all_null:
        errors.append(f"All-null column(s): {', '.join(all_null)}")

    # high missing columns (warning only)
    high_missing = [c for c in df.columns if 0 < df[c].isnull().mean() < 1 and df[c].isnull().mean() > 0.8]
    if high_missing:
        warnings.append(f"Column(s) with >80% missing: {', '.join(high_missing)}")

    # constant columns
    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant:
        warnings.append(f"Constant column(s): {', '.join(constant)}")

    is_valid = len(errors) == 0
    return is_valid, df, errors, warnings


def identify_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Automatically classify columns as numerical or categorical.

    Returns:
        (numerical_columns, categorical_columns)
    """
    numerical = []
    categorical = []

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            numerical.append(col)
        else:
            categorical.append(col)

    return numerical, categorical


def compute_profile(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute a comprehensive profile of the dataset.

    Returns a dictionary containing:
        - basic_info: row/column counts, memory usage
        - columns: per-column statistics
        - numerical_columns / categorical_columns: auto-detected lists
        - missing_summary: overall missing data info
        - descriptive_stats: output of df.describe()
    """
    num_cols, cat_cols = identify_column_types(df)
    rows, cols = df.shape
    total_missing = int(df.isnull().sum().sum())
    total_cells = rows * cols

    # Per-column info
    column_info = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isnull().sum())
        missing_pct = round((missing_count / rows) * 100, 2) if rows > 0 else 0
        unique_count = int(series.nunique(dropna=True))
        is_numeric = col in num_cols

        info = {
            "name": col,
            "dtype": str(series.dtype),
            "type": "Numerical" if is_numeric else "Categorical",
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "unique_count": unique_count,
        }

        if is_numeric:
            valid = series.dropna()
            if len(valid) > 0:
                info["mean"] = round(float(valid.mean()), 3)
                info["std"] = round(float(valid.std()), 3)
                info["min"] = round(float(valid.min()), 3)
                info["median"] = round(float(valid.median()), 3)
                info["max"] = round(float(valid.max()), 3)
        else:
            valid = series.dropna().astype(str)
            if len(valid) > 0:
                top_values = valid.value_counts().head(5).to_dict()
                info["top_values"] = {str(k): int(v) for k, v in top_values.items()}
                info["mode"] = str(valid.mode().iloc[0]) if len(valid.mode()) > 0 else "N/A"

        column_info.append(info)

    # Descriptive statistics for numerical columns
    desc_stats = {}
    if num_cols:
        desc_df = df[num_cols].describe().round(3)
        desc_stats = desc_df.to_dict()

    profile = {
        "basic_info": {
            "rows": rows,
            "columns": cols,
            "memory_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
            "duplicate_rows": int(df.duplicated().sum()),
        },
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "column_info": column_info,
        "missing_summary": {
            "total_missing": total_missing,
            "total_cells": total_cells,
            "missing_pct": round((total_missing / total_cells) * 100, 2) if total_cells > 0 else 0,
        },
        "descriptive_stats": desc_stats,
    }

    return profile
