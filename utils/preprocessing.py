"""
Utility functions for data preprocessing.

Handles missing value imputation and type coercion for
the generation and evaluation pipelines.
"""
import pandas as pd
import numpy as np
from typing import List, Tuple


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values in a DataFrame without modifying the original.

    - Numerical columns: filled with median
    - Categorical columns: filled with mode
    """
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode = df[col].mode()
                fill_val = mode.iloc[0] if len(mode) > 0 else "unknown"
                df[col] = df[col].fillna(fill_val)
    return df


def safe_numeric_convert(series: pd.Series) -> pd.Series:
    """Try to convert a series to numeric, returning original if it fails."""
    try:
        return pd.to_numeric(series, errors="coerce")
    except Exception:
        return series
