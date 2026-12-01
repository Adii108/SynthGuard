"""
Module 6: Machine Learning Utility Evaluation (TSTR).

Implements Train on Synthetic, Test on Real (TSTR) alongside a
Train on Real, Test on Real (TRTR) baseline to measure how useful
the synthetic data is for downstream ML tasks.

Automatically detects classification vs regression based on the target.
Uses scikit-learn RandomForest models.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer


def _detect_task_type(series: pd.Series) -> str:
    """Determine if the target is classification or regression."""
    s = series.dropna()
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
        return "regression"
    return "classification"


def _prepare_features(
    df: pd.DataFrame,
    feature_cols: list,
    num_cols: list,
    cat_cols: list,
) -> pd.DataFrame:
    """Clean features for ML training."""
    out = pd.DataFrame(index=df.index)
    for c in num_cols:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    for c in cat_cols:
        out[c] = df[c].astype(str).fillna("missing")
    return out


def evaluate_ml_utility(
    df_real: pd.DataFrame,
    df_synth: pd.DataFrame,
    target_column: Optional[str] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Run TSTR and TRTR evaluations.

    Returns metrics for both paradigms plus a utility retention score.
    """
    # --- Identify target column ---
    if target_column and target_column in df_real.columns and target_column in df_synth.columns:
        target = target_column
    else:
        # Look for common target names
        candidates = ["target", "label", "churn", "attrition", "class", "outcome", "y"]
        found = [c for c in df_real.columns if c.lower() in candidates]
        target = found[0] if found else df_real.columns[-1]

    task_type = _detect_task_type(df_real[target])
    feature_cols = [c for c in df_real.columns if c != target and c in df_synth.columns]

    if not feature_cols:
        raise ValueError(f"No feature columns found for target '{target}'.")

    cat_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df_real[c]) or df_real[c].nunique() <= 5]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    # --- Split real data ---
    real_train, real_test = train_test_split(
        df_real, test_size=0.5, random_state=random_state
    )
    synth_train = df_synth.copy()

    # --- Prepare features ---
    X_real_train = _prepare_features(real_train, feature_cols, num_cols, cat_cols)
    X_real_test = _prepare_features(real_test, feature_cols, num_cols, cat_cols)
    X_synth_train = _prepare_features(synth_train, feature_cols, num_cols, cat_cols)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )

    combined = pd.concat([X_real_train, X_synth_train], axis=0)
    preprocessor.fit(combined)

    X_rt = preprocessor.transform(X_real_train)
    X_re = preprocessor.transform(X_real_test)
    X_st = preprocessor.transform(X_synth_train)

    if task_type == "classification":
        # Map labels to integers
        classes = sorted(df_real[target].dropna().astype(str).unique())
        label_map = {c: i for i, c in enumerate(classes)}

        y_rt = real_train[target].astype(str).map(lambda x: label_map.get(x, 0)).values
        y_re = real_test[target].astype(str).map(lambda x: label_map.get(x, 0)).values
        y_st = synth_train[target].astype(str).map(lambda x: label_map.get(x, 0)).values

        # Train on Synthetic, Test on Real
        model_tstr = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state)
        model_tstr.fit(X_st, y_st)
        pred_tstr = model_tstr.predict(X_re)

        # Train on Real, Test on Real (baseline)
        model_trtr = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=random_state)
        model_trtr.fit(X_rt, y_rt)
        pred_trtr = model_trtr.predict(X_re)

        avg = "binary" if len(classes) == 2 else "weighted"

        tstr = {
            "accuracy": round(float(accuracy_score(y_re, pred_tstr)), 4),
            "precision": round(float(precision_score(y_re, pred_tstr, average=avg, zero_division=0)), 4),
            "recall": round(float(recall_score(y_re, pred_tstr, average=avg, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_re, pred_tstr, average=avg, zero_division=0)), 4),
        }
        trtr = {
            "accuracy": round(float(accuracy_score(y_re, pred_trtr)), 4),
            "precision": round(float(precision_score(y_re, pred_trtr, average=avg, zero_division=0)), 4),
            "recall": round(float(recall_score(y_re, pred_trtr, average=avg, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_re, pred_trtr, average=avg, zero_division=0)), 4),
        }

        gap = {k: round(trtr[k] - tstr[k], 4) for k in tstr}
        retention = min(1.0, max(0.0, tstr["f1_score"] / max(0.01, trtr["f1_score"])))
        model_name = "Random Forest Classifier"

    else:
        y_rt = real_train[target].astype(float).fillna(0).values
        y_re = real_test[target].astype(float).fillna(0).values
        y_st = synth_train[target].astype(float).fillna(0).values

        model_tstr = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state)
        model_tstr.fit(X_st, y_st)
        pred_tstr = model_tstr.predict(X_re)

        model_trtr = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=random_state)
        model_trtr.fit(X_rt, y_rt)
        pred_trtr = model_trtr.predict(X_re)

        tstr = {
            "r2_score": round(float(r2_score(y_re, pred_tstr)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_re, pred_tstr))), 3),
            "mae": round(float(mean_absolute_error(y_re, pred_tstr)), 3),
        }
        trtr = {
            "r2_score": round(float(r2_score(y_re, pred_trtr)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_re, pred_trtr))), 3),
            "mae": round(float(mean_absolute_error(y_re, pred_trtr)), 3),
        }

        gap = {
            "r2_diff": round(trtr["r2_score"] - tstr["r2_score"], 4),
            "rmse_diff": round(tstr["rmse"] - trtr["rmse"], 3),
            "mae_diff": round(tstr["mae"] - trtr["mae"], 3),
        }
        retention = min(1.0, max(0.0, tstr["r2_score"] / max(0.01, trtr["r2_score"]))) if trtr["r2_score"] > 0 else 0.5
        model_name = "Random Forest Regressor"

    return {
        "task_type": task_type,
        "target_column": target,
        "model_name": model_name,
        "tstr_metrics": tstr,
        "trtr_metrics": trtr,
        "utility_gap": gap,
        "retention_score": round(retention, 3),
    }
