"""
Module 5: Correlation Preservation Analysis.

Compares feature relationships (Pearson correlation matrices) between
the real and synthetic datasets.

Metrics:
  - Mean Absolute Correlation Error (MAE)
  - Frobenius Norm Difference
  - Correlation Fidelity Score (1 - MAE)
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List


def evaluate_correlation(
    df_real: pd.DataFrame, df_synth: pd.DataFrame
) -> Dict[str, Any]:
    """
    Compare correlation matrices of real and synthetic datasets.

    Returns:
      - fidelity_score: 1 - MAE, in [0, 1]
      - mae: mean absolute error of upper-triangle correlations
      - frobenius_diff: Frobenius norm of the difference matrix
      - real_corr / synth_corr: the correlation matrices
      - preserved_pairs / degraded_pairs: notable feature pairs
    """
    common = [c for c in df_real.columns if c in df_synth.columns]
    if len(common) < 2:
        raise ValueError("Need at least 2 common columns for correlation analysis.")

    # Encode all columns numerically
    real_num = pd.DataFrame()
    synth_num = pd.DataFrame()

    for col in common:
        if pd.api.types.is_numeric_dtype(df_real[col]):
            r = pd.to_numeric(df_real[col], errors="coerce")
            s = pd.to_numeric(df_synth[col], errors="coerce")
            real_num[col] = r.fillna(r.median() if not np.isnan(r.median()) else 0)
            synth_num[col] = s.fillna(s.median() if not np.isnan(s.median()) else 0)
        else:
            # Label encode using consistent ordering
            cats = sorted(df_real[col].dropna().astype(str).unique())
            cat_map = {c: i for i, c in enumerate(cats)}
            real_num[col] = df_real[col].astype(str).map(lambda x: cat_map.get(x, 0))
            synth_num[col] = df_synth[col].astype(str).map(lambda x: cat_map.get(x, 0))

    corr_real = real_num.corr(method="pearson").fillna(0.0)
    corr_synth = synth_num.corr(method="pearson").fillna(0.0)
    corr_diff = (corr_real - corr_synth).abs()

    n = len(common)
    triu_idx = np.triu_indices(n, k=1)
    real_vals = corr_real.values[triu_idx]
    synth_vals = corr_synth.values[triu_idx]
    abs_diffs = np.abs(real_vals - synth_vals)

    mae = float(np.mean(abs_diffs)) if len(abs_diffs) > 0 else 0.0
    frob = float(np.linalg.norm(corr_real.values - corr_synth.values, ord="fro"))
    fidelity = max(0.0, min(1.0, 1.0 - mae))

    # Identify preserved vs degraded pairs
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            rv = float(corr_real.iloc[i, j])
            sv = float(corr_synth.iloc[i, j])
            dv = float(corr_diff.iloc[i, j])
            status = "Preserved" if dv <= 0.15 else ("Moderate Drift" if dv <= 0.30 else "Degraded")
            pairs.append({
                "col1": common[i], "col2": common[j],
                "real_corr": round(rv, 3), "synth_corr": round(sv, 3),
                "abs_error": round(dv, 3), "status": status,
            })

    preserved = sorted([p for p in pairs if p["status"] == "Preserved"],
                        key=lambda x: abs(x["real_corr"]), reverse=True)[:5]
    degraded = sorted([p for p in pairs if p["status"] != "Preserved"],
                       key=lambda x: x["abs_error"], reverse=True)[:5]

    # Summary text
    if fidelity >= 0.85:
        summary = f"Strong correlation preservation (MAE: {mae:.3f}). Key relationships are maintained."
    elif fidelity >= 0.70:
        summary = f"Moderate correlation preservation (MAE: {mae:.3f}). Most trends retained."
    else:
        summary = f"Noticeable correlation decay (MAE: {mae:.3f}). Feature interactions differ."

    return {
        "fidelity_score": round(fidelity, 3),
        "mae": round(mae, 4),
        "frobenius_diff": round(frob, 4),
        "real_corr": corr_real.round(3).to_dict(),
        "synth_corr": corr_synth.round(3).to_dict(),
        "preserved_pairs": preserved,
        "degraded_pairs": degraded,
        "summary": summary,
    }
