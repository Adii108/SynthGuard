"""
Module 7: Basic Privacy Risk Analysis.

Evaluates potential privacy risks in the synthetic dataset:
  - Exact duplicate record detection
  - Distance to Closest Record (DCR)
  - Nearest Neighbor Distance Ratio (NNDR)
  - Potential memorization indicators

IMPORTANT: These are preliminary risk indicators only.
Passing these checks does NOT guarantee the dataset is fully anonymous.
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler


def evaluate_privacy(
    df_real: pd.DataFrame, df_synth: pd.DataFrame
) -> Dict[str, Any]:
    """
    Compute privacy risk metrics between real and synthetic datasets.

    Returns:
      - exact_matches: count and percentage
      - dcr_metrics: min, mean, 5th percentile distances
      - nndr: mean nearest neighbor distance ratio
      - memorization_count: records flagged as potential memorization
      - risk_level: overall qualitative risk assessment
      - findings / recommendations: human-readable explanations
      - dcr_values: sampled DCR values for histogram plotting
    """
    common = [c for c in df_real.columns if c in df_synth.columns]
    if not common:
        raise ValueError("No common columns between datasets.")

    n_synth = len(df_synth)

    # --- 1. Exact duplicate detection ---
    real_tuples = set(tuple(x) for x in df_real[common].astype(str).values)
    synth_tuples = [tuple(x) for x in df_synth[common].astype(str).values]
    exact_matches = sum(1 for row in synth_tuples if row in real_tuples)
    exact_pct = round((exact_matches / max(1, n_synth)) * 100, 2)

    # --- 2. Encode features numerically ---
    real_enc = pd.DataFrame()
    synth_enc = pd.DataFrame()

    for col in common:
        if pd.api.types.is_numeric_dtype(df_real[col]):
            r = pd.to_numeric(df_real[col], errors="coerce")
            s = pd.to_numeric(df_synth[col], errors="coerce")
            real_enc[col] = r.fillna(r.median() if not np.isnan(r.median()) else 0)
            synth_enc[col] = s.fillna(s.median() if not np.isnan(s.median()) else 0)
        else:
            cats = sorted(df_real[col].dropna().astype(str).unique())
            cat_map = {c: i for i, c in enumerate(cats)}
            real_enc[col] = df_real[col].astype(str).map(lambda x: cat_map.get(x, 0))
            synth_enc[col] = df_synth[col].astype(str).map(lambda x: cat_map.get(x, 0))

    # Normalize to [0, 1]
    scaler = MinMaxScaler()
    X_real = scaler.fit_transform(real_enc.fillna(0))
    X_synth = scaler.transform(synth_enc.fillna(0))

    # --- 3. Nearest neighbor analysis ---
    k = min(2, len(X_real))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X_real)
    distances, _ = nn.kneighbors(X_synth)

    dcr_values = distances[:, 0]  # distance to closest real record
    min_dcr = float(np.min(dcr_values))
    mean_dcr = float(np.mean(dcr_values))
    p5_dcr = float(np.percentile(dcr_values, 5))

    # NNDR = d1 / d2 (how isolated the closest match is)
    dcr_threshold = 0.05
    nndr_threshold = 0.20

    if k >= 2:
        d2 = np.maximum(distances[:, 1], 1e-6)
        nndr_values = dcr_values / d2
        mean_nndr = float(np.mean(nndr_values))
        memorized = int(np.sum((dcr_values < dcr_threshold) & (nndr_values < nndr_threshold)))
    else:
        mean_nndr = 1.0
        memorized = int(np.sum(dcr_values < dcr_threshold))

    # --- 4. Build findings and recommendations ---
    findings = []
    recommendations = []

    if exact_matches > 0:
        findings.append(f"Found {exact_matches} exact duplicate row(s) ({exact_pct}% of synthetic data).")
        recommendations.append("Consider post-processing to remove exact duplicates.")
    else:
        findings.append("No exact duplicate rows found between synthetic and real datasets.")

    if p5_dcr < dcr_threshold:
        findings.append(f"5th percentile DCR is low ({p5_dcr:.4f}), indicating some very close records.")
        recommendations.append("Review the closest synthetic records for sensitive attribute disclosure.")
    else:
        findings.append(f"Healthy distance separation: 5th percentile DCR = {p5_dcr:.4f}, mean DCR = {mean_dcr:.4f}.")

    if memorized > 0:
        findings.append(f"{memorized} record(s) show potential memorization signatures (low DCR + low NNDR).")
        recommendations.append("Apply noise injection or filtering to boundary records.")
    else:
        findings.append("No memorization anomalies detected based on NNDR analysis.")

    recommendations.append(
        "Note: These are empirical risk indicators only. "
        "Absence of exact matches does not guarantee formal differential privacy."
    )

    # --- 5. Overall risk level ---
    if exact_pct > 5.0 or memorized > (0.05 * n_synth):
        risk_level = "Elevated Privacy Risk"
    elif exact_pct > 0.5 or p5_dcr < dcr_threshold or memorized > 0:
        risk_level = "Moderate Caution Required"
    else:
        risk_level = "Low Observed Risk"

    # Sample DCR values for histogram
    sample_size = min(200, len(dcr_values))
    dcr_sample = np.random.choice(dcr_values, size=sample_size, replace=False)

    return {
        "exact_matches": exact_matches,
        "exact_match_pct": exact_pct,
        "min_dcr": round(min_dcr, 4),
        "mean_dcr": round(mean_dcr, 4),
        "dcr_5th_percentile": round(p5_dcr, 4),
        "mean_nndr": round(mean_nndr, 4),
        "memorization_count": memorized,
        "risk_level": risk_level,
        "findings": findings,
        "recommendations": recommendations,
        "dcr_values": [round(float(x), 4) for x in dcr_sample],
    }
