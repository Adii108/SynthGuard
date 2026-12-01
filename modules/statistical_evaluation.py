"""
Module 4: Statistical Similarity Evaluation.

Compares real and synthetic datasets using:
  - Kolmogorov-Smirnov (KS) test for numerical columns
  - Wasserstein distance for numerical columns
  - Total Variation Distance (TVD) for categorical columns

Each metric produces a similarity score in [0, 1] where 1 = identical.
"""
import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, List


def evaluate_statistical_similarity(
    df_real: pd.DataFrame, df_synth: pd.DataFrame
) -> Dict[str, Any]:
    """
    Compare marginal distributions of each column.

    Returns a dict with:
      - overall_score: average similarity across all columns
      - column_results: per-column metrics
      - insights: human-readable observations
    """
    common_cols = [c for c in df_real.columns if c in df_synth.columns]
    if not common_cols:
        raise ValueError("No common columns between real and synthetic datasets.")

    column_results = []
    scores = []

    for col in common_cols:
        real = df_real[col].dropna()
        synth = df_synth[col].dropna()
        if real.empty or synth.empty:
            continue

        is_numeric = pd.api.types.is_numeric_dtype(real) and real.nunique() > 5

        if is_numeric:
            v_real = real.values.astype(float)
            v_synth = synth.values.astype(float)

            # KS test
            ks_stat, ks_pval = stats.ks_2samp(v_real, v_synth)

            # Wasserstein distance (normalized by std)
            std_pool = np.std(v_real) + 1e-6
            w_dist = stats.wasserstein_distance(v_real, v_synth)
            norm_w = round(w_dist / std_pool, 3)

            sim = max(0.0, min(1.0, 1.0 - ks_stat))
            scores.append(sim)

            # Qualitative explanation
            if sim >= 0.90:
                explanation = f"Excellent match (KS statistic: {ks_stat:.3f})"
            elif sim >= 0.75:
                explanation = f"Good match with minor differences (KS: {ks_stat:.3f})"
            elif sim >= 0.55:
                explanation = f"Moderate distribution drift (KS: {ks_stat:.3f})"
            else:
                explanation = f"Significant divergence (KS: {ks_stat:.3f})"

            column_results.append({
                "column": col,
                "type": "numerical",
                "similarity": round(sim, 3),
                "metric": "KS Statistic",
                "metric_value": round(ks_stat, 4),
                "p_value": round(ks_pval, 4),
                "wasserstein": round(w_dist, 3),
                "norm_wasserstein": norm_w,
                "explanation": explanation,
                "real_mean": round(float(np.mean(v_real)), 2),
                "real_std": round(float(np.std(v_real)), 2),
                "synth_mean": round(float(np.mean(v_synth)), 2),
                "synth_std": round(float(np.std(v_synth)), 2),
            })
        else:
            # Categorical — Total Variation Distance
            vc_real = real.astype(str).value_counts(normalize=True)
            vc_synth = synth.astype(str).value_counts(normalize=True)
            all_cats = list(set(vc_real.index) | set(vc_synth.index))
            p_real = np.array([vc_real.get(c, 0.0) for c in all_cats])
            p_synth = np.array([vc_synth.get(c, 0.0) for c in all_cats])

            tvd = 0.5 * np.sum(np.abs(p_real - p_synth))
            sim = max(0.0, min(1.0, 1.0 - tvd))
            scores.append(sim)

            if sim >= 0.90:
                explanation = f"Category proportions closely match (TVD: {tvd:.3f})"
            elif sim >= 0.75:
                explanation = f"Minor frequency differences (TVD: {tvd:.3f})"
            else:
                explanation = f"Notable category imbalance (TVD: {tvd:.3f})"

            column_results.append({
                "column": col,
                "type": "categorical",
                "similarity": round(sim, 3),
                "metric": "Total Variation Distance",
                "metric_value": round(tvd, 4),
                "p_value": None,
                "explanation": explanation,
            })

    overall = round(float(np.mean(scores)), 3) if scores else 0.0

    # Generate insights
    insights = []
    sorted_by_sim = sorted(column_results, key=lambda x: x["similarity"], reverse=True)
    top = sorted_by_sim[:3]
    bottom = sorted(column_results, key=lambda x: x["similarity"])[:2]

    top_names = ", ".join([f"'{r['column']}' ({r['similarity']:.0%})" for r in top])
    insights.append(f"Best preserved columns: {top_names}")

    if bottom and bottom[0]["similarity"] < 0.75:
        weak_names = ", ".join([f"'{r['column']}' ({r['similarity']:.0%})" for r in bottom])
        insights.append(f"Columns with most drift: {weak_names}")

    return {
        "overall_score": overall,
        "column_results": column_results,
        "insights": insights,
    }
