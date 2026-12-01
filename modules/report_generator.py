"""
Module 8: Automated Evaluation Report Generator.

Generates a structured Markdown report from all evaluation results.
All metrics in the report come from actual computed results — nothing
is fabricated or hallucinated.
"""
import datetime
from typing import Dict, Any, Optional


def generate_report(
    dataset_name: str,
    real_rows: int,
    synth_rows: int,
    num_columns: int,
    model_used: str,
    gen_config: Optional[Dict[str, Any]],
    stat_results: Dict[str, Any],
    corr_results: Dict[str, Any],
    ml_results: Dict[str, Any],
    privacy_results: Dict[str, Any],
) -> str:
    """
    Generate a comprehensive Markdown evaluation report.

    Returns the report as a string.
    """
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prompt = gen_config.get("raw_prompt", "N/A") if gen_config else "N/A"
    target = ml_results.get("target_column", "N/A")

    lines = [
        "# SynthGuard: Synthetic Data Evaluation Report",
        f"**Generated:** {now}  ",
        f"**Dataset:** {dataset_name}  ",
        f"**Model:** {model_used}  ",
        f"**Target Column:** {target}",
        "",
        "---",
        "",
        "## 1. Dataset Overview",
        f"- Real dataset: **{real_rows:,}** rows, **{num_columns}** columns",
        f"- Synthetic dataset: **{synth_rows:,}** rows",
        f"- Generative model: **{model_used}**",
        "",
        "## 2. Generation Configuration",
        f"- **User Request:** \"{prompt}\"",
    ]

    if gen_config:
        lines.extend([
            f"- **Objective:** {gen_config.get('objective', 'N/A')}",
            f"- **Privacy Priority:** {gen_config.get('privacy_priority', 'Standard')}",
            f"- **Interpretation Source:** {gen_config.get('source', 'N/A')}",
        ])

    lines.extend([
        "",
        "---",
        "",
        "## 3. Statistical Similarity Results",
        f"**Overall Similarity Score: {stat_results['overall_score']:.1%}**",
        "",
        "| Column | Type | Similarity | Metric | Value | Assessment |",
        "| --- | --- | --- | --- | --- | --- |",
    ])

    for cr in stat_results.get("column_results", []):
        lines.append(
            f"| {cr['column']} | {cr['type']} | {cr['similarity']:.1%} | "
            f"{cr['metric']} | {cr['metric_value']:.4f} | {cr['explanation']} |"
        )

    lines.extend([
        "",
        "**Observations:**",
    ])
    for insight in stat_results.get("insights", []):
        lines.append(f"- {insight}")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Correlation Preservation",
        f"- **Fidelity Score (1 - MAE):** {corr_results['fidelity_score']:.1%}",
        f"- **Mean Absolute Error:** {corr_results['mae']:.4f}",
        f"- **Frobenius Norm Difference:** {corr_results['frobenius_diff']:.4f}",
        "",
        f"{corr_results['summary']}",
        "",
    ])

    if corr_results.get("preserved_pairs"):
        lines.extend([
            "**Preserved Pairs:**",
            "| Pair | Real Corr | Synth Corr | Error | Status |",
            "| --- | --- | --- | --- | --- |",
        ])
        for p in corr_results["preserved_pairs"]:
            lines.append(f"| {p['col1']} - {p['col2']} | {p['real_corr']:.3f} | {p['synth_corr']:.3f} | {p['abs_error']:.3f} | {p['status']} |")

    if corr_results.get("degraded_pairs"):
        lines.extend([
            "",
            "**Degraded Pairs:**",
            "| Pair | Real Corr | Synth Corr | Error | Status |",
            "| --- | --- | --- | --- | --- |",
        ])
        for p in corr_results["degraded_pairs"]:
            lines.append(f"| {p['col1']} - {p['col2']} | {p['real_corr']:.3f} | {p['synth_corr']:.3f} | {p['abs_error']:.3f} | {p['status']} |")

    lines.extend([
        "",
        "---",
        "",
        "## 5. ML Utility (Train on Synthetic, Test on Real)",
        f"- **Task:** {ml_results['task_type'].capitalize()}",
        f"- **Model:** {ml_results['model_name']}",
        f"- **Utility Retention:** {ml_results['retention_score']:.1%}",
        "",
        "| Metric | TRTR (Baseline) | TSTR (Synthetic) |",
        "| --- | --- | --- |",
    ])

    for k, v in ml_results["tstr_metrics"].items():
        trtr_v = ml_results["trtr_metrics"].get(k, "N/A")
        lines.append(f"| {k} | {trtr_v} | {v} |")

    lines.extend([
        "",
        "*TSTR measures whether ML models trained on synthetic data can predict",
        "real outcomes. This evaluates downstream utility, not complete data quality.*",
        "",
        "---",
        "",
        "## 6. Privacy Risk Analysis",
        f"- **Risk Level:** {privacy_results['risk_level']}",
        f"- **Exact Duplicates:** {privacy_results['exact_matches']} ({privacy_results['exact_match_pct']}%)",
        f"- **Min DCR:** {privacy_results['min_dcr']:.4f}",
        f"- **5th Percentile DCR:** {privacy_results['dcr_5th_percentile']:.4f}",
        f"- **Mean DCR:** {privacy_results['mean_dcr']:.4f}",
        f"- **Mean NNDR:** {privacy_results['mean_nndr']:.4f}",
        f"- **Potential Memorization:** {privacy_results['memorization_count']} record(s)",
        "",
        "**Findings:**",
    ])
    for f in privacy_results.get("findings", []):
        lines.append(f"- {f}")

    lines.extend([
        "",
        "**Recommendations:**",
    ])
    for r in privacy_results.get("recommendations", []):
        lines.append(f"- {r}")

    lines.extend([
        "",
        "---",
        "",
        "## 7. Limitations and Recommendations",
        "1. Zero exact duplicates does not guarantee formal differential privacy.",
        "2. Rare sub-populations may show sampling variance in generated data.",
        "3. Complex non-linear feature interactions may be smoothed by the generative model.",
        "4. Privacy risk analysis provides preliminary indicators — not comprehensive guarantees.",
        "5. TSTR results depend on the choice of ML model and target column.",
        "",
        "---",
        f"*Report generated by SynthGuard v1.0 on {now}*",
    ])

    return "\n".join(lines)
