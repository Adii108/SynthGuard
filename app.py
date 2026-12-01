"""
SynthGuard — Monochromatic Research Instrument for Synthetic Data Generation,
Evaluation, and Privacy Risk Analysis.
"""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from modules.data_profiling import validate_csv, compute_profile, identify_column_types
from modules.llm_interpreter import interpret_request
from modules.synthetic_generator import get_generator, AVAILABLE_MODELS
from modules.statistical_evaluation import evaluate_statistical_similarity
from modules.correlation_analysis import evaluate_correlation
from modules.ml_utility import evaluate_ml_utility
from modules.privacy_analysis import evaluate_privacy
from modules.report_generator import generate_report


# =============================================================================
# Page Config
# =============================================================================
st.set_page_config(
    page_title="SynthGuard",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# =============================================================================
# Monochrome Matplotlib Defaults
# =============================================================================
plt.rcParams.update({
    "figure.facecolor": "#191919",
    "axes.facecolor": "#141414",
    "axes.edgecolor": "#303030",
    "axes.labelcolor": "#A0A0A0",
    "text.color": "#F0F0F0",
    "xtick.color": "#A0A0A0",
    "ytick.color": "#A0A0A0",
    "grid.color": "#262626",
    "grid.linewidth": 0.6,
    "axes.grid": True,
    "font.family": "sans-serif",
    "font.size": 9,
})


# =============================================================================
# Custom CSS — Strictly Monochromatic (#111111 / #191919 / #202020 / #303030)
# =============================================================================
st.markdown("""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap" rel="stylesheet">

<style>
    /* Hide Streamlit chrome & sidebar */
    #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stSidebar"],
    [data-testid="collapsedControl"], [data-testid="stHeader"] {
        display: none !important;
    }

    /* Base Canvas */
    html, body, [data-testid="stAppViewContainer"], .main {
        background-color: #111111 !important;
        color: #F0F0F0 !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    .block-container {
        max-width: 1180px !important;
        padding: 1.5rem 2rem 3rem 2rem !important;
        margin: 0 auto !important;
    }

    /* Typography */
    h1, h2, h3, h4 {
        color: #F0F0F0 !important;
        font-weight: 600 !important;
        letter-spacing: -0.01em !important;
    }

    p, li, span, label {
        color: #D4D4D4;
    }

    code, pre, .mono {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Header Bar — Centered Editorial Brand */
    .sg-header {
        text-align: center;
        padding: 8px 0 18px 0;
        border-bottom: 1px solid #303030;
        margin-bottom: 22px;
    }

    .sg-brand {
        font-family: 'Source Serif 4', Georgia, serif;
        font-size: 44px;
        font-weight: 600;
        color: #F0F0F0;
        letter-spacing: -0.02em;
        line-height: 1.08;
    }

    .sg-subtitle {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        letter-spacing: 0.18em;
        color: #777777;
        margin-top: 8px;
        text-transform: uppercase;
    }

    .sg-status-group {
        display: flex;
        justify-content: center;
        align-items: center;
        gap: 12px;
        margin-top: 14px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        color: #A0A0A0;
        flex-wrap: wrap;
    }

    .sg-status-item {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        background: #191919;
        border: 1px solid #303030;
        border-radius: 3px;
    }

    .sg-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #777777;
    }
    .sg-dot.active {
        background: #F0F0F0;
    }

    /* Horizontal Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0px !important;
        background-color: transparent !important;
        border-bottom: 1px solid #303030 !important;
        margin-bottom: 20px !important;
    }

    .stTabs [data-baseweb="tab"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 12px !important;
        font-weight: 500 !important;
        letter-spacing: 0.06em !important;
        color: #777777 !important;
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        padding: 10px 20px !important;
        border-radius: 0 !important;
    }

    .stTabs [data-baseweb="tab"]:hover {
        color: #D4D4D4 !important;
        background: #191919 !important;
    }

    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        color: #F0F0F0 !important;
        border-bottom: 2px solid #F0F0F0 !important;
        background: #191919 !important;
    }

    .stTabs [data-baseweb="tab-highlight"] {
        display: none !important;
    }

    /* Section Headers */
    .sg-sec-title {
        font-family: 'Inter', sans-serif;
        font-size: 13px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #F0F0F0;
        margin: 8px 0 4px 0;
    }

    .sg-sec-desc {
        font-size: 13px;
        color: #777777;
        margin-bottom: 16px;
    }

    /* Compact Metadata Strip */
    .sg-meta-strip {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
        border: 1px solid #303030;
        background: #191919;
        border-radius: 4px;
        margin-bottom: 18px;
    }

    .sg-meta-cell {
        padding: 12px 16px;
        border-right: 1px solid #262626;
        min-width: 0;
        overflow: hidden;
    }
    .sg-meta-cell:last-child {
        border-right: none;
    }

    .sg-meta-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 10px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #777777;
        margin-bottom: 4px;
    }

    .sg-meta-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 16px;
        font-weight: 600;
        color: #F0F0F0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .sg-meta-sub {
        font-size: 11px;
        color: #A0A0A0;
        margin-top: 2px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Elevated Panel */
    .sg-panel {
        background: #191919;
        border: 1px solid #303030;
        border-radius: 4px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }

    .sg-panel-header {
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #A0A0A0;
        border-bottom: 1px solid #262626;
        padding-bottom: 8px;
        margin-bottom: 14px;
    }

    /* Key-Value List */
    .sg-kv-row {
        display: flex;
        justify-content: space-between;
        padding: 7px 0;
        border-bottom: 1px solid #242424;
        font-size: 13px;
        gap: 12px;
    }
    .sg-kv-row:last-child {
        border-bottom: none;
    }
    .sg-kv-key {
        color: #777777;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        text-transform: uppercase;
        flex-shrink: 0;
    }
    .sg-kv-val {
        color: #F0F0F0;
        text-align: right;
        word-break: break-word;
    }

    /* Risk Label */
    .sg-risk-tag {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 0.1em;
        padding: 4px 12px;
        border-radius: 3px;
        border: 1px solid #444444;
        background: #202020;
        color: #F0F0F0;
    }

    /* Streamlit Inputs & Widgets */
    .stTextArea textarea, .stTextInput input, .stNumberInput input {
        background-color: #191919 !important;
        color: #F0F0F0 !important;
        border: 1px solid #303030 !important;
        border-radius: 4px !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 13px !important;
    }

    .stTextArea textarea:focus, .stTextInput input:focus, .stNumberInput input:focus {
        border-color: #777777 !important;
        box-shadow: none !important;
    }

    .stSelectbox [data-baseweb="select"] > div {
        background-color: #191919 !important;
        border: 1px solid #303030 !important;
        border-radius: 4px !important;
        color: #F0F0F0 !important;
    }

    .stTextArea label, .stSelectbox label, .stNumberInput label, .stFileUploader label {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 11px !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
        color: #A0A0A0 !important;
    }

    /* File Uploader */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #191919 !important;
        border: 1px dashed #383838 !important;
        border-radius: 4px !important;
        padding: 20px !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: #777777 !important;
        background-color: #1E1E1E !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #202020 !important;
        color: #F0F0F0 !important;
        border: 1px solid #404040 !important;
        border-radius: 3px !important;
        font-size: 12px !important;
    }

    /* Buttons */
    .stButton > button,
    .stButton > button p,
    .stButton > button span,
    .stButton > button div {
        color: #111111 !important;
    }

    .stButton > button {
        background-color: #F0F0F0 !important;
        border: 1px solid #F0F0F0 !important;
        border-radius: 3px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        letter-spacing: 0.05em !important;
        text-transform: uppercase !important;
        padding: 8px 18px !important;
    }
    .stButton > button:hover {
        background-color: #D4D4D4 !important;
        border-color: #D4D4D4 !important;
    }

    .stDownloadButton > button,
    .stDownloadButton > button p,
    .stDownloadButton > button span,
    .stDownloadButton > button div {
        color: #F0F0F0 !important;
    }

    .stDownloadButton > button {
        background-color: #191919 !important;
        border: 1px solid #383838 !important;
        border-radius: 3px !important;
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 12px !important;
        font-weight: 500 !important;
        letter-spacing: 0.04em !important;
        text-transform: uppercase !important;
        padding: 8px 16px !important;
    }
    .stDownloadButton > button:hover {
        background-color: #252525 !important;
        border-color: #777777 !important;
    }

    /* DataFrames & Tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #303030 !important;
        border-radius: 4px !important;
    }

    /* Alerts / Info Boxes */
    [data-testid="stAlert"] {
        background-color: #191919 !important;
        border: 1px solid #303030 !important;
        border-radius: 4px !important;
        color: #D4D4D4 !important;
    }

    /* Divider */
    hr {
        border: none !important;
        border-top: 1px solid #262626 !important;
        margin: 18px 0 !important;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background-color: #191919 !important;
        border: 1px solid #303030 !important;
        border-radius: 4px !important;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Session State Initialization
# =============================================================================
defaults = {
    "df_real": None,
    "dataset_name": None,
    "profile": None,
    "gen_config": None,
    "df_synth": None,
    "chosen_model": "CTGAN",
    "gen_time": None,
    "eval_results": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# =============================================================================
# Helper Functions
# =============================================================================
def _load_dataset(df: pd.DataFrame, name: str):
    """Store validated dataset and reset downstream artifacts."""
    st.session_state.df_real = df
    st.session_state.dataset_name = name
    st.session_state.profile = compute_profile(df)
    st.session_state.gen_config = None
    st.session_state.df_synth = None
    st.session_state.eval_results = None


def _meta_strip(items):
    """Render a compact horizontal metadata strip. items = [(label, val, sub), ...]"""
    cells = []
    for label, val, sub in items:
        cells.append(
            f'<div class="sg-meta-cell">'
            f'<div class="sg-meta-label">{label}</div>'
            f'<div class="sg-meta-value" title="{val}">{val}</div>'
            f'<div class="sg-meta-sub" title="{sub}">{sub}</div>'
            f'</div>'
        )
    st.markdown(f'<div class="sg-meta-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def _risk_label(risk_level: str) -> str:
    if "Low" in risk_level:
        return "LOW"
    if "Moderate" in risk_level:
        return "MODERATE"
    return "HIGH"


# =============================================================================
# Top Header
# =============================================================================
st.markdown("""
<div class="sg-header">
    <div class="sg-brand">SynthGuard</div>
    <div class="sg-subtitle">TABULAR SYNTHESIS · STATISTICAL AUDIT · PRIVACY ANALYSIS</div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# Main Workspace Tabs (Consolidated 3-Tab Instrument)
# =============================================================================
tab_workspace, tab_analysis, tab_report = st.tabs([
    "01. DATA & SYNTHESIS",
    "02. EVALUATION & PRIVACY",
    "03. REPORT",
])


# =============================================================================
# 01. DATA & SYNTHESIS
# =============================================================================
with tab_workspace:

    col_up, col_sample = st.columns([3, 2], gap="medium")

    with col_up:
        uploaded = st.file_uploader("Upload CSV", type=["csv"], key="csv_uploader")
        if uploaded is not None and uploaded.name != st.session_state.dataset_name:
            is_valid, df_up, errors, warnings = validate_csv(uploaded)
            if is_valid:
                _load_dataset(df_up, uploaded.name)
                for w in warnings:
                    st.warning(w)
                st.rerun()
            else:
                for e in errors:
                    st.error(e)

    with col_sample:
        sample_choice = st.selectbox(
            "Reference Dataset",
            [
                "Employee Attrition (600 rows)",
                "Customer Churn (500 rows)",
                "Heart Disease (400 rows)",
            ],
        )
        if st.button("Load Reference Dataset", use_container_width=True):
            if "Employee" in sample_choice:
                path, name = "sample_data/employee_attrition.csv", "employee_attrition.csv"
            elif "Customer" in sample_choice:
                path, name = "sample_data/customer_churn.csv", "customer_churn.csv"
            else:
                path, name = "sample_data/heart_disease.csv", "heart_disease.csv"

            if os.path.exists(path):
                is_valid, df_s, errors, _ = validate_csv(path)
                if is_valid:
                    _load_dataset(df_s, name)
                    st.rerun()
                else:
                    for e in errors:
                        st.error(e)
            else:
                st.error(f"File not found: {path}")

    if st.session_state.df_real is not None:
        df = st.session_state.df_real
        prof = st.session_state.profile
        bi = prof["basic_info"]
        ms = prof["missing_summary"]

        st.markdown("---")
        _meta_strip([
            ("File", st.session_state.dataset_name, f"{bi['memory_kb']} KB"),
            ("Rows", f"{bi['rows']:,}", f"{bi['duplicate_rows']} duplicates"),
            ("Columns", f"{bi['columns']}", "total features"),
            ("Numerical", f"{len(prof['numerical_columns'])}", ", ".join(prof["numerical_columns"][:3]) + ("..." if len(prof["numerical_columns"]) > 3 else "")),
            ("Categorical", f"{len(prof['categorical_columns'])}", ", ".join(prof["categorical_columns"][:3]) + ("..." if len(prof["categorical_columns"]) > 3 else "")),
            ("Missing", f"{ms['missing_pct']}%", f"{ms['total_missing']} cells"),
        ])

        with st.expander("Inspect Data Preview, Column Profiling & Descriptive Statistics", expanded=False):
            sub_prev, sub_schema, sub_stats = st.tabs(["Data Preview", "Column Profiling", "Descriptive Statistics"])

            with sub_prev:
                st.dataframe(df.head(25), use_container_width=True)
                st.caption(f"Showing first 25 of {len(df):,} rows.")

            with sub_schema:
                col_rows = [{
                    "Column": ci["name"],
                    "Type": ci["type"],
                    "Dtype": ci["dtype"],
                    "Unique": ci["unique_count"],
                    "Missing": ci["missing_count"],
                    "Missing %": f"{ci['missing_pct']}%",
                    "Mode / Mean": str(ci.get("mean", ci.get("mode", "—"))),
                } for ci in prof["column_info"]]
                st.dataframe(pd.DataFrame(col_rows), use_container_width=True, hide_index=True)

            with sub_stats:
                if prof["descriptive_stats"]:
                    st.dataframe(pd.DataFrame(prof["descriptive_stats"]).T, use_container_width=True)
                else:
                    st.info("No numerical columns detected.")

        # --- Natural Language Planning & Synthesis ---
        st.markdown("---")
        st.markdown('<div class="sg-sec-title">Natural Language Planning & Synthesis</div>', unsafe_allow_html=True)

        columns = list(df.columns)
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            has_secrets_file = (
                os.path.exists(os.path.join(".streamlit", "secrets.toml"))
                or os.path.exists(os.path.expanduser("~/.streamlit/secrets.toml"))
            )
            if has_secrets_file:
                try:
                    api_key = st.secrets.get("GEMINI_API_KEY", "")
                except Exception:
                    api_key = ""

        col_left, col_right = st.columns([1.15, 1], gap="large")

        with col_left:
            st.markdown('<div class="sg-panel-header">Requirements & Parameters</div>', unsafe_allow_html=True)
            user_prompt = st.text_area(
                "Natural Language Specification",
                value="",
                placeholder="Describe the synthetic dataset you want to generate...",
                height=105,
                help=f"Available columns: {', '.join(columns)}",
            )

            if st.button("Interpret Requirements", use_container_width=True):
                effective_prompt = user_prompt.strip() or (
                    f"Generate {min(1000, len(df))} synthetic records preserving relationships between {', '.join(columns[:min(4, len(columns))])}."
                )
                with st.spinner("Interpreting requirements..."):
                    cfg = interpret_request(effective_prompt, columns, len(df), api_key)
                    st.session_state.gen_config = cfg.to_dict()

            if st.session_state.gen_config is None:
                default_prompt = (
                    f"Generate {min(1000, len(df))} synthetic records preserving relationships between {', '.join(columns[:min(4, len(columns))])}."
                )
                st.session_state.gen_config = interpret_request(default_prompt, columns, len(df), api_key).to_dict()

            gc = st.session_state.gen_config

            c_rec, c_mod, c_seed = st.columns(3)
            with c_rec:
                num_rows = st.number_input(
                    "Records",
                    min_value=50,
                    max_value=20000,
                    value=int(gc["num_records"]),
                    step=50,
                )
            with c_mod:
                model_keys = list(AVAILABLE_MODELS.keys())
                m_idx = model_keys.index(gc["selected_model"]) if gc["selected_model"] in model_keys else 0
                selected_model = st.selectbox("Model", model_keys, index=m_idx)
            with c_seed:
                seed = st.number_input("Seed", value=42, step=1)

            epochs = st.slider("Training Epochs", min_value=10, max_value=100, value=30, step=5)

            generate_clicked = st.button("Generate Dataset", type="primary", use_container_width=True)

        with col_right:
            gc = st.session_state.gen_config
            source_tag = "GEMINI LLM" if gc.get("source") == "llm" else "LOCAL FALLBACK PARSER"
            imp_cols = ", ".join(gc.get("important_columns", [])) or "All"
            target_display = gc.get("target_column") or "Auto"

            st.markdown(f"""
            <div class="sg-panel">
                <div class="sg-panel-header">LLM Interpretation Preview · {source_tag}</div>
                <div class="sg-kv-row"><span class="sg-kv-key">Objective</span><span class="sg-kv-val">{gc.get('objective', '—')}</span></div>
                <div class="sg-kv-row"><span class="sg-kv-key">Model</span><span class="sg-kv-val mono">{gc.get('selected_model', 'CTGAN')}</span></div>
                <div class="sg-kv-row"><span class="sg-kv-key">Records</span><span class="sg-kv-val mono">{gc.get('num_records', len(df)):,}</span></div>
                <div class="sg-kv-row"><span class="sg-kv-key">Target Column</span><span class="sg-kv-val mono">{target_display}</span></div>
                <div class="sg-kv-row"><span class="sg-kv-key">Key Columns</span><span class="sg-kv-val mono">{imp_cols}</span></div>
                <div class="sg-kv-row"><span class="sg-kv-key">Privacy Priority</span><span class="sg-kv-val mono">{gc.get('privacy_priority', 'Standard')}</span></div>
                <div class="sg-kv-row"><span class="sg-kv-key">Reasoning</span><span class="sg-kv-val" style="color:#A0A0A0; font-size:12px;">{gc.get('reasoning', '—')}</span></div>
            </div>
            """, unsafe_allow_html=True)

        if generate_clicked:
            num_cols, cat_cols = identify_column_types(df)
            progress = st.progress(0, text="Initializing generative model...")
            try:
                progress.progress(20, text=f"Fitting {selected_model} on {len(df):,} real records...")
                generator = get_generator(selected_model, random_state=int(seed))
                generator.fit(df, categorical_columns=cat_cols, numerical_columns=num_cols, epochs=int(epochs))

                progress.progress(75, text=f"Sampling {int(num_rows):,} synthetic records...")
                df_synth = generator.sample(int(num_rows))

                progress.progress(100, text="Synthesis complete.")
                st.session_state.df_synth = df_synth
                st.session_state.chosen_model = selected_model
                st.session_state.gen_time = generator.training_time
                st.session_state.eval_results = None
                st.rerun()
            except Exception as e:
                st.error(f"Generation failed: {e}")

        if st.session_state.df_synth is not None:
            st.markdown("---")
            _meta_strip([
                ("Model", st.session_state.chosen_model, "Tabular generative model"),
                ("Generated Rows", f"{len(st.session_state.df_synth):,}", f"{len(st.session_state.df_synth.columns)} columns"),
                ("Training Time", f"{st.session_state.gen_time or 0}s", f"Seed {int(seed)}"),
            ])
            st.dataframe(st.session_state.df_synth.head(20), use_container_width=True)
    else:
        st.markdown("---")
        _meta_strip([
            ("01 / Profile", "CSV Schema", "Auto-detect types & missingness"),
            ("02 / Synthesize", "CTGAN · TVAE", "LLM-guided tabular generation"),
            ("03 / Audit", "KS · TSTR · DCR", "Fidelity, ML utility & privacy"),
        ])


# =============================================================================
# 02. EVALUATION & PRIVACY
# =============================================================================
with tab_analysis:

    if st.session_state.df_real is None or st.session_state.df_synth is None:
        st.info("Generate synthetic data in 01. DATA & SYNTHESIS first.")
    else:
        df_real = st.session_state.df_real
        df_synth = st.session_state.df_synth
        gc = st.session_state.gen_config or {}
        default_target = gc.get("target_column") or df_real.columns[-1]

        if st.session_state.eval_results is None:
            with st.spinner("Computing statistical, correlation, ML utility, and privacy metrics..."):
                stat = evaluate_statistical_similarity(df_real, df_synth)
                corr = evaluate_correlation(df_real, df_synth)
                ml = evaluate_ml_utility(df_real, df_synth, target_column=default_target)
                priv = evaluate_privacy(df_real, df_synth)
                st.session_state.eval_results = {
                    "statistical": stat,
                    "correlation": corr,
                    "ml_utility": ml,
                    "privacy": priv,
                }

        res = st.session_state.eval_results
        stat = res["statistical"]
        corr = res["correlation"]
        ml = res["ml_utility"]

        _meta_strip([
            ("Statistical Similarity", f"{stat['overall_score']:.1%}", "Mean (1 - KS / TVD)"),
            ("Correlation Fidelity", f"{corr['fidelity_score']:.1%}", f"MAE: {corr['mae']:.4f}"),
            ("ML Utility Retention", f"{ml['retention_score']:.1%}", f"Target: {ml['target_column']}"),
            ("Frobenius Diff", f"{corr['frobenius_diff']:.3f}", "Matrix distance"),
        ])

        eval_a, eval_b, eval_c, eval_d, eval_e = st.tabs([
            "A. Statistical Similarity",
            "B. Correlation Preservation",
            "C. ML Utility (TSTR)",
            "D. Dataset Comparison",
            "E. Privacy Risk",
        ])

        # --- A. Statistical Similarity ---
        with eval_a:
            num_rows = [r for r in stat["column_results"] if r["type"] == "numerical"]
            cat_rows = [r for r in stat["column_results"] if r["type"] == "categorical"]

            if num_rows:
                st.markdown("**Numerical Distribution Similarity (KS Test & Wasserstein Distance)**")
                st.dataframe(pd.DataFrame([{
                    "Column": r["column"],
                    "Similarity": f"{r['similarity']:.1%}",
                    "KS Stat": r["metric_value"],
                    "p-value": r["p_value"],
                    "Wasserstein": r["wasserstein"],
                    "Real Mean ± SD": f"{r['real_mean']} ± {r['real_std']}",
                    "Synth Mean ± SD": f"{r['synth_mean']} ± {r['synth_std']}",
                } for r in num_rows]), use_container_width=True, hide_index=True)

            if cat_rows:
                st.markdown("**Categorical Distribution Similarity (Total Variation Distance)**")
                st.dataframe(pd.DataFrame([{
                    "Column": r["column"],
                    "Similarity": f"{r['similarity']:.1%}",
                    "TVD": r["metric_value"],
                    "Assessment": r["explanation"],
                } for r in cat_rows]), use_container_width=True, hide_index=True)

            for ins in stat.get("insights", []):
                st.caption(f"• {ins}")

        # --- B. Correlation Preservation ---
        with eval_b:
            st.markdown(corr["summary"])
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                fig, ax = plt.subplots(figsize=(5.2, 4.2))
                sns.heatmap(
                    pd.DataFrame(corr["real_corr"]),
                    annot=True, fmt=".2f", cmap="Greys", vmin=-1, vmax=1,
                    ax=ax, annot_kws={"size": 7}, cbar_kws={"shrink": 0.8},
                )
                ax.set_title("Original Correlation Matrix", fontsize=10, color="#F0F0F0")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            with c2:
                fig, ax = plt.subplots(figsize=(5.2, 4.2))
                sns.heatmap(
                    pd.DataFrame(corr["synth_corr"]),
                    annot=True, fmt=".2f", cmap="Greys", vmin=-1, vmax=1,
                    ax=ax, annot_kws={"size": 7}, cbar_kws={"shrink": 0.8},
                )
                ax.set_title("Synthetic Correlation Matrix", fontsize=10, color="#F0F0F0")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            p1, p2 = st.columns(2, gap="medium")
            with p1:
                st.markdown("**Preserved Pairs**")
                if corr["preserved_pairs"]:
                    st.dataframe(pd.DataFrame(corr["preserved_pairs"]), use_container_width=True, hide_index=True)
                else:
                    st.caption("None within threshold.")
            with p2:
                st.markdown("**Drifted / Degraded Pairs**")
                if corr["degraded_pairs"]:
                    st.dataframe(pd.DataFrame(corr["degraded_pairs"]), use_container_width=True, hide_index=True)
                else:
                    st.caption("No significant correlation degradation detected.")

        # --- C. ML Utility (TSTR) ---
        with eval_c:
            all_cols = list(df_real.columns)
            t_idx = all_cols.index(ml["target_column"]) if ml["target_column"] in all_cols else len(all_cols) - 1
            sel_target = st.selectbox("Target Column", all_cols, index=t_idx)
            if sel_target != ml["target_column"]:
                with st.spinner(f"Evaluating TSTR for '{sel_target}'..."):
                    ml = evaluate_ml_utility(df_real, df_synth, target_column=sel_target)
                    st.session_state.eval_results["ml_utility"] = ml

            st.caption(
                f"Task: {ml['task_type'].upper()} · Model: {ml['model_name']} · "
                "Measures downstream ML utility on held-out real data, not complete dataset quality."
            )

            ml_rows = []
            for k, v in ml["tstr_metrics"].items():
                trtr_v = ml["trtr_metrics"].get(k, "—")
                ret = f"{v / trtr_v:.1%}" if isinstance(trtr_v, (int, float)) and trtr_v > 0 else "—"
                ml_rows.append({
                    "Metric": k.replace("_", " ").upper(),
                    "TRTR (Real Baseline)": trtr_v,
                    "TSTR (Synthetic)": v,
                    "Retention": ret,
                })
            st.dataframe(pd.DataFrame(ml_rows), use_container_width=True, hide_index=True)

        # --- D. Dataset Comparison ---
        with eval_d:
            sel_col = st.selectbox("Feature to Inspect", list(df_real.columns))
            is_num = pd.api.types.is_numeric_dtype(df_real[sel_col]) and df_real[sel_col].nunique() > 5

            fig, ax = plt.subplots(figsize=(7.5, 3.4))
            if is_num:
                ax.hist(df_real[sel_col].dropna(), bins=28, alpha=0.55, color="#F0F0F0", edgecolor="#111111", label="Real", density=True)
                ax.hist(df_synth[sel_col].dropna(), bins=28, alpha=0.55, color="#777777", edgecolor="#111111", label="Synthetic", density=True)
                ax.set_xlabel(sel_col)
                ax.set_ylabel("Density")
            else:
                r_vc = df_real[sel_col].astype(str).value_counts(normalize=True).head(10)
                s_vc = df_synth[sel_col].astype(str).value_counts(normalize=True).head(10)
                cats = list(dict.fromkeys(list(r_vc.index) + list(s_vc.index)))[:10]
                x = np.arange(len(cats))
                w = 0.36
                ax.bar(x - w / 2, [r_vc.get(c, 0) for c in cats], w, label="Real", color="#F0F0F0")
                ax.bar(x + w / 2, [s_vc.get(c, 0) for c in cats], w, label="Synthetic", color="#666666")
                ax.set_xticks(x)
                ax.set_xticklabels(cats, rotation=30, ha="right", fontsize=8)
                ax.set_ylabel("Proportion")

            ax.legend(frameon=False, fontsize=9)
            ax.set_title(f"Real vs. Synthetic Distribution — {sel_col}", fontsize=10, color="#F0F0F0")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            col_meta = next((r for r in stat["column_results"] if r["column"] == sel_col), None)
            if col_meta:
                st.caption(f"Similarity: {col_meta['similarity']:.1%} · {col_meta['metric']}: {col_meta['metric_value']} · {col_meta['explanation']}")

        # --- E. Privacy Risk ---
        with eval_e:
            priv = res["privacy"]
            tier = _risk_label(priv["risk_level"])

            st.markdown(f"""
            <div class="sg-panel" style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <div style="font-size:13px; color:#F0F0F0; font-weight:600;">Preliminary Privacy Risk Indicator</div>
                    <div style="font-size:12px; color:#777777; margin-top:2px;">These checks indicate empirical proximity only and do not guarantee formal anonymity or differential privacy.</div>
                </div>
                <span class="sg-risk-tag">{tier}</span>
            </div>
            """, unsafe_allow_html=True)

            _meta_strip([
                ("Exact Duplicates", str(priv["exact_matches"]), f"{priv['exact_match_pct']}% of synthetic"),
                ("Min DCR", f"{priv['min_dcr']:.4f}", "Closest real record"),
                ("5th Pct DCR", f"{priv['dcr_5th_percentile']:.4f}", f"Mean: {priv['mean_dcr']:.4f}"),
                ("Mean NNDR", f"{priv['mean_nndr']:.4f}", "Nearest-neighbour ratio"),
                ("Memorization Flags", str(priv["memorization_count"]), "Low DCR & low NNDR"),
            ])

            col_hist, col_obs = st.columns([1.2, 1], gap="large")

            with col_hist:
                fig, ax = plt.subplots(figsize=(6, 3.2))
                ax.hist(priv["dcr_values"], bins=28, color="#B5B5B5", edgecolor="#111111")
                ax.set_xlabel("Normalized Euclidean Distance to Closest Real Record (DCR)")
                ax.set_ylabel("Count")
                ax.set_title("Distance to Closest Record (DCR) Distribution", fontsize=10, color="#F0F0F0")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.caption("Greater separation from 0.0 indicates lower near-duplicate exposure.")

            with col_obs:
                findings_html = "".join(f"<li style='margin-bottom:6px;'>{f}</li>" for f in priv["findings"])
                recs_html = "".join(f"<li style='margin-bottom:6px; color:#A0A0A0;'>{r}</li>" for r in priv["recommendations"])
                st.markdown(f"""
                <div class="sg-panel">
                    <div class="sg-panel-header">Observations</div>
                    <ul style="padding-left:16px; margin:0 0 14px 0; font-size:13px;">{findings_html}</ul>
                    <div class="sg-panel-header">Limitations & Guidance</div>
                    <ul style="padding-left:16px; margin:0; font-size:12px;">{recs_html}</ul>
                </div>
                """, unsafe_allow_html=True)


# =============================================================================
# 03. REPORT
# =============================================================================
with tab_report:

    if st.session_state.eval_results is None:
        st.info("Complete generation and evaluation to generate the report.")
    else:
        res = st.session_state.eval_results
        gc = st.session_state.gen_config

        report_md = generate_report(
            dataset_name=st.session_state.dataset_name or "Dataset",
            real_rows=len(st.session_state.df_real),
            synth_rows=len(st.session_state.df_synth),
            num_columns=len(st.session_state.df_real.columns),
            model_used=st.session_state.chosen_model,
            gen_config=gc,
            stat_results=res["statistical"],
            corr_results=res["correlation"],
            ml_results=res["ml_utility"],
            privacy_results=res["privacy"],
        )

        dl1, dl2, dl3 = st.columns(3, gap="medium")
        with dl1:
            st.download_button(
                "Download Synthetic CSV",
                data=st.session_state.df_synth.to_csv(index=False),
                file_name=f"synthetic_{st.session_state.dataset_name or 'data.csv'}",
                mime="text/csv",
                use_container_width=True,
            )
        with dl2:
            st.download_button(
                "Download Report (.md)",
                data=report_md,
                file_name="synthguard_report.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with dl3:
            summary_df = pd.DataFrame({
                "Metric": [
                    "Statistical Similarity",
                    "Correlation Fidelity",
                    "ML Utility Retention",
                    "Privacy Risk Indicator",
                    "Exact Duplicates",
                    "Min DCR",
                ],
                "Value": [
                    f"{res['statistical']['overall_score']:.3f}",
                    f"{res['correlation']['fidelity_score']:.3f}",
                    f"{res['ml_utility']['retention_score']:.3f}",
                    _risk_label(res["privacy"]["risk_level"]),
                    str(res["privacy"]["exact_matches"]),
                    f"{res['privacy']['min_dcr']:.4f}",
                ],
            })
            st.download_button(
                "Download Summary CSV",
                data=summary_df.to_csv(index=False),
                file_name="evaluation_summary.csv",
                mime="text/csv",
                use_container_width=True,
            )

        st.markdown("---")
        with st.container():
            st.markdown(report_md)
