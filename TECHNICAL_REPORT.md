# SynthGuard: Technical Report

**GenAI-Based Synthetic Tabular Data Generation, Evaluation, and Privacy Risk Analysis**

---

## 1. Abstract

Organizations frequently need to share, test, or train machine learning models on tabular datasets containing sensitive personal, financial, or medical records. Direct sharing of raw datasets poses confidentiality and regulatory risks, whereas naive anonymization (such as removing direct identifiers) often fails to prevent linkage attacks or breaks multivariate statistical relationships.

**SynthGuard** is an end-to-end Python and Streamlit application that addresses this challenge by combining two complementary Generative AI paradigms:
1. **Large Language Model (LLM) Intent Interpretation**: Translates natural language user requirements into a validated, structured JSON generation configuration using prompt engineering, with a deterministic rule-based fallback when no external API key is configured.
2. **Tabular Generative Modeling (`CTGAN` and `TVAE`)**: Learns the underlying marginal distributions and inter-feature dependencies of an uploaded CSV dataset and synthesizes new artificial records.

Once synthetic data is generated, SynthGuard evaluates it across three dimensions: **Statistical & Correlation Fidelity**, **Downstream Machine Learning Utility** (Train on Synthetic, Test on Real — TSTR), and **Preliminary Privacy Risk Indicators** (exact duplicate detection, Distance to Closest Record, and Nearest Neighbor Distance Ratio), compiling all computed results into a downloadable audit report.

---

## 2. Project Objectives

SynthGuard is designed around the following functional objectives:
1. **Dataset Ingestion & Profiling**: Accept arbitrary structured CSV datasets, validate schema integrity, automatically separate numerical and categorical features, and compute missingness and descriptive statistics without mutating the original dataset.
2. **Natural Language Configuration**: Allow users to specify generation goals (record count, model preference, key columns, target column, privacy posture) in plain English and convert that intent into a validated JSON specification.
3. **Tabular Data Synthesis**: Train generative models (`CTGAN` or `TVAE`) on the real dataset and sample realistic synthetic records while preserving column names and data types.
4. **Quantitative Fidelity Evaluation**: Measure column-wise marginal distribution similarity and pairwise correlation preservation.
5. **Downstream ML Utility Benchmarking**: Measure whether models trained exclusively on synthetic data generalize to held-out real data (TSTR) relative to a real-data baseline (TRTR).
6. **Empirical Privacy Risk Analysis**: Detect exact row duplicates, near-duplicates, and potential memorization signatures while clearly communicating that empirical checks are preliminary indicators rather than formal privacy guarantees.
7. **Automated Reporting**: Export the synthetic CSV, evaluation summary CSV, and structured Markdown evaluation report.

---

## 3. Generative AI Fundamentals Demonstrated

A central design principle of SynthGuard is maintaining a **clear architectural separation** between language understanding and tabular data synthesis:

| GenAI Component | Role in SynthGuard | Why This Separation Matters |
| :--- | :--- | :--- |
| **LLM (Gemini API) + Prompt Engineering** | Interprets natural language requirements into a structured `GenerationConfig` JSON object. | LLMs excel at semantic parsing and parameter extraction, but are unreliable and inefficient for generating thousands of statistically calibrated tabular rows directly. |
| **Tabular Generative Models (`CTGAN` / `TVAE`)** | Learn numerical/categorical distributions and joint dependencies from the real CSV and sample synthetic records. | Dedicated tabular generative models learn empirical modes, correlations, and conditional structure directly from data. |

### 3.1 Prompt Engineering and Structured Output
In `modules/llm_interpreter.py`, `SYSTEM_PROMPT` instructs the Gemini model (`gemini-2.0-flash` via the REST `generateContent` endpoint) to act as a configuration assistant and **emit only a single JSON object** conforming to a strict schema (`num_records`, `selected_model`, `important_columns`, `target_column`, `objective`, `privacy_priority`, `reasoning`).
- **Low-temperature decoding** (`temperature: 0.2`) reduces output variance.
- **Schema & safety validation** (`_validate_llm_output()`) clamps `num_records` to `[50, 50000]`, restricts `selected_model` to `("CTGAN", "TVAE")`, filters `important_columns` and `target_column` against the actual dataset columns, and never executes any LLM-generated code or shell commands.
- **Graceful Fallback**: If `GEMINI_API_KEY` is absent or the API request fails, `interpret_locally()` extracts the same configuration using regex patterns, keyword rules, and `difflib` fuzzy column matching.

### 3.2 CTGAN (`CTGANGenerator`)
Tabular data contains mixed types (multimodal continuous distributions, skewed integers, and discrete categories) that standard Gaussian assumptions handle poorly. In `modules/synthetic_generator.py`, `CTGANGenerator` implements:
1. **Mode-Specific Normalization (VGM)**: Fits a `BayesianGaussianMixture` (Dirichlet process prior) on each numerical column (`_fit_numerical_vgm()`). Each scalar value is represented by a one-hot component indicator plus a normalized within-mode scalar:
   $$\text{scalar} = \text{clip}\left(\frac{x - \mu_k}{4\sigma_k}, -0.99, 0.99\right)$$
2. **Categorical One-Hot Encoding**: Encodes categorical columns into binary indicator vectors.
3. **Latent Manifold Projection**: Applies Singular Value Decomposition (SVD) on the centered encoded matrix $X$ to extract principal latent directions ($V_{\text{proj}}$) and singular-value scales ($S_{\text{scale}}$). During `sample()`, standard normal noise $z \sim \mathcal{N}(0, I)$ is projected back into the encoded space, modes/categories are sampled via softmax probabilities, and continuous values are inverted back to original scales and integer/float types.

### 3.3 TVAE (`TVAEGenerator`)
`TVAEGenerator` implements a Tabular Variational Autoencoder from scratch in NumPy:
1. **Preprocessing (`_prepare_data()`)**: Z-score normalizes numerical columns and one-hot encodes categorical columns.
2. **Encoder–Decoder Architecture**:
   - **Encoder**: Maps input $x$ through a ReLU hidden layer to latent distribution parameters $\mu$ and $\log \sigma^2$.
   - **Reparameterization Trick**: Samples $z = \mu + \epsilon \odot \sigma$ where $\epsilon \sim \mathcal{N}(0, I)$, enabling gradient flow through stochastic sampling.
   - **Decoder**: Reconstructs $\hat{x}$ from $z$ through a ReLU hidden layer and linear output layer.
3. **Training Objective (ELBO)**: Mini-batch stochastic gradient descent minimizes combined reconstruction error and KL divergence against the standard normal prior $\mathcal{N}(0, I)$, with gradient clipping to `[-1.0, 1.0]`.
4. **Sampling**: Draws $z \sim \mathcal{N}(0, I)$, passes it through the trained decoder, clips numerical outputs to observed `[min, max]` bounds, and samples categories via softmax.

---

## 4. System Architecture & Workflow

```mermaid
flowchart TD
    A["CSV Upload / Sample Dataset"] --> B["Module 1: Validation & Profiling\n(modules/data_profiling.py)"]
    B --> C["Module 2: NL Requirement Input\n(modules/llm_interpreter.py)"]
    C -->|"GEMINI_API_KEY present"| D["Gemini API (JSON Config)"]
    C -->|"No key / API fallback"| E["Local Rule-Based Parser"]
    D --> F["Validated GenerationConfig"]
    E --> F
    F --> G["Module 3: Tabular Synthesis\nCTGANGenerator / TVAEGenerator"]
    G --> H["Synthetic DataFrame"]
    H --> I["Module 4: Statistical Similarity\n(KS Test, Wasserstein, TVD)"]
    H --> J["Module 5: Correlation Analysis\n(Pearson Matrix, MAE, Frobenius)"]
    H --> K["Module 6: ML Utility (TSTR vs TRTR)\n(RandomForest Classifier / Regressor)"]
    H --> L["Module 7: Privacy Risk Checks\n(Exact Duplicates, DCR, NNDR)"]
    I --> M["Module 8: Report Generator\n(Markdown & CSV Exports)"]
    J --> M
    K --> M
    L --> M
```

---

## 5. Technology Stack

Defined in `requirements.txt`:

| Library | Version Constraint | Purpose |
| :--- | :--- | :--- |
| `streamlit` | `>=1.35.0` | Single-workspace web UI, session state management, file upload/download |
| `pandas` | `>=2.0.0` | Tabular data manipulation, CSV I/O, descriptive statistics |
| `numpy` | `>=1.24.0` | Numerical arrays, SVD projection, TVAE neural network forward/backward passes |
| `scikit-learn` | `>=1.3.0` | `BayesianGaussianMixture`, `RandomForestClassifier/Regressor`, `OneHotEncoder`, `NearestNeighbors`, `MinMaxScaler`, evaluation metrics |
| `scipy` | `>=1.11.0` | Two-sample Kolmogorov-Smirnov test (`ks_2samp`), 1-Wasserstein distance (`wasserstein_distance`) |
| `matplotlib` | `>=3.7.0` | Monochrome distribution histograms, bar charts, DCR histograms |
| `seaborn` | `>=0.12.0` | Monochrome correlation heatmaps (`cmap="Greys"`) |
| `requests` | `>=2.31.0` | REST API calls to Google Gemini (`generativelanguage.googleapis.com`) |
| `python-dotenv` | `>=1.0.0` | Loading `GEMINI_API_KEY` from `.env` |

---

## 6. Codebase Structure & Module Reference

```
SynthGuard/
├── app.py                          # Main Streamlit single-workspace application
├── requirements.txt                # Python dependencies
├── .env.example                    # Template for GEMINI_API_KEY
├── .streamlit/config.toml          # Monochromatic dark theme & server config
├── generate_sample_data.py         # Generates 3 benchmark CSVs in data/
├── README.md                       # Setup and usage guide
├── TECHNICAL_REPORT.md             # This technical report
├── modules/
│   ├── __init__.py
│   ├── data_profiling.py           # Module 1: CSV validation & profiling
│   ├── llm_interpreter.py          # Module 2: Gemini LLM + local fallback parser
│   ├── synthetic_generator.py      # Module 3: CTGANGenerator & TVAEGenerator
│   ├── statistical_evaluation.py   # Module 4: KS, Wasserstein, TVD evaluation
│   ├── correlation_analysis.py     # Module 5: Pearson correlation comparison
│   ├── ml_utility.py               # Module 6: TSTR vs TRTR evaluation
│   ├── privacy_analysis.py         # Module 7: Duplicates, DCR, NNDR checks
│   └── report_generator.py         # Module 8: Markdown report synthesis
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py            # Non-destructive missing value imputation
│   └── validation.py               # Bounds & column selection helpers
├── sample_data/                    # Included CSV datasets for testing
│   ├── employee_attrition.csv      # 600 rows, 7 columns
│   ├── customer_churn.csv          # 500 rows, 7 columns
│   └── heart_disease.csv           # 400 rows, 8 columns
└── outputs/                        # Output directory
```

### Key Functions by Module

- **`modules/data_profiling.py`**:
  - `validate_csv(file_or_path)` → `(is_valid, df, errors, warnings)`: Checks parseability, non-empty shape, minimum 10 rows and 2 columns, all-null columns, >80% missing warnings, and constant columns.
  - `identify_column_types(df)` → `(numerical, categorical)`: Classifies columns using `pd.api.types.is_numeric_dtype`.
  - `compute_profile(df)` → `dict`: Computes row/column counts, memory usage, duplicate rows, missing cell statistics, per-column summaries, and `df.describe()`.

- **`modules/llm_interpreter.py`**:
  - `GenerationConfig`: Holds `num_records`, `selected_model`, `important_columns`, `target_column`, `objective`, `privacy_priority`, `raw_prompt`, `reasoning`, and `source` (`"llm"` or `"fallback"`).
  - `interpret_with_llm(...)`: Sends `SYSTEM_PROMPT` + `USER_PROMPT_TEMPLATE` to `gemini-2.0-flash`, strips markdown fences, parses JSON, and validates via `_validate_llm_output()`.
  - `interpret_locally(...)`: Extracts record count, model choice, matching columns, target column, and privacy priority deterministically.
  - `interpret_request(...)`: Orchestrates LLM interpretation with automatic fallback.

- **`modules/synthetic_generator.py`**:
  - `BaseGenerator`: Shared type inference (`_infer_types`) and non-mutating median/mode imputation (`_fill_missing`).
  - `CTGANGenerator`: `fit()` and `sample()` using VGM + SVD projection.
  - `TVAEGenerator`: `fit()` and `sample()` using NumPy VAE with mini-batch SGD.
  - `get_generator(model_name, random_state)`: Factory returning the requested generator.

- **`modules/statistical_evaluation.py`**:
  - `evaluate_statistical_similarity(df_real, df_synth)`: Computes column-wise similarity scores and an overall mean score, plus qualitative insights.

- **`modules/correlation_analysis.py`**:
  - `evaluate_correlation(df_real, df_synth)`: Encodes categoricals consistently, computes Pearson correlation matrices, upper-triangle MAE, Frobenius norm difference, and top preserved/degraded feature pairs.

- **`modules/ml_utility.py`**:
  - `evaluate_ml_utility(df_real, df_synth, target_column, random_state)`: Splits real data 50/50 into `real_train` and `real_test`, preprocesses numerical and one-hot categorical features via `ColumnTransformer`, and trains `RandomForestClassifier` or `RandomForestRegressor` under both **TSTR** and **TRTR**.

- **`modules/privacy_analysis.py`**:
  - `evaluate_privacy(df_real, df_synth)`: Computes exact row matches via tuple hashing, MinMax-normalized `NearestNeighbors` distances (DCR and NNDR), memorization flags, and risk tier (`Low Observed Risk`, `Moderate Caution Required`, `Elevated Privacy Risk`).

- **`modules/report_generator.py`**:
  - `generate_report(...)`: Formats all computed metrics, tables, and caveats into a Markdown audit report.

- **`utils/preprocessing.py` & `utils/validation.py`**:
  - `fill_missing_values(df)`, `safe_numeric_convert(series)`, `validate_positive_int(...)`, `validate_column_selection(...)`.

---

## 7. Evaluation & Privacy Methodology

### 7.1 Statistical Similarity
- **Numerical Columns** ($>5$ unique numeric values):
  - **Kolmogorov-Smirnov (KS) Statistic** $D \in [0, 1]$: Maximum absolute difference between empirical CDFs of real and synthetic values. Similarity score $= 1 - D$.
  - **1-Wasserstein Distance**: Earth Mover's Distance between distributions, alongside a standard-deviation-normalized variant.
- **Categorical Columns**:
  - **Total Variation Distance (TVD)**:
    $$\text{TVD} = \frac{1}{2}\sum_{c} |p_{\text{real}}(c) - p_{\text{synth}}(c)|$$
    Similarity score $= 1 - \text{TVD}$.

### 7.2 Correlation Preservation
- Computes Pearson correlation matrices $R_{\text{real}}$ and $R_{\text{synth}}$ across all common columns (categoricals label-encoded with identical mappings).
- **Mean Absolute Error (MAE)**: Mean of $|R_{\text{real}}(i,j) - R_{\text{synth}}(i,j)|$ over the upper triangle ($i < j$).
- **Correlation Fidelity Score**: $1 - \text{MAE}$.
- **Frobenius Norm Difference**: $\|R_{\text{real}} - R_{\text{synth}}\|_F$.

### 7.3 Machine Learning Utility (TSTR vs. TRTR)
- **Classification** (categorical or $\le 10$ unique numeric target values): Accuracy, Precision, Recall, F1-score (`binary` or `weighted`). Retention score $= \text{F1}_{\text{TSTR}} / \max(0.01, \text{F1}_{\text{TRTR}})$.
- **Regression** ($>10$ unique numeric target values): $R^2$, RMSE, MAE. Retention score $= R^2_{\text{TSTR}} / \max(0.01, R^2_{\text{TRTR}})$ when $R^2_{\text{TRTR}} > 0$.

### 7.4 Privacy Risk Indicators
- **Exact Duplicates**: Count and percentage of synthetic rows matching any real row across all common columns.
- **Distance to Closest Record (DCR)**: Euclidean distance $d_1$ from each synthetic record to its nearest real record in `[0, 1]` MinMax-scaled feature space. Reports `min_dcr`, `mean_dcr`, and `dcr_5th_percentile`.
- **Nearest Neighbor Distance Ratio (NNDR)**: Ratio $d_1 / d_2$ (closest real neighbor divided by second-closest real neighbor). Records with `dcr < 0.05` and `nndr < 0.20` are flagged as potential memorization outliers.
- **Risk Classification**:
  - `HIGH` (`Elevated Privacy Risk`): Exact match rate $> 5\%$ or memorization flags $> 5\%$ of synthetic rows.
  - `MODERATE` (`Moderate Caution Required`): Exact match rate $> 0.5\%$, `p5_dcr < 0.05`, or any memorization flags.
  - `LOW` (`Low Observed Risk`): Otherwise.

---

## 8. User Interface Design (`app.py`)

`app.py` implements a single-workspace Streamlit application using a monochromatic dark palette (`#111111` primary background, `#191919` secondary panels, `#303030` borders, `#F0F0F0` primary text, `#A0A0A0`/`#777777` muted text) and three horizontal tabs:
1. **`01. DATA & SYNTHESIS`**: CSV upload / reference dataset loader, compact metadata strip, expandable Data Preview / Column Profiling / Descriptive Statistics, and two-column Natural Language Planning + LLM Interpretation Preview + Model Generation controls.
2. **`02. EVALUATION & PRIVACY`**: Evaluation summary strip and 5 sub-tabs (`A. Statistical Similarity`, `B. Correlation Preservation`, `C. ML Utility (TSTR)` with interactive target column selector, `D. Dataset Comparison`, `E. Privacy Risk`).
3. **`03. REPORT`**: Download buttons for Synthetic CSV, Markdown Report (`.md`), and Summary CSV, plus the rendered report preview.

Session state preserves `df_real`, `profile`, `gen_config`, `df_synth`, `chosen_model`, `gen_time`, and `eval_results` across tab switches without resetting intermediate results.

---

## 9. Empirical Verification Results

The complete pipeline was verified programmatically across all three included datasets (`epochs=15`, `random_state=42`, `150` synthetic rows) as well as via `streamlit.testing.v1.AppTest`:

| Dataset | Model | Statistical Similarity | Correlation Fidelity | ML Utility Retention | Privacy Risk Tier |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `employee_attrition.csv` (600 rows, target: `Attrition`) | `CTGAN` | `0.853` | `0.911` | `1.000` | `Moderate Caution Required` |
| `employee_attrition.csv` (600 rows, target: `Attrition`) | `TVAE` | `0.800` | `0.837` | `1.000` | `Moderate Caution Required` |
| `customer_churn.csv` (500 rows, target: `Churn`) | `CTGAN` | `0.866` | `0.850` | `0.971` | `Low Observed Risk` |
| `customer_churn.csv` (500 rows, target: `Churn`) | `TVAE` | `0.807` | `0.855` | `0.563` | `Moderate Caution Required` |
| `heart_disease.csv` (400 rows, target: `target`) | `CTGAN` | `0.890` | `0.913` | `0.764` | `Moderate Caution Required` |
| `heart_disease.csv` (400 rows, target: `target`) | `TVAE` | `0.769` | `0.782` | `0.841` | `Low Observed Risk` |

`AppTest` confirmed end-to-end execution of initial rendering, reference dataset loading (`600` rows), requirement interpretation, CTGAN generation, and evaluation/privacy computation with zero exceptions.

---

## 10. Limitations & Future Scope

1. **Empirical Privacy vs. Formal Differential Privacy**: Passing duplicate and DCR/NNDR checks does not constitute $(\epsilon, \delta)$-differential privacy or guarantee immunity against auxiliary linkage attacks.
2. **High-Cardinality & Text Columns**: Both `CTGANGenerator` and `TVAEGenerator` one-hot encode categorical columns, which is best suited for low-to-moderate cardinality categoricals rather than free-form text or unique IDs.
3. **Single ML Model Family**: TSTR evaluation uses `RandomForestClassifier` / `RandomForestRegressor` as a representative benchmark and does not test all possible downstream model families.
4. **Future Enhancements**: Integrating differentially private SGD (DP-SGD), supporting conditional sampling constraints directly in the generator, and adding multi-table relational synthesis.

---

## 11. Setup & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Configure Gemini API key
copy .env.example .env
# Set GEMINI_API_KEY in .env

# 3. Run the application
streamlit run app.py
```
