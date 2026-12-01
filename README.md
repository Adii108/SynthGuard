# SynthGuard

**GenAI-Based Synthetic Data Generation, Evaluation, and Privacy Risk Analysis**

SynthGuard is an academic Generative AI project that generates realistic synthetic tabular datasets from CSV files, evaluates their statistical similarity and machine learning utility, and performs preliminary privacy risk checks.

---

## Project Objective

Organizations often cannot share real-world datasets due to privacy and confidentiality concerns. SynthGuard demonstrates how Generative AI can address this problem using two distinct generative paradigms:

1. **Large Language Model (LLM) + Prompt Engineering**: Interprets the user's natural language requirements into a structured JSON generation configuration (number of records, preferred model, target column, important columns, privacy priority). The LLM **does not** generate the data itself.
2. **Tabular Generative Models (CTGAN & TVAE)**: Learn the statistical distributions and feature relationships of the real dataset and generate new synthetic records.

---

## Application Workflow

```
User Input / CSV Upload
        ↓
Dataset Profiling (schema, types, missing values, summary stats)
        ↓
Natural Language Requirements
        ↓
LLM Interpretation (Gemini API -> JSON config, with local fallback)
        ↓
Synthetic Data Generation (CTGAN or TVAE)
        ↓
Statistical Evaluation (KS Test, Wasserstein Distance, TVD)
        ↓
Correlation Preservation (Pearson matrices, MAE, Frobenius norm)
        ↓
ML Utility Evaluation (Train on Synthetic, Test on Real - TSTR vs TRTR)
        ↓
Privacy Risk Checks (Exact duplicates, DCR, NNDR)
        ↓
Final Evaluation Report (.md, .csv)
```

---

## Project Structure

```
SynthGuard/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── .env.example                    # Example environment file for API key
├── README.md                       # Project documentation
├── generate_sample_data.py         # Script to generate sample CSV datasets
│
├── modules/
│   ├── data_profiling.py           # Module 1: CSV validation & statistical profiling
│   ├── llm_interpreter.py          # Module 2: LLM prompt engineering + local fallback
│   ├── synthetic_generator.py      # Module 3: CTGAN & TVAE generative models
│   ├── statistical_evaluation.py   # Module 4: KS test, Wasserstein, TVD
│   ├── correlation_analysis.py     # Module 5: Correlation matrices & MAE
│   ├── ml_utility.py               # Module 6: TSTR & TRTR ML evaluation
│   ├── privacy_analysis.py         # Module 7: Duplicate, DCR, and NNDR checks
│   └── report_generator.py         # Module 8: Markdown evaluation report builder
│
├── utils/
│   ├── preprocessing.py            # Missing value imputation & type helpers
│   └── validation.py               # Input validation helpers
│
├── sample_data/                    # Sample CSV datasets for testing
│   ├── employee_attrition.csv
│   ├── customer_churn.csv
│   └── heart_disease.csv
│
└── outputs/                        # Directory for saved outputs
```

---

## Module Breakdown

- **`modules/data_profiling.py`**: Validates uploaded CSVs (`validate_csv`), automatically classifies numerical vs. categorical columns (`identify_column_types`), and computes missing value counts, unique counts, and descriptive statistics (`compute_profile`).
- **`modules/llm_interpreter.py`**: Uses prompt engineering (`SYSTEM_PROMPT`) with the Gemini API (`interpret_with_llm`) to convert natural language into a validated `GenerationConfig` JSON object. Includes a rule-based fallback (`interpret_locally`) when no API key is configured.
- **`modules/synthetic_generator.py`**: Implements `CTGANGenerator` (Mode-Specific Normalization using Variational Gaussian Mixtures + SVD latent projection) and `TVAEGenerator` (Encoder-Decoder neural network trained with reconstruction loss + KL divergence).
- **`modules/statistical_evaluation.py`**: Computes column-wise similarity using the two-sample Kolmogorov-Smirnov test and 1-Wasserstein distance for numerical columns, and Total Variation Distance (TVD) for categorical columns.
- **`modules/correlation_analysis.py`**: Computes Pearson correlation matrices for real and synthetic data, Mean Absolute Correlation Error (MAE), Frobenius norm difference, and identifies preserved vs. degraded feature pairs.
- **`modules/ml_utility.py`**: Implements Train on Synthetic, Test on Real (TSTR) and compares against a Train on Real, Test on Real (TRTR) baseline using Scikit-learn `RandomForestClassifier` / `RandomForestRegressor`.
- **`modules/privacy_analysis.py`**: Checks for exact row duplicates, Distance to Closest Record (DCR), and Nearest Neighbor Distance Ratio (NNDR) to flag potential memorization. Clearly notes that these are preliminary risk indicators, not formal privacy guarantees.
- **`modules/report_generator.py`**: Compiles all computed metrics into a structured Markdown evaluation report.

---

## Installation & Setup

### 1. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Optional)

Copy `.env.example` to `.env` and add your Google Gemini API key:

```bash
copy .env.example .env
```

Edit `.env`:
```
GEMINI_API_KEY=your_actual_api_key_here
```

> **Note:** If no API key is provided, SynthGuard automatically falls back to its built-in rule-based parser so the full workflow still runs.

### 4. Run the Application

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

---

## Limitations

1. **Empirical Privacy Checks**: Zero exact duplicates and high DCR do not guarantee formal differential privacy against linkage attacks.
2. **Rare Categories**: Low-frequency categories may have higher sampling variance in generated records.
3. **Evaluation Scope**: TSTR measures downstream ML utility on a single model family (Random Forest) and does not capture every aspect of data quality.
