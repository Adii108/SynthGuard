"""
Module 2: Natural Language Requirement Interpretation.

This is a KEY GenAI component of SynthGuard.

It provides:
1. An LLM-based interpreter that uses prompt engineering to convert
   natural language requests into structured JSON generation configs.
2. A local fallback parser (rule-based) when no API key is available.

The LLM interprets user intent; it does NOT generate the data itself.
Actual data generation is done by CTGAN / TVAE in the generator module.
"""
import os
import re
import json
import difflib
from typing import List, Dict, Any, Optional


# ---------------------------------------------------------------------------
# Data class for the structured generation configuration
# ---------------------------------------------------------------------------
class GenerationConfig:
    """Structured output from interpreting a natural language request."""

    def __init__(
        self,
        num_records: int = 500,
        selected_model: str = "CTGAN",
        important_columns: Optional[List[str]] = None,
        target_column: Optional[str] = None,
        objective: str = "Generate realistic synthetic data",
        privacy_priority: str = "Standard",
        raw_prompt: str = "",
        reasoning: str = "",
        source: str = "fallback",
    ):
        self.num_records = num_records
        self.selected_model = selected_model
        self.important_columns = important_columns or []
        self.target_column = target_column
        self.objective = objective
        self.privacy_priority = privacy_priority
        self.raw_prompt = raw_prompt
        self.reasoning = reasoning
        self.source = source  # "llm" or "fallback"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_records": self.num_records,
            "selected_model": self.selected_model,
            "important_columns": self.important_columns,
            "target_column": self.target_column,
            "objective": self.objective,
            "privacy_priority": self.privacy_priority,
            "raw_prompt": self.raw_prompt,
            "reasoning": self.reasoning,
            "source": self.source,
        }


# ---------------------------------------------------------------------------
# Prompt template for the LLM
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a synthetic data configuration assistant for the SynthGuard platform.

Your job is to interpret a user's natural language request about generating synthetic
tabular data and convert it into a structured JSON configuration.

The dataset has the following columns: {columns}
The dataset currently has {row_count} rows.

IMPORTANT RULES:
1. Only output a single JSON object with no additional text or markdown formatting.
2. All column names in your output MUST come from the provided column list.
3. The selected_model must be one of: "CTGAN", "TVAE"
4. num_records must be a positive integer between 50 and 50000.
5. privacy_priority must be one of: "Standard", "High", "Balanced"
6. Do NOT generate data yourself — only produce the configuration.

Required JSON schema:
{{
    "num_records": <integer>,
    "selected_model": "CTGAN" or "TVAE",
    "important_columns": [<list of column names from the dataset>],
    "target_column": "<column name or null>",
    "objective": "<one-sentence description of the generation goal>",
    "privacy_priority": "Standard" or "High" or "Balanced",
    "reasoning": "<brief explanation of how you interpreted the request>"
}}"""

USER_PROMPT_TEMPLATE = """User request: {user_prompt}

Convert this request into the JSON configuration described in your instructions.
Output ONLY the JSON object."""


# ---------------------------------------------------------------------------
# LLM Interpreter (Gemini API via REST)
# ---------------------------------------------------------------------------
def interpret_with_llm(
    user_prompt: str,
    columns: List[str],
    row_count: int,
    api_key: Optional[str] = None,
) -> Optional[GenerationConfig]:
    """
    Call the Gemini API to interpret the user's natural language request
    into a structured GenerationConfig.

    Uses prompt engineering with a system prompt that constrains the LLM
    to output only valid JSON matching our schema.

    Returns None if the API call fails (so the caller can fall back).
    """
    key = api_key or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        return None

    try:
        import requests

        # Build the prompt
        system_text = SYSTEM_PROMPT.format(
            columns=columns,
            row_count=row_count,
        )
        user_text = USER_PROMPT_TEMPLATE.format(user_prompt=user_prompt)

        # Gemini API endpoint (v1beta, gemini-2.0-flash)
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={key}"

        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": system_text + "\n\n" + user_text}],
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 1024,
            },
        }

        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code != 200:
            return None

        # Extract the text content from the Gemini response
        result = resp.json()
        content_text = result["candidates"][0]["content"]["parts"][0]["text"]

        # Strip markdown code fences if present
        content_text = content_text.strip()
        if content_text.startswith("```"):
            # Remove ```json and trailing ```
            content_text = re.sub(r"^```(?:json)?\s*", "", content_text)
            content_text = re.sub(r"\s*```$", "", content_text)

        data = json.loads(content_text)

        # Validate the parsed config
        config = _validate_llm_output(data, columns, row_count, user_prompt)
        return config

    except Exception:
        return None


def _validate_llm_output(
    data: Dict, columns: List[str], row_count: int, raw_prompt: str
) -> GenerationConfig:
    """Validate and sanitize the LLM-generated JSON into a safe config."""
    # Number of records
    num_records = int(data.get("num_records", row_count))
    num_records = max(50, min(50000, num_records))

    # Model selection — only allow known models
    model = data.get("selected_model", "CTGAN")
    if model not in ("CTGAN", "TVAE"):
        model = "CTGAN"

    # Important columns — must exist in the actual dataset
    important = data.get("important_columns", [])
    important = [c for c in important if c in columns]
    if not important:
        important = columns[:min(4, len(columns))]

    # Target column
    target = data.get("target_column")
    if target and target not in columns:
        target = None

    # Privacy priority
    privacy = data.get("privacy_priority", "Standard")
    if privacy not in ("Standard", "High", "Balanced"):
        privacy = "Standard"

    return GenerationConfig(
        num_records=num_records,
        selected_model=model,
        important_columns=important,
        target_column=target,
        objective=data.get("objective", "Generate realistic synthetic data"),
        privacy_priority=privacy,
        raw_prompt=raw_prompt,
        reasoning=data.get("reasoning", "Interpreted via Gemini LLM."),
        source="llm",
    )


# ---------------------------------------------------------------------------
# Local fallback parser (rule-based, no API needed)
# ---------------------------------------------------------------------------
def interpret_locally(
    user_prompt: str,
    columns: List[str],
    row_count: int,
) -> GenerationConfig:
    """
    Rule-based parser that extracts generation parameters from natural
    language without calling any external API.

    This is the fallback when no LLM API key is configured.
    """
    prompt_lower = user_prompt.lower()

    # --- Extract number of records ---
    num_records = row_count
    num_match = re.search(
        r"(\d{2,6})\s*(?:records|rows|samples|entries|data\s*points)?",
        prompt_lower,
    )
    if num_match:
        extracted = int(num_match.group(1))
        if 50 <= extracted <= 50000:
            num_records = extracted

    if "double" in prompt_lower or "2x" in prompt_lower:
        num_records = min(50000, row_count * 2)
    elif "half" in prompt_lower:
        num_records = max(50, row_count // 2)

    # --- Model selection ---
    selected_model = "CTGAN"
    if any(w in prompt_lower for w in ["tvae", "variational", "autoencoder"]):
        selected_model = "TVAE"

    # --- Match important columns ---
    matched_columns = []
    col_map = {c.lower(): c for c in columns}
    for col_lower, actual in col_map.items():
        # Match column name or its underscore-to-space variant
        variants = [col_lower, col_lower.replace("_", " ")]
        for v in variants:
            if v in prompt_lower:
                matched_columns.append(actual)
                break

    # Fuzzy matching if few matches
    if len(matched_columns) < 2:
        words = re.findall(r"[a-zA-Z]{3,}", user_prompt)
        for w in words:
            close = difflib.get_close_matches(w.lower(), col_map.keys(), n=1, cutoff=0.8)
            if close:
                actual = col_map[close[0]]
                if actual not in matched_columns:
                    matched_columns.append(actual)

    if not matched_columns:
        matched_columns = columns[:min(4, len(columns))]

    # --- Target column ---
    target_column = None
    target_keywords = ["predict", "target", "classify", "attrition", "churn", "outcome", "label"]
    for col in columns:
        if col.lower() in prompt_lower:
            if any(kw in prompt_lower for kw in target_keywords):
                target_column = col
                break

    if not target_column:
        for col in columns:
            if col.lower() in ["attrition", "churn", "target", "label", "class", "outcome"]:
                target_column = col
                break
        if not target_column and columns:
            target_column = columns[-1]

    # --- Privacy priority ---
    if any(w in prompt_lower for w in ["privacy", "anonymize", "confidential", "sensitive"]):
        privacy = "High"
    elif any(w in prompt_lower for w in ["utility", "accuracy", "fidelity"]):
        privacy = "Balanced"
    else:
        privacy = "Standard"

    # --- Objective ---
    if "relationship" in prompt_lower or "correlation" in prompt_lower:
        objective = "Preserve multi-variable correlations and distributions"
    elif "ml" in prompt_lower or "train" in prompt_lower:
        objective = "Optimize synthetic data for ML model training"
    elif "privacy" in prompt_lower:
        objective = "Generate privacy-preserving synthetic records"
    else:
        objective = "Generate realistic synthetic data replicating statistical patterns"

    reasoning = (
        f"Parsed request for {num_records} rows using {selected_model}. "
        f"Key columns: {', '.join(matched_columns[:5])}. "
        f"Target: '{target_column}'. Privacy: '{privacy}'."
    )

    return GenerationConfig(
        num_records=num_records,
        selected_model=selected_model,
        important_columns=matched_columns,
        target_column=target_column,
        objective=objective,
        privacy_priority=privacy,
        raw_prompt=user_prompt,
        reasoning=reasoning,
        source="fallback",
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def interpret_request(
    user_prompt: str,
    columns: List[str],
    row_count: int,
    api_key: Optional[str] = None,
) -> GenerationConfig:
    """
    Interpret a natural language request into a GenerationConfig.

    Tries the LLM (Gemini API) first. Falls back to the local parser
    if no API key is set or if the API call fails.
    """
    if not user_prompt or not user_prompt.strip():
        return interpret_locally(
            "Generate realistic synthetic data", columns, row_count
        )

    # Try LLM first
    config = interpret_with_llm(user_prompt, columns, row_count, api_key)
    if config is not None:
        return config

    # Fallback to local parser
    return interpret_locally(user_prompt, columns, row_count)
