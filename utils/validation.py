"""
Validation utilities for SynthGuard.

Simple functions to validate inputs before processing.
"""


def validate_positive_int(value, name="value", min_val=1, max_val=100000):
    """Ensure a value is a positive integer within bounds."""
    try:
        val = int(value)
        if val < min_val:
            return min_val
        if val > max_val:
            return max_val
        return val
    except (ValueError, TypeError):
        return min_val


def validate_column_selection(columns, available_columns):
    """Ensure selected columns exist in the dataset."""
    return [c for c in columns if c in available_columns]
