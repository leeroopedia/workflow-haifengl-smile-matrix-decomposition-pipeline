"""Utility functions."""

from .validation import (
    validate_square,
    validate_symmetric,
    validate_positive_definite,
    validate_dimensions_match,
)
from .display import (
    format_matrix,
    summary,
)

__all__ = [
    "validate_square",
    "validate_symmetric",
    "validate_positive_definite",
    "validate_dimensions_match",
    "format_matrix",
    "summary",
]
