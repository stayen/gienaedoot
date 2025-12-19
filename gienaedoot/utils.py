"""
Utility functions for gienaedoot.
"""

import re
import sys
from typing import List, Optional


def validate_category_name(name: str) -> bool:
    """
    Validate category name is alphanumeric.
    
    Args:
        name: Category name to validate
    
    Returns:
        True if valid
    """
    return bool(re.match(r'^[a-zA-Z0-9]+$', name))


def normalize_categories(categories: List[str]) -> List[str]:
    """
    Normalize category names to lowercase.
    
    Args:
        categories: List of category names
    
    Returns:
        Normalized list
    """
    return [c.lower() for c in categories]


def check_category_conflicts(categories: List[str]) -> Optional[str]:
    """
    Check for conflicting categories.
    
    Args:
        categories: List of categories
    
    Returns:
        Error message if conflict found, None otherwise
    """
    categories = normalize_categories(categories)
    
    if "spam" in categories and "ham" in categories:
        return "Categories 'spam' and 'ham' are mutually exclusive"
    
    return None


def eprint(*args, **kwargs):
    """Print to stderr."""
    print(*args, file=sys.stderr, **kwargs)


def format_confidence(confidence: dict) -> str:
    """
    Format confidence dict as string.
    
    Args:
        confidence: Dict of category -> probability
    
    Returns:
        Formatted string like "spam:0.95, ham:0.05"
    """
    parts = [f"{k}:{v:.6f}" for k, v in sorted(confidence.items())]
    return ", ".join(parts)


def parse_confidence(confidence_str: str) -> dict:
    """
    Parse confidence string to dict.
    
    Args:
        confidence_str: String like "spam:0.95, ham:0.05"
    
    Returns:
        Dict of category -> probability
    """
    result = {}
    
    for part in confidence_str.split(","):
        part = part.strip()
        if ":" in part:
            cat, prob = part.split(":", 1)
            try:
                result[cat.strip()] = float(prob.strip())
            except ValueError:
                pass
    
    return result


class GieNaeDootError(Exception):
    """Base exception for gienaedoot."""
    pass


class ConfigurationError(GieNaeDootError):
    """Configuration error."""
    pass


class ClassificationError(GieNaeDootError):
    """Classification error."""
    pass


class TrainingError(GieNaeDootError):
    """Training error."""
    pass


class ParseError(GieNaeDootError):
    """Email parsing error."""
    pass
