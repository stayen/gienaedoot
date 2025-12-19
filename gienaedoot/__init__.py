"""
Gie Nae Doot - Adaptive Email Classification System

A Python-based email classification system using recursive Bayesian estimation,
inspired by the defunct DSPAM project.

Usage:
    cat email.in | gienaedoot > email.out
    gienaedoot --train --category spam --user user@example.com < email.in
    gienaedoot --expire 90 --user user@example.com
    gienaedoot --export --format yaml --range "2025-01-01" "2025-01-31"
"""

__version__ = "1.0.0"
__author__ = "Gie Nae Doot Project"

from .classifier import BayesianClassifier
from .database import Database
from .email_parser import EmailParser
from .tokenizer import Tokenizer

__all__ = [
    "BayesianClassifier",
    "Database", 
    "EmailParser",
    "Tokenizer",
    "__version__",
]
