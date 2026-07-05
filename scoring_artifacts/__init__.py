"""Isolating scoring-method effects from prompt-format effects in LLM evaluation.

The package is intentionally small and dependency-free (standard library only)
so every reported number can be reproduced offline and defended line by line.
"""

__all__ = ["scorers", "dataset", "analysis"]
__version__ = "0.1.0"
