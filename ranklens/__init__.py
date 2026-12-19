"""Offline retrieval regression analysis."""

from .analysis import compare
from .contract import read_study
from .fusion import fuse, rerank, rerank_window

__all__ = ["compare", "fuse", "read_study", "rerank", "rerank_window"]
__version__ = "1.1.0"
