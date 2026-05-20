"""Local LLM interface via llama.cpp — re-exports from shared core."""

from core.model import load_model, query_model

__all__ = ["load_model", "query_model"]
