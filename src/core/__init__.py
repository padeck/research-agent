"""Shared model loading via llama.cpp for all agents."""

from .model import load_model, query_model

__all__ = ["load_model", "query_model"]
