"""Question complexity classifier — rates questions 1-5 for adaptive depth."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


def classify_question(
    llm: Llama,
    question: str,
) -> dict:
    """Classify a question's complexity and return research parameters.

    Returns:
        {
            "complexity": 1-5,
            "depth": "quick" | "moderate" | "deep" | "comprehensive",
            "max_iterations": int,
            "max_sources": int,
            "reasoning": str,
        }
    """
    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("classify.j2")

    system_prompt = template.render(question=question)
    user_prompt = f"Classify this question: {question}"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=256,
        temperature=0.0,
    )

    return _parse_classification(response)


def _parse_classification(response: str) -> dict:
    """Parse the LLM's JSON classification response."""
    response = response.strip()

    json_start = response.find("{")
    json_end = response.rfind("}")
    if json_start != -1 and json_end != -1:
        response = response[json_start:json_end + 1]

    try:
        parsed = json.loads(response)
        complexity = max(1, min(5, int(parsed.get("complexity", 3))))
        depth_map = {1: "quick", 2: "moderate", 3: "deep", 4: "comprehensive", 5: "comprehensive"}
        return {
            "complexity": complexity,
            "depth": depth_map.get(complexity, "deep"),
            "max_iterations": {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}.get(complexity, 3),
            "max_sources": {1: 2, 2: 4, 3: 6, 4: 8, 5: 10}.get(complexity, 6),
            "reasoning": parsed.get("reasoning", ""),
        }
    except (json.JSONDecodeError, ValueError):
        return {
            "complexity": 3,
            "depth": "deep",
            "max_iterations": 3,
            "max_sources": 6,
            "reasoning": "Failed to parse classification, defaulting to moderate depth",
        }
