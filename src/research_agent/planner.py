"""Research planner: breaks a topic into sub-questions."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


def _get_template(name: str) -> str:
    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template(f"{name}.j2")
    return template


def generate_plan(
    llm: Llama,
    topic: str,
    max_sub_questions: int = 5,
) -> list[str]:
    """Generate a research plan by breaking a topic into sub-questions."""
    template = _get_template("plan")
    system_prompt = template.render(
        topic=topic,
        max_sub_questions=max_sub_questions,
    )

    user_prompt = f"Generate a research plan for: {topic}"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=2048,
        temperature=0.5,
    )

    sub_questions = _parse_plan_response(response)

    if not sub_questions:
        logger.warning("LLM returned empty plan, falling back to single question")
        sub_questions = [topic]

    return sub_questions[:max_sub_questions]


def _parse_plan_response(response: str) -> list[str]:
    """Parse the LLM's JSON array response into a list of sub-questions."""
    response = response.strip()

    json_match = response.find("[")
    if json_match != -1:
        response = response[json_match:]

    json_end = response.rfind("]")
    if json_end != -1:
        response = response[:json_end + 1]

    try:
        parsed = json.loads(response)
        if isinstance(parsed, list):
            return [str(q).strip() for q in parsed if str(q).strip()]
    except json.JSONDecodeError:
        logger.warning("Failed to parse plan response as JSON: %s", response[:200])

    lines = [line.strip() for line in response.split("\n") if line.strip()]
    cleaned = []
    for line in lines:
        line = line.lstrip("-*0123456789. ")
        if line:
            cleaned.append(line)

    return cleaned
