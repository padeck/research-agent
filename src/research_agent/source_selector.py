"""Source selector — picks relevant sources based on question type."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"

ALL_SOURCES = ["web", "wikipedia", "arxiv", "semanticscholar", "reddit"]

SOURCE_DESCRIPTIONS = {
    "web": "General web search (news, blogs, articles, forums)",
    "wikipedia": "Factual baseline, historical context, definitions",
    "arxiv": "Academic papers (CS, physics, math, stats, biology)",
    "semanticscholar": "Academic papers (all fields, with citation counts)",
    "reddit": "Community discussions, opinions, real-world experiences",
}


@dataclass
class SourcePlan:
    selected_sources: list[str]
    reasoning: str
    question_type: str
    academic: bool = False
    factual: bool = False
    community: bool = False
    current_events: bool = False
    time_sensitive: bool = False


def select_sources(llm: Llama, question: str) -> SourcePlan:
    """Analyze the question and select the most relevant sources."""
    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("select_sources.j2")

    system_prompt = template.render(
        question=question,
        sources=SOURCE_DESCRIPTIONS,
    )
    user_prompt = f"Select sources for: {question}"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=256,
        temperature=0.0,
    )

    return _parse_source_plan(response)


def _parse_source_plan(response: str) -> SourcePlan:
    """Parse the LLM's source selection response."""
    response = response.strip()

    json_start = response.find("{")
    json_end = response.rfind("}")
    if json_start != -1 and json_end != -1:
        try:
            parsed = json.loads(response[json_start:json_end + 1])
            selected = parsed.get("sources", [])
            if isinstance(selected, list):
                selected = [s.lower() for s in selected if s.lower() in ALL_SOURCES]

            return SourcePlan(
                selected_sources=selected if selected else ["web", "wikipedia"],
                reasoning=parsed.get("reasoning", ""),
                question_type=parsed.get("question_type", "general"),
                academic=parsed.get("academic", False),
                factual=parsed.get("factual", False),
                community=parsed.get("community", False),
                current_events=parsed.get("current_events", False),
                time_sensitive=parsed.get("time_sensitive", False),
            )
        except json.JSONDecodeError:
            pass

    return SourcePlan(
        selected_sources=["web", "wikipedia"],
        reasoning="Failed to parse, defaulting to web + wikipedia",
        question_type="general",
    )
