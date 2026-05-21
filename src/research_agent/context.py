"""Context discovery — identify current state/version/date before researching."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model
from research_agent.searcher import search_web

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass
class ContextInfo:
    current_version: str = ""
    current_date: str = ""
    key_context: str = ""
    search_refinement: str = ""
    is_versioned_topic: bool = False


def discover_context(llm: Llama, question: str) -> ContextInfo:
    """Determine if the question is about a versioned/timed topic and find current state."""
    logger.info("Analyzing question for version/patch context...")

    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("discover_context.j2")

    system_prompt = template.render(question=question)
    user_prompt = f"Discover context for: {question}"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=256,
        temperature=0.0,
    )

    parsed = _parse_context(response)
    logger.info("Initial assessment: versioned=%s, version=%s",
               parsed.is_versioned_topic, parsed.current_version or "unknown")

    if parsed.is_versioned_topic:
        logger.info("Searching web for current version: %s", parsed.search_refinement)
        web_results = search_web(
            f"{parsed.search_refinement} current version patch 2025 2026",
            max_results=3,
        )
        logger.info("Found %d web results for version lookup", len(web_results))
        if web_results:
            context_text = "\n".join(
                f"{r.title}: {r.snippet[:200]}" for r in web_results[:2]
            )
            refined = _refine_context(llm, question, context_text, parsed)
            if refined:
                logger.info("Refined version: %s", refined.current_version)
                return refined

    return parsed


def _parse_context(response: str) -> ContextInfo:
    """Parse the LLM's context discovery response."""
    response = response.strip()

    json_start = response.find("{")
    json_end = response.rfind("}")
    if json_start != -1 and json_end != -1:
        try:
            parsed = json.loads(response[json_start:json_end + 1])
            return ContextInfo(
                current_version=parsed.get("current_version", ""),
                current_date=parsed.get("current_date", ""),
                key_context=parsed.get("key_context", ""),
                search_refinement=parsed.get("search_refinement", ""),
                is_versioned_topic=parsed.get("is_versioned_topic", False),
            )
        except json.JSONDecodeError:
            pass

    return ContextInfo()


def _refine_context(
    llm: Llama,
    question: str,
    web_context: str,
    initial: ContextInfo,
) -> ContextInfo:
    """Refine context based on web search results."""
    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("refine_context.j2")

    system_prompt = template.render(
        question=question,
        web_context=web_context,
        initial_version=initial.current_version,
    )
    user_prompt = "Refine the context based on web results"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=256,
        temperature=0.0,
    )

    return _parse_context(response)
