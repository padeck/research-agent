"""Recency detection and time-aware search."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


def is_time_sensitive(question: str) -> bool:
    """Check if a question is about recent/latest developments."""
    time_keywords = [
        "latest", "recent", "new", "current", "now", "today",
        "this year", "2024", "2025", "2026", "upcoming",
        "just announced", "breaking", "trending",
    ]
    question_lower = question.lower()
    return any(kw in question_lower for kw in time_keywords)


def is_realtime(question: str) -> bool:
    """Check if a question expects real-time/live data."""
    realtime_keywords = [
        "right now", "at this moment", "live", "currently happening",
        "what is happening", "what's happening", "as we speak",
        "this minute", "this second",
    ]
    question_lower = question.lower()
    return any(kw in question_lower for kw in realtime_keywords)


def extract_recency_info(text: str) -> dict:
    """Extract date information from text."""
    year_pattern = re.compile(r"\b(20\d{2})\b")
    years = [int(y) for y in year_pattern.findall(text)]

    date_pattern = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
    dates = date_pattern.findall(text)

    current_year = datetime.now(timezone.utc).year
    max_year = max(years) if years else None
    is_recent = max_year and max_year >= current_year - 1

    return {
        "years_found": sorted(set(years), reverse=True)[:5],
        "dates_found": dates[:5],
        "most_recent_year": max_year,
        "is_recent": bool(is_recent),
    }


def compute_recency_score(source: dict, question: str) -> float:
    """Compute a recency score (0.0 - 1.0) for a source relative to the question."""
    if not is_time_sensitive(question):
        return 0.5  # recency doesn't matter for non-time-sensitive questions

    metadata = source.get("metadata", {})
    year = metadata.get("year")
    published = metadata.get("published")
    date = metadata.get("date")

    current_year = datetime.now(timezone.utc).year

    if year:
        age = current_year - year
        if age == 0:
            return 1.0
        elif age == 1:
            return 0.85
        elif age == 2:
            return 0.7
        elif age <= 5:
            return 0.5
        else:
            return 0.2

    if published or date:
        date_str = published or date
        try:
            pub_date = datetime.fromisoformat(str(date_str).replace("Z", "+00:00"))
            age_years = (datetime.now(timezone.utc) - pub_date).days / 365.0
            if age_years < 0.5:
                return 1.0
            elif age_years < 1:
                return 0.85
            elif age_years < 2:
                return 0.7
            elif age_years < 5:
                return 0.5
            else:
                return 0.2
        except (ValueError, TypeError):
            pass

    return 0.5  # unknown date, neutral score


def add_recency_to_answer(question: str, sources: list[dict]) -> str:
    """Generate a recency note for the answer."""
    if not is_time_sensitive(question):
        return ""

    current_year = datetime.now(timezone.utc).year
    years = []
    for s in sources:
        metadata = s.get("metadata", {})
        year = metadata.get("year")
        if year:
            years.append(year)

    if not years:
        return (
            f"\n\n**Note on recency:** This answer is based on available sources. "
            f"Specific publication dates were not available for all sources. "
            f"Verify with the latest sources for time-sensitive information."
        )

    max_year = max(years)
    min_year = min(years)

    if max_year >= current_year:
        return (
            f"\n\n**Note on recency:** Sources span {min_year}–{max_year}. "
            f"The most recent sources are from {max_year}, which is current."
        )
    elif max_year == current_year - 1:
        return (
            f"\n\n**Note on recency:** Sources span {min_year}–{max_year}. "
            f"The most recent sources are from {max_year} (last year). "
            f"Newer developments may have occurred since."
        )
    else:
        return (
            f"\n\n**Note on recency:** Sources span {min_year}–{max_year}. "
            f"The most recent sources are from {max_year}. "
            f"Information may be outdated for this time-sensitive topic."
        )
