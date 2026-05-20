"""Source abstractions for research agent."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source_type: str  # "web", "arxiv", "semanticscholar", "wikipedia", "pubmed"
    metadata: dict[str, Any] = field(default_factory=dict)
    credibility_score: float = 0.5  # 0.0 - 1.0

    def is_junk(self) -> bool:
        return False


@dataclass
class SourcePlugin:
    name: str
    search: Any  # callable(query, max_results) -> list[SearchResult]
    fetch: Any | None = None  # optional custom fetcher
