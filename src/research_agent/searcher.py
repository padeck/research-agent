"""Search: DuckDuckGo web search + arxiv paper search."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import arxiv
from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source_type: str  # "web" or "arxiv"
    metadata: dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def search_web(query: str, max_results: int = 10) -> list[SearchResult]:
    """Search the web using DuckDuckGo."""
    results = []
    try:
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
        for item in raw:
            results.append(SearchResult(
                title=item.get("title", ""),
                url=item.get("href", ""),
                snippet=item.get("body", ""),
                source_type="web",
            ))
    except Exception:
        logger.warning("DuckDuckGo search failed for query: %s", query)

    return results


def search_arxiv(query: str, max_results: int = 5) -> list[SearchResult]:
    """Search academic papers using arxiv."""
    results = []
    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        for paper in search.results():
            results.append(SearchResult(
                title=paper.title,
                url=paper.entry_id,
                snippet=paper.summary[:500] if paper.summary else "",
                source_type="arxiv",
                metadata={
                    "authors": [a.name for a in paper.authors],
                    "published": paper.published.isoformat() if paper.published else None,
                    "pdf_url": paper.pdf_url,
                    "doi": paper.doi,
                    "categories": paper.categories,
                },
            ))
    except Exception:
        logger.warning("Arxiv search failed for query: %s", query)

    return results


def search(query: str, web_results: int = 10, arxiv_results: int = 5) -> list[SearchResult]:
    """Run both web and arxiv searches, return combined results."""
    web = search_web(query, max_results=web_results)
    papers = search_arxiv(query, max_results=arxiv_results)
    return web + papers
