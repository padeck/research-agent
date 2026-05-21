"""Search: DuckDuckGo web search + academic sources + Wikipedia."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from dataclasses import dataclass, field
from typing import Any

import arxiv
from ddgs import DDGS

from research_agent.sources import SearchResult
from research_agent.sources.semantic_scholar import search_semantic_scholar
from research_agent.sources.wikipedia import search_wikipedia
from research_agent.recency import is_time_sensitive

logger = logging.getLogger(__name__)

JUNK_DOMAINS = [
    "dict.cc", "leo.org", "dict.leo.org", "collinsdictionary.com",
    "dict.cc", "dict.tu-chemnitz.de", "pons.com", "langenscheidt.com",
    "bab.la", "reverso.net", "wordreference.com",
]

JUNK_PATTERNS = [
    r"übersetzung", r"translation", r"dictionary", r"definition",
    r"meaning of", r"translate",
]


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    source_type: str
    metadata: dict[str, Any] = field(default_factory=dict)
    credibility_score: float = 0.5

    def is_junk(self) -> bool:
        url_lower = self.url.lower()
        for domain in JUNK_DOMAINS:
            if domain in url_lower:
                return True
        text = (self.title + " " + self.snippet).lower()
        for pattern in JUNK_PATTERNS:
            if re.search(pattern, text):
                return True
        return False


def _filter_results(results: list[SearchResult]) -> list[SearchResult]:
    filtered = [r for r in results if not r.is_junk()]
    if len(filtered) < len(results):
        logger.info("Filtered out %d junk results", len(results) - len(filtered))
    return filtered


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
                credibility_score=0.4,
            ))
    except Exception as e:
        logger.warning("DuckDuckGo search failed for query: %s (%s)", query, e)

    return _filter_results(results)


def _simplify_query(query: str) -> str:
    stop_words = {"what", "are", "the", "is", "of", "in", "and", "how", "does", "do",
                  "have", "has", "been", "to", "for", "on", "with", "by", "from",
                  "that", "which", "this", "these", "those", "can", "could", "would",
                  "should", "will", "may", "might", "must", "about", "into", "through",
                  "during", "before", "after", "above", "below", "between", "under",
                  "again", "further", "then", "once", "here", "there", "when", "where",
                  "why", "all", "each", "few", "more", "most", "other", "some", "such",
                  "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very"}
    words = re.findall(r'\b\w+\b', query.lower())
    keywords = [w for w in words if w not in stop_words and len(w) > 2]
    return " ".join(keywords)


def search_arxiv(query: str, max_results: int = 5) -> list[SearchResult]:
    """Search academic papers using arxiv."""
    results = []
    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        for paper in client.results(search):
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
                credibility_score=0.6,
            ))
    except arxiv.HTTPError as e:
        logger.warning("Arxiv rate limited (HTTP %d) for query: %s", e.status, query)
    except Exception as e:
        logger.warning("Arxiv search failed for query: %s (%s)", query, e)

    return results


def search(
    query: str,
    web_results: int = 10,
    arxiv_results: int = 5,
    semantic_scholar_results: int = 5,
    wikipedia_results: int = 3,
    sources: list[str] | None = None,
    time_sensitive: bool = False,
) -> list[SearchResult]:
    """Run searches across selected sources, return combined results sorted by credibility.

    Args:
        query: Search query.
        web_results: Number of DuckDuckGo results.
        arxiv_results: Number of arxiv results.
        semantic_scholar_results: Number of Semantic Scholar results.
        wikipedia_results: Number of Wikipedia results.
        sources: List of sources to search. If None, searches all.
    """
    if sources is None:
        sources = ["web", "arxiv", "semanticscholar", "wikipedia"]

    all_results = []

    if "web" in sources:
        web_query = query
        if time_sensitive:
            current_year = datetime.now(timezone.utc).year
            web_query = f"{query} {current_year}"
        web = search_web(web_query, max_results=web_results)
        all_results.extend(web)

        if len(web) < 2:
            simple = _simplify_query(query)
            if simple != query.lower():
                logger.info("Too few web results, retrying with simplified query: %s", simple)
                all_results.extend(search_web(simple, max_results=web_results))

    if "arxiv" in sources:
        papers = search_arxiv(query, max_results=arxiv_results)
        all_results.extend(papers)

    if "semanticscholar" in sources:
        year_range = (2023, 2026) if time_sensitive else None
        scholar = search_semantic_scholar(
            query,
            max_results=semantic_scholar_results,
            year_range=year_range,
        )
        all_results.extend(scholar)

    if "wikipedia" in sources:
        wiki = search_wikipedia(query, max_results=wikipedia_results)
        all_results.extend(wiki)

    all_results.sort(key=lambda r: r.credibility_score, reverse=True)

    seen_urls = set()
    unique_results = []
    for r in all_results:
        if r.url not in seen_urls:
            seen_urls.add(r.url)
            unique_results.append(r)

    return unique_results
