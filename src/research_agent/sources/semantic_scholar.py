"""Semantic Scholar API — covers all academic fields, free, no API key required."""

from __future__ import annotations

import logging
from typing import Any

import requests

from research_agent.sources import SearchResult

logger = logging.getLogger(__name__)

API_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
DEFAULT_FIELDS = "title,abstract,authors,year,venue,citationCount,externalIds,url"

# Optional: set SEMANTIC_SCHOLAR_API_KEY env var for higher rate limit
API_KEY = __import__("os").environ.get("SEMANTIC_SCHOLAR_API_KEY")


def search_semantic_scholar(
    query: str,
    max_results: int = 5,
    year_range: tuple[int, int] | None = None,
    min_citations: int = 0,
) -> list[SearchResult]:
    """Search academic papers using Semantic Scholar API.

    Args:
        query: Search query.
        max_results: Maximum number of results (max 100 per request).
        year_range: Optional (start_year, end_year) filter.
        min_citations: Minimum citation count filter.

    Returns:
        List of SearchResult objects.
    """
    results = []
    params = {
        "query": query,
        "limit": min(max_results, 100),
        "fields": DEFAULT_FIELDS,
    }

    if year_range:
        params["year"] = f"{year_range[0]}-{year_range[1]}"

    try:
        headers = {}
        if API_KEY:
            headers["x-api-key"] = API_KEY

        response = requests.get(API_URL, params=params, headers=headers, timeout=30)
        if response.status_code == 429:
            logger.warning("Semantic Scholar rate limited, retrying after delay")
            import time
            time.sleep(5)
            response = requests.get(API_URL, params=params, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()

        for paper in data.get("data", []):
            citation_count = paper.get("citationCount", 0)
            if citation_count < min_citations:
                continue

            abstract = paper.get("abstract") or ""
            venue = paper.get("venue") or ""
            year = paper.get("year")
            authors = [a.get("name", "") for a in paper.get("authors", [])]

            url = paper.get("url", "")
            external_ids = paper.get("externalIds", {}) or {}
            doi = external_ids.get("DOI", "")
            arxiv_id = external_ids.get("ArXiv", "")
            pubmed_id = external_ids.get("PubMed", "")

            if arxiv_id:
                url = f"https://arxiv.org/abs/{arxiv_id}"
            elif doi:
                url = f"https://doi.org/{doi}"

            credibility = _compute_credibility(citation_count, venue, year)

            results.append(SearchResult(
                title=paper.get("title", ""),
                url=url,
                snippet=abstract[:500] if abstract else "",
                source_type="semanticscholar",
                metadata={
                    "authors": authors,
                    "year": year,
                    "venue": venue,
                    "citation_count": citation_count,
                    "doi": doi,
                    "arxiv_id": arxiv_id,
                    "pubmed_id": pubmed_id,
                },
                credibility_score=credibility,
            ))

    except requests.RequestException as e:
        logger.warning("Semantic Scholar search failed for query: %s (%s)", query, e)
    except Exception as e:
        logger.warning("Semantic Scholar unexpected error: %s (%s)", query, e)

    return results


def _compute_credibility(citations: int, venue: str, year: int | None) -> float:
    """Compute a rough credibility score based on citations and venue."""
    score = 0.3  # baseline

    if citations >= 100:
        score += 0.3
    elif citations >= 50:
        score += 0.25
    elif citations >= 20:
        score += 0.2
    elif citations >= 5:
        score += 0.15
    elif citations >= 1:
        score += 0.1

    prestigious_venues = [
        "nature", "science", "cell", "lancet", "nejm", "bmj",
        "nips", "neurips", "icml", "acl", "cvpr", "eccv", "iccv",
        "aaai", "ijcai", "kdd", "sigir", "www",
    ]
    venue_lower = venue.lower()
    if any(v in venue_lower for v in prestigious_venues):
        score += 0.2
    elif venue:
        score += 0.1

    if year and year >= 2020:
        score += 0.05

    return min(1.0, score)
