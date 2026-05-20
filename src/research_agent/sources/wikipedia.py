"""Wikipedia API — fast, reliable factual baseline."""

from __future__ import annotations

import logging

import requests

from research_agent.sources import SearchResult

logger = logging.getLogger(__name__)

API_URL = "https://en.wikipedia.org/w/api.php"


def search_wikipedia(
    query: str,
    max_results: int = 3,
) -> list[SearchResult]:
    """Search Wikipedia for factual baseline information.

    Args:
        query: Search query.
        max_results: Maximum number of results.

    Returns:
        List of SearchResult objects.
    """
    results = []

    try:
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": max_results,
            "format": "json",
            "utf8": 1,
        }
        headers = {
            "User-Agent": "ResearchAgent/1.0 (local research tool)",
        }
        response = requests.get(API_URL, params=search_params, headers=headers, timeout=15)
        response.raise_for_status()
        search_data = response.json()

        pages = search_data.get("query", {}).get("search", [])
        if not pages:
            return results

        for page in pages:
            title = page.get("title", "")
            snippet = page.get("snippet", "")
            page_id = page.get("pageid", "")
            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"

            results.append(SearchResult(
                title=title,
                url=url,
                snippet=_clean_snippet(snippet),
                source_type="wikipedia",
                metadata={
                    "page_id": page_id,
                    "word_count": page.get("wordcount", 0),
                    "timestamp": page.get("timestamp", ""),
                },
                credibility_score=0.7,
            ))

    except requests.RequestException as e:
        logger.warning("Wikipedia search failed for query: %s (%s)", query, e)
    except Exception as e:
        logger.warning("Wikipedia unexpected error: %s (%s)", query, e)

    return results


def fetch_wikipedia_content(title: str) -> str:
    """Fetch full Wikipedia article content.

    Args:
        title: Article title.

    Returns:
        Article text content.
    """
    try:
        params = {
            "action": "query",
            "prop": "extracts",
            "titles": title,
            "explaintext": True,
            "format": "json",
            "utf8": 1,
        }
        headers = {
            "User-Agent": "ResearchAgent/1.0 (local research tool)",
        }
        response = requests.get(API_URL, params=params, headers=headers, timeout=15)
        response.raise_for_status()
        data = response.json()

        pages = data.get("query", {}).get("pages", {})
        for page in pages.values():
            return page.get("extract", "")

    except Exception as e:
        logger.warning("Failed to fetch Wikipedia content for %s: %s", title, e)

    return ""


def _clean_snippet(snippet: str) -> str:
    """Remove HTML tags from Wikipedia snippets."""
    import re
    return re.sub(r'<[^>]+>', '', snippet).strip()
