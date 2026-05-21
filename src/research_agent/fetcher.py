"""Content fetcher: HTML and PDF extraction → common intermediate representation."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pymupdf
import requests
import trafilatura

logger = logging.getLogger(__name__)

# Cooldown between Reddit requests to be respectful of their servers
# and reduce risk of rate limiting or ToS issues
REDDIT_COOLDOWN_SECONDS = 3
_last_reddit_request = 0.0


def set_reddit_cooldown(seconds: float):
    """Set the cooldown between Reddit requests."""
    global REDDIT_COOLDOWN_SECONDS
    REDDIT_COOLDOWN_SECONDS = seconds


@dataclass
class Section:
    heading: str
    content: str


@dataclass
class ExtractedContent:
    title: str
    url: str
    content_type: str  # "html" or "pdf"
    sections: list[Section] = field(default_factory=list)
    body_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    raw_url: str = ""

    @property
    def full_text(self) -> str:
        if self.sections:
            return "\n\n".join(f"## {s.heading}\n{s.content}" for s in self.sections)
        return self.body_text


SKIPPED_DOMAINS = [
    "twitter.com", "x.com", "facebook.com",
    "instagram.com", "tiktok.com", "youtube.com",
]


def _is_reddit(url: str) -> bool:
    return "reddit.com" in url.lower() or "old.reddit.com" in url.lower()


def _is_skippable(url: str) -> bool:
    """Check if URL is from a domain that's hard to scrape."""
    url_lower = url.lower()
    return any(domain in url_lower for domain in SKIPPED_DOMAINS)


def _is_pdf(url: str, response: requests.Response | None = None) -> bool:
    if url.lower().endswith(".pdf"):
        return True
    if response:
        content_type = response.headers.get("Content-Type", "")
        if "application/pdf" in content_type:
            return True
    return False


def _is_arxiv_url(url: str) -> bool:
    return "arxiv.org" in url or "ar5iv" in url


def _download(url: str, timeout: int = 30) -> requests.Response | None:
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ResearchAgent/1.0)",
    }
    try:
        response = requests.get(url, headers=headers, timeout=timeout)
        response.raise_for_status()
        return response
    except Exception as e:
        logger.warning("Failed to download %s: %s", url, e)
        return None


def extract_reddit(url: str) -> ExtractedContent | None:
    """Extract Reddit post and comments via the JSON API.

    Note: This uses Reddit's unofficial JSON endpoint. For production use,
    consider using the official Reddit API (https://www.reddit.com/prefs/apps)
    to comply with Reddit's Terms of Service.
    """
    global _last_reddit_request

    # Enforce cooldown between Reddit requests
    now = time.time()
    time_since_last = now - _last_reddit_request
    if time_since_last < REDDIT_COOLDOWN_SECONDS:
        wait_time = REDDIT_COOLDOWN_SECONDS - time_since_last
        logger.debug("Reddit cooldown: waiting %.1f seconds", wait_time)
        time.sleep(wait_time)
    _last_reddit_request = time.time()
    json_url = url.rstrip("/") + ".json"
    try:
        response = requests.get(
            json_url,
            headers={"User-Agent": "ResearchAgent/1.0"},
            timeout=30,
        )
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        logger.warning("Failed to fetch Reddit JSON for %s: %s", url, e)
        return None

    if not data or len(data) < 2:
        return None

    post_data = data[0].get("data", {}).get("children", [{}])[0].get("data", {})
    comments_data = data[1].get("data", {}).get("children", [])

    title = post_data.get("title", "")
    selftext = post_data.get("selftext", "")
    author = post_data.get("author", "[deleted]")
    score = post_data.get("score", 0)
    num_comments = post_data.get("num_comments", 0)

    sections = []
    if selftext:
        sections.append(Section(heading="Post", content=selftext))

    comments_text = []
    for comment in comments_data[:50]:
        c_data = comment.get("data", {})
        if c_data.get("body") and c_data.get("body") not in ("[removed]", "[deleted]"):
            c_author = c_data.get("author", "[deleted]")
            c_score = c_data.get("score", 0)
            c_body = c_data.get("body", "")
            comments_text.append(f"**{c_author}** (score: {c_score}): {c_body}")

    if comments_text:
        sections.append(Section(heading="Comments", content="\n\n---\n\n".join(comments_text)))

    body_text = f"## {title}\n\n**Author:** {author} | **Score:** {score} | **Comments:** {num_comments}\n\n{selftext}"
    if comments_text:
        body_text += "\n\n## Comments\n\n" + "\n\n---\n\n".join(comments_text)

    return ExtractedContent(
        title=title,
        url=url,
        content_type="reddit",
        sections=sections,
        body_text=body_text.strip(),
        metadata={
            "author": author,
            "score": score,
            "num_comments": num_comments,
        },
    )


def extract_html(url: str, response: requests.Response | None = None) -> ExtractedContent | None:
    """Extract clean text from an HTML page using trafilatura."""
    if response is None:
        response = _download(url)
    if response is None:
        return None

    try:
        downloaded = trafilatura.extract(
            response.text,
            include_comments=False,
            include_tables=True,
            include_formatting=True,
        )
        if not downloaded:
            logger.warning("Trafilatura returned empty result for %s", url)
            return None

        metadata = trafilatura.extract_metadata(response.text)
        title = metadata.title if metadata else ""

        sections = []
        section_pattern = re.compile(r"(?:^|\n)(#{1,3})\s+(.+?)\n", re.MULTILINE)
        for match in section_pattern.finditer(downloaded):
            heading = match.group(2).strip()
            start = match.end()
            next_match = section_pattern.search(downloaded, start)
            end = next_match.start() if next_match else len(downloaded)
            content = downloaded[start:end].strip()
            if content:
                sections.append(Section(heading=heading, content=content))

        return ExtractedContent(
            title=title or urlparse(url).netloc,
            url=url,
            content_type="html",
            sections=sections,
            body_text=downloaded.strip(),
            metadata={
                "author": metadata.author if metadata else None,
                "date": metadata.date if metadata else None,
            },
        )
    except Exception as e:
        logger.warning("Failed to extract HTML from %s: %s", url, e)
        return None


def extract_pdf(url: str, response: requests.Response | None = None) -> ExtractedContent | None:
    """Extract text from a PDF using PyMuPDF."""
    pdf_data = None
    if response is not None:
        pdf_data = response.content
    else:
        downloaded = _download(url)
        if downloaded:
            pdf_data = downloaded.content

    if pdf_data is None:
        return None

    try:
        doc = pymupdf.open(stream=pdf_data, filetype="pdf")
        sections = []
        full_text_parts = []

        for page in doc:
            text = page.get_text()
            full_text_parts.append(text)

            lines = text.split("\n")
            current_heading = None
            current_content = []

            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue

                if len(stripped) < 80 and stripped.isupper():
                    if current_heading and current_content:
                        sections.append(Section(
                            heading=current_heading,
                            content="\n".join(current_content),
                        ))
                    current_heading = stripped
                    current_content = []
                else:
                    current_content.append(stripped)

            if current_heading and current_content:
                sections.append(Section(
                    heading=current_heading,
                    content="\n".join(current_content),
                ))

        title = doc.metadata.get("title", "") if doc.metadata else ""
        if not title:
            title = Path(urlparse(url).path).stem or "Untitled PDF"

        return ExtractedContent(
            title=title,
            url=url,
            content_type="pdf",
            sections=sections,
            body_text="\n\n".join(full_text_parts).strip(),
            metadata={
                "author": doc.metadata.get("author") if doc.metadata else None,
                "pages": len(doc),
            },
        )
    except Exception as e:
        logger.warning("Failed to extract PDF from %s: %s", url, e)
        return None


def fetch_content(url: str, source_type: str = "web") -> ExtractedContent | None:
    """Fetch and extract content from a URL, routing to the right extractor."""
    if _is_reddit(url):
        return extract_reddit(url)

    if source_type == "arxiv" and "pdf_url" not in url:
        arxiv_id = url.split("/")[-1].split("v")[0]
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
        return extract_pdf(pdf_url)

    response = _download(url)
    if response is None:
        return None

    if _is_pdf(url, response):
        return extract_pdf(url, response)

    return extract_html(url, response)
