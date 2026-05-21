"""Evidence gathering and gap detection for QA research."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model
from research_agent.chunker import chunk_text
from research_agent.config import Config
from research_agent.fetcher import fetch_content
from research_agent.searcher import SearchResult, search
from research_agent.source_selector import SourcePlan
from research_agent.recency import is_time_sensitive
from research_agent.context import ContextInfo

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass
class Evidence:
    source_title: str
    source_url: str
    source_type: str
    summary: str
    relevance_score: int
    key_claims: list[str] = field(default_factory=list)
    supports_answer: bool = True


@dataclass
class EvidenceSet:
    question: str
    evidences: list[Evidence] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    iteration: int = 0

    @property
    def source_count(self) -> int:
        return len(self.evidences)

    @property
    def all_claims(self) -> list[str]:
        claims = []
        for e in self.evidences:
            claims.extend(e.key_claims)
        return claims


def generate_sub_queries(
    llm: Llama,
    question: str,
    existing_evidence: EvidenceSet | None = None,
    max_queries: int = 3,
    context: ContextInfo | None = None,
) -> list[str]:
    """Generate targeted sub-queries to find evidence for the question."""
    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("plan_evidence.j2")

    existing_context = ""
    if existing_evidence and existing_evidence.evidences:
        claims = existing_evidence.all_claims
        existing_context = "\n".join(f"- {c}" for c in claims[:20])

    version_context = ""
    if context and context.is_versioned_topic:
        version_context = f"\nIMPORTANT: The current version/state is: {context.current_version}"
        if context.key_context:
            version_context += f"\nContext: {context.key_context}"
        version_context += "\nAll search queries MUST include this version/state."

    system_prompt = template.render(
        question=question,
        existing_context=existing_context,
        version_context=version_context,
        max_queries=max_queries,
    )
    user_prompt = f"Generate search queries for: {question}"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=512,
        temperature=0.3,
    )

    return _parse_queries(response)


def _parse_queries(response: str) -> list[str]:
    """Parse LLM response into a list of search queries."""
    response = response.strip()

    json_start = response.find("[")
    json_end = response.rfind("]")
    if json_start != -1 and json_end != -1:
        try:
            parsed = json.loads(response[json_start:json_end + 1])
            if isinstance(parsed, list):
                queries = [str(q).strip() for q in parsed if str(q).strip()]
                return _clean_queries(queries)
        except json.JSONDecodeError:
            pass

    queries = []
    for line in response.split("\n"):
        line = line.strip().lstrip("-*0123456789. ")
        if line and len(line) > 5:
            queries.append(line)

    return _clean_queries(queries[:10])


def _clean_queries(queries: list[str]) -> list[str]:
    """Clean and filter queries: remove prefixes, strip quotes, reject outdated ones."""
    cleaned = []
    current_year = 2026
    old_years = {"2023", "2024", "2025"}

    for q in queries:
        # Remove surrounding quotes first
        q = q.strip("\"'")
        # Remove "query 1:", "query 2", "1.", "- ", etc.
        q = re.sub(r"^(query\s*\d+\s*[:\-]?\s*)", "", q, flags=re.IGNORECASE).strip()
        q = re.sub(r"^(query\s*\d+)\s+", "", q, flags=re.IGNORECASE).strip()
        # Remove leading/trailing brackets
        q = q.strip("[]")

        if not q or len(q) < 3:
            continue

        # Reject queries that reference old years (likely outdated)
        year_matches = re.findall(r"\b(20\d{2})\b", q)
        if any(y in old_years for y in year_matches):
            logger.debug("  Rejected outdated query: %s", q)
            continue

        cleaned.append(q)

    return cleaned


def gather_evidence(
    llm: Llama,
    query: str,
    config: Config,
    max_sources: int = 5,
    source_plan: SourcePlan | None = None,
    context: ContextInfo | None = None,
) -> EvidenceSet:
    """Search, fetch, score, and summarize evidence for a query."""
    evidence_set = EvidenceSet(question=query)

    sources = source_plan.selected_sources if source_plan else None
    time_sensitive = source_plan.time_sensitive if source_plan else is_time_sensitive(query)

    search_query = query
    if context and context.is_versioned_topic and context.current_version:
        search_query = f"{query} {context.current_version}"

    logger.debug("  Searching: %s (sources: %s)", search_query, sources)
    search_results = search(
        search_query,
        web_results=config.search.web_results,
        arxiv_results=config.search.arxiv_results,
        semantic_scholar_results=config.search.semantic_scholar_results,
        wikipedia_results=config.search.wikipedia_results,
        sources=sources,
        time_sensitive=time_sensitive,
    )

    logger.debug("  Found %d raw results", len(search_results))

    if not search_results:
        logger.debug("  No results found")
        return evidence_set

    logger.debug("  Scoring relevance for %d results...", len(search_results))
    scored = _score_relevance(llm, query, search_results)
    threshold = config.search.relevance_threshold
    selected = [r for r, score in scored if score >= threshold]

    if time_sensitive:
        from research_agent.recency import compute_recency_score
        selected = [
            r for r in selected
            if compute_recency_score({"metadata": r.metadata}, query) >= 0.5
        ]
        logger.debug("  Filtered to %d recent sources (time-sensitive query)", len(selected))

    selected = selected[:max_sources]

    logger.debug("  Selected %d sources above threshold %d", len(selected), threshold)
    for r, score in scored[:5]:
        logger.debug("    [%d/5] %s", score, r.title[:60])

    for result in selected:
        evidence = _extract_evidence(llm, query, result, config)
        if evidence:
            evidence_set.evidences.append(evidence)

    return evidence_set


def _score_relevance(
    llm: Llama,
    question: str,
    results: list[SearchResult],
) -> list[tuple[SearchResult, int]]:
    """Score search results for relevance to the question."""
    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("relevance_score.j2")

    scored = []
    for result in results:
        system_prompt = template.render(
            question=question,
            title=result.title,
            snippet=result.snippet,
        )
        user_prompt = f"Rate relevance of: {result.title}"

        try:
            response = query_model(
                llm=llm,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=16,
                temperature=0.0,
            )
            score = int(response.strip()[0])
            score = max(1, min(5, score))
        except (ValueError, IndexError):
            score = 3

        scored.append((result, score))

    return sorted(scored, key=lambda x: x[1], reverse=True)


def _extract_evidence(
    llm: Llama,
    question: str,
    result: SearchResult,
    config: Config,
) -> Evidence | None:
    """Fetch content, chunk, summarize, and extract key claims."""
    content = fetch_content(result.url, result.source_type)
    if content is None:
        return None

    chunks = chunk_text(
        content.full_text,
        chunk_size=config.research.chunk_size,
        chunk_overlap=config.research.chunk_overlap,
    )

    if not chunks:
        return None

    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    summarize_template = env.get_template("summarize.j2")
    claims_template = env.get_template("extract_claims.j2")

    summaries = []
    all_claims = []

    for chunk in chunks[:5]:
        summarize_prompt = summarize_template.render(
            question=question,
            source_title=content.title,
            source_url=content.url,
            content=chunk.text,
        )
        try:
            summary = query_model(
                llm=llm,
                system_prompt=summarize_prompt,
                user_prompt=f"Summarize relevant information from {content.title}",
                max_tokens=512,
                temperature=0.3,
            )
            if summary.strip():
                summaries.append(summary.strip())
        except Exception:
            pass

        claims_prompt = claims_template.render(
            question=question,
            content=chunk.text,
        )
        try:
            claims_response = query_model(
                llm=llm,
                system_prompt=claims_prompt,
                user_prompt="Extract key claims",
                max_tokens=256,
                temperature=0.0,
            )
            claims = _parse_claims(claims_response)
            all_claims.extend(claims)
        except Exception:
            pass

    if not summaries:
        return None

    return Evidence(
        source_title=content.title,
        source_url=content.url,
        source_type=result.source_type,
        summary="\n".join(summaries),
        relevance_score=0,
        key_claims=all_claims[:10],
    )


def _parse_claims(response: str) -> list[str]:
    """Parse extracted claims from LLM response."""
    claims = []
    for line in response.split("\n"):
        line = line.strip().lstrip("-*0123456789. ")
        if line and len(line) > 10:
            claims.append(line)
    return claims


def detect_gaps(
    llm: Llama,
    question: str,
    evidence_set: EvidenceSet,
) -> list[str]:
    """Identify what's still missing to answer the question thoroughly."""
    if not evidence_set.evidences:
        return ["No evidence gathered yet"]

    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("evaluate_gaps.j2")

    evidence_summary = ""
    for e in evidence_set.evidences:
        evidence_summary += f"\nSource: {e.source_title}\n"
        evidence_summary += f"Claims: {'; '.join(e.key_claims[:5])}\n"

    system_prompt = template.render(
        question=question,
        evidence_summary=evidence_summary,
    )
    user_prompt = "What gaps remain in the evidence?"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=512,
        temperature=0.3,
    )

    return _parse_gaps(response)


def _parse_gaps(response: str) -> list[str]:
    """Parse gap analysis into a list of missing pieces."""
    gaps = []
    for line in response.split("\n"):
        line = line.strip().lstrip("-*0123456789. ")
        if line and len(line) > 5:
            gaps.append(line)
    return gaps[:5]
