"""Researcher: orchestrates plan → search → fetch → summarize for each sub-question."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model
from research_agent.chunker import chunk_text
from research_agent.config import Config
from research_agent.fetcher import fetch_content
from research_agent.planner import _get_template
from research_agent.searcher import SearchResult, search
from research_agent.session import Session, SourceFinding

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


class Researcher:
    """Orchestrates the research workflow."""

    def __init__(self, llm: Llama, config: Config, session: Session):
        self.llm = llm
        self.config = config
        self.session = session

    def run(self, progress_callback=None) -> Session:
        """Execute the full research workflow."""
        if self.session.status == "planning" and not self.session.sub_questions:
            self._generate_plan()

        self.session.advance_status("researching")
        self._save()

        next_idx = self.session.next_pending_index()
        while next_idx is not None:
            if progress_callback:
                progress_callback(next_idx, self.session.total_count())

            self._research_sub_question(next_idx)
            self._save()

            next_idx = self.session.next_pending_index()

        self.session.advance_status("completed")
        self._save()
        return self.session

    def _generate_plan(self):
        from research_agent.planner import generate_plan
        from research_agent.session import SubQuestionResult

        sub_questions = generate_plan(
            self.llm,
            self.session.topic,
            self.config.research.max_sub_questions,
        )
        self.session.sub_questions = sub_questions
        self.session.results = [SubQuestionResult(question=q) for q in sub_questions]

    def _research_sub_question(self, index: int):
        sub_question = self.session.sub_questions[index]
        self.session.mark_sub_question(index, "in_progress")
        logger.info("Researching: %s", sub_question)

        search_results = search(
            sub_question,
            web_results=self.config.search.web_results,
            arxiv_results=self.config.search.arxiv_results,
            semantic_scholar_results=self.config.search.semantic_scholar_results,
            wikipedia_results=self.config.search.wikipedia_results,
        )

        if not search_results:
            self.session.mark_sub_question(index, "failed", error="No search results found")
            return

        scored = self._score_relevance(search_results, sub_question)
        threshold = self.config.search.relevance_threshold
        selected = [r for r, score in scored if score >= threshold]
        selected = selected[:self.config.research.max_sources_per_question]

        for result in selected:
            finding = self._process_source(result, sub_question)
            if finding:
                self.session.mark_sub_question(index, "in_progress", finding=finding)
                self._save()

        completed_findings = self.session.results[index].findings
        if completed_findings:
            self.session.mark_sub_question(index, "completed")
        else:
            self.session.mark_sub_question(index, "failed", error="No usable findings")

    def _score_relevance(
        self, results: list[SearchResult], sub_question: str
    ) -> list[tuple[SearchResult, int]]:
        scored = []
        template = _get_template("relevance_score")

        for result in results:
            system_prompt = template.render(
                topic=self.session.topic,
                sub_question=sub_question,
                title=result.title,
                snippet=result.snippet,
            )
            user_prompt = f"Rate the relevance of: {result.title}"

            try:
                response = query_model(
                    llm=self.llm,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=16,
                    temperature=0.0,
                )
                score = int(response.strip()[0])
                if score < 1:
                    score = 1
                if score > 5:
                    score = 5
            except (ValueError, IndexError):
                score = 3

            scored.append((result, score))
            logger.debug("Scored '%s' as %d/5", result.title, score)

        return sorted(scored, key=lambda x: x[1], reverse=True)

    def _process_source(self, result: SearchResult, sub_question: str) -> SourceFinding | None:
        content = fetch_content(result.url, result.source_type)
        if content is None:
            return None

        chunks = chunk_text(
            content.full_text,
            chunk_size=self.config.research.chunk_size,
            chunk_overlap=self.config.research.chunk_overlap,
        )

        if not chunks:
            return None

        summaries = []
        template = _get_template("summarize")

        for chunk in chunks:
            system_prompt = template.render(
                sub_question=sub_question,
                source_title=content.title,
                source_url=content.url,
                content=chunk.text,
            )
            user_prompt = f"Summarize this excerpt from {content.title}"

            try:
                summary = query_model(
                    llm=self.llm,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    max_tokens=512,
                    temperature=0.3,
                )
                if summary.strip():
                    summaries.append(summary.strip())
            except Exception as e:
                logger.warning("Failed to summarize chunk: %s", e)
                time.sleep(1)

        if not summaries:
            return None

        combined_summary = "\n".join(summaries)

        return SourceFinding(
            source_title=content.title,
            source_url=content.url,
            source_type=result.source_type,
            summary=combined_summary,
            relevance_score=0,
        )

    def _save(self):
        session_dir = Path(self.config.session.directory)
        self.session.save(session_dir)
