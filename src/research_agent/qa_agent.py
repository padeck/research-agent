"""QA Agent: adaptive research orchestrator for question answering."""

from __future__ import annotations

import logging
from pathlib import Path

from llama_cpp import Llama

from research_agent.answer import Answer, synthesize_answer
from research_agent.complexity import classify_question
from research_agent.config import Config
from research_agent.context import ContextInfo, discover_context
from research_agent.evidence import EvidenceSet, detect_gaps, gather_evidence, generate_sub_queries
from research_agent.session import Session
from research_agent.source_selector import SourcePlan, select_sources

logger = logging.getLogger(__name__)


class QAAgent:
    """Adaptive QA research agent that iteratively gathers evidence to answer questions."""

    def __init__(self, llm: Llama, config: Config, question: str):
        self.llm = llm
        self.config = config
        self.question = question
        self.evidence_set = EvidenceSet(question=question)
        self.complexity = None
        self.source_plan = None
        self.context = ContextInfo()
        self.session = None

    def run(self, progress_callback=None) -> Answer:
        """Execute the full QA research workflow."""
        self._create_session()

        logger.info("=" * 60)
        logger.info("STAGE 1: Classifying question complexity")
        logger.info("Question: %s", self.question)

        if progress_callback:
            progress_callback("classifying", 0, 0)

        self.complexity = classify_question(self.llm, self.question)
        logger.info(
            "Result: complexity=%d/5, depth=%s, max_iterations=%d, max_sources=%d",
            self.complexity["complexity"],
            self.complexity["depth"],
            self.complexity["max_iterations"],
            self.complexity["max_sources"],
        )

        logger.info("=" * 60)
        logger.info("STAGE 2: Selecting relevant sources")

        self.source_plan = select_sources(self.llm, self.question)
        logger.info(
            "Result: sources=%s, type=%s, time_sensitive=%s",
            self.source_plan.selected_sources,
            self.source_plan.question_type,
            self.source_plan.time_sensitive,
        )
        logger.info("Reasoning: %s", self.source_plan.reasoning)

        logger.info("=" * 60)
        logger.info("STAGE 3: Discovering context (version/patch detection)")

        self.context = discover_context(self.llm, self.question)
        if self.context.is_versioned_topic:
            logger.info(
                "Result: VERSIONED TOPIC — current=%s",
                self.context.current_version,
            )
            logger.info("Context: %s", self.context.key_context)
            logger.info("Search refinement: %s", self.context.search_refinement)
        else:
            logger.info("Result: not a versioned topic")

        logger.info("=" * 60)
        logger.info("STAGE 4: Iterative research (%d max iterations)", self.complexity["max_iterations"])

        max_iterations = self.complexity["max_iterations"]
        max_sources = self.complexity["max_sources"]

        for iteration in range(1, max_iterations + 1):
            self.evidence_set.iteration = iteration
            logger.info("-" * 40)
            logger.info("ITERATION %d/%d — evidence so far: %d sources",
                       iteration, max_iterations, len(self.evidence_set.evidences))

            if progress_callback:
                progress_callback(
                    f"researching (iteration {iteration}/{max_iterations})",
                    iteration,
                    max_iterations,
                )

            if iteration == 1:
                logger.info("Generating initial search queries...")
                sub_queries = generate_sub_queries(
                    self.llm,
                    self.question,
                    max_queries=3,
                    context=self.context,
                )
                logger.info("Generated %d queries: %s", len(sub_queries), sub_queries)
            else:
                logger.info("Detecting evidence gaps...")
                gaps = detect_gaps(self.llm, self.question, self.evidence_set)
                self.evidence_set.gaps = gaps

                if not gaps:
                    logger.info("No gaps detected, stopping early")
                    break

                logger.info("Found %d gaps: %s", len(gaps), gaps[:3])
                sub_queries = generate_sub_queries(
                    self.llm,
                    self.question,
                    existing_evidence=self.evidence_set,
                    max_queries=min(2, max(1, 3 - iteration)),
                )
                logger.info("Generated %d gap-filling queries: %s", len(sub_queries), sub_queries)

            for i, query in enumerate(sub_queries, 1):
                logger.info("  Query %d/%d: %s", i, len(sub_queries), query)
                new_evidence = gather_evidence(
                    self.llm,
                    query,
                    self.config,
                    max_sources=max(2, max_sources // len(sub_queries)),
                    source_plan=self.source_plan,
                    context=self.context,
                )
                new_count = 0
                for ev in new_evidence.evidences:
                    if ev.source_url not in {e.source_url for e in self.evidence_set.evidences}:
                        self.evidence_set.evidences.append(ev)
                        new_count += 1
                logger.info("  Found %d new sources (total: %d)", new_count, len(self.evidence_set.evidences))

            self._save_session()

            if iteration > 1 and len(self.evidence_set.evidences) >= max_sources:
                logger.info("Reached max sources (%d), stopping", max_sources)
                break

        logger.info("=" * 60)
        logger.info("STAGE 5: Synthesizing answer")
        logger.info("Total evidence: %d sources, %d iterations",
                   len(self.evidence_set.evidences), self.evidence_set.iteration)

        answer = synthesize_answer(
            self.llm,
            self.question,
            self.evidence_set,
            self.complexity,
            context=self.context,
        )

        self.session.status = "completed"
        self._save_session()

        return answer

    def _create_session(self):
        self.session = Session.create(
            topic=self.question,
            sub_questions=[self.question],
        )
        self.session.status = "researching"

    def _save_session(self):
        session_dir = Path(self.config.session.directory)
        session_dir.mkdir(parents=True, exist_ok=True)

        self.session.sub_questions = [
            f"[{self.evidence_set.iteration}] {q}"
            for q in generate_sub_queries(self.llm, self.question, max_queries=1)
        ] if self.evidence_set.iteration > 1 else [self.question]

        from research_agent.session import SourceFinding
        for ev in self.evidence_set.evidences:
            finding = SourceFinding(
                source_title=ev.source_title,
                source_url=ev.source_url,
                source_type=ev.source_type,
                summary=ev.summary[:500],
                relevance_score=ev.relevance_score,
            )
            if not self.session.results:
                from research_agent.session import SubQuestionResult
                self.session.results = [SubQuestionResult(question=self.question)]
            if finding.source_url not in {f.source_url for f in self.session.results[0].findings}:
                self.session.results[0].findings.append(finding)

        self.session.save(session_dir)
