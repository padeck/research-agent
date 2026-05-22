"""Answer synthesis with confidence scoring for QA research."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model
from research_agent.context import ContextInfo
from research_agent.evidence import EvidenceSet
from research_agent.recency import add_recency_to_answer, is_time_sensitive, is_realtime

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass
class Answer:
    question: str
    direct_answer: str
    confidence: float  # 0.0 - 1.0
    confidence_reasoning: str = ""
    supporting_evidence: list[dict] = field(default_factory=list)
    conflicting_evidence: list[dict] = field(default_factory=list)
    uncertainties: list[str] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    iterations: int = 0
    depth: str = ""


def synthesize_answer(
    llm: Llama,
    question: str,
    evidence_set: EvidenceSet,
    complexity: dict,
    context: ContextInfo | None = None,
) -> Answer:
    """Synthesize a direct answer with confidence scoring."""
    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("synthesize_answer.j2")

    evidence_context = _format_evidence(evidence_set)

    version_context = ""
    if context and context.is_versioned_topic:
        version_context = f"\nCurrent version/state: {context.current_version}"
        if context.key_context:
            version_context += f"\nContext: {context.key_context}"
        version_context += "\nBase your answer on this current version. Note if sources discuss older versions."

    system_prompt = template.render(
        question=question,
        evidence_context=evidence_context,
        depth=complexity.get("depth", "deep"),
        version_context=version_context,
    )
    user_prompt = f"Answer this question thoroughly: {question}"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=4096,
        temperature=0.3,
    )

    parsed = _parse_answer(response)

    supporting = []
    conflicting = []
    for e in evidence_set.evidences:
        entry = {
            "title": e.source_title,
            "url": e.source_url,
            "claims": e.key_claims[:5],
        }
        if e.supports_answer:
            supporting.append(entry)
        else:
            conflicting.append(entry)

    sources = [
        {
            "title": e.source_title,
            "url": e.source_url,
            "type": e.source_type,
        }
        for e in evidence_set.evidences
    ]

    recency_note = ""
    if is_realtime(question):
        recency_note = (
            "\n\n**⚠️ Real-time limitation:** This question asks for current/live information. "
            "Web search results have a delay and may not reflect the exact current state. "
            "Verify with live sources for the most up-to-date information."
        )
    elif is_time_sensitive(question):
        recency_note = add_recency_to_answer(question, sources)

    return Answer(
        question=question,
        direct_answer=parsed.get("answer", response[:2000]) + recency_note,
        confidence=parsed.get("confidence", 0.5),
        confidence_reasoning=parsed.get("confidence_reasoning", ""),
        supporting_evidence=supporting,
        conflicting_evidence=conflicting,
        uncertainties=parsed.get("uncertainties", []),
        sources=sources,
        iterations=evidence_set.iteration,
        depth=complexity.get("depth", "deep"),
    )


def _format_evidence(evidence_set: EvidenceSet) -> str:
    """Format evidence into a readable context string."""
    parts = []
    for i, e in enumerate(evidence_set.evidences, 1):
        parts.append(f"Source {i}: {e.source_title}")
        parts.append(f"URL: {e.source_url}")
        if e.key_claims:
            parts.append("Key claims:")
            for claim in e.key_claims[:5]:
                parts.append(f"  - {claim}")
        if e.summary:
            parts.append(f"Summary: {e.summary[:500]}")
        parts.append("")
    return "\n".join(parts)


def _parse_answer(response: str) -> dict:
    """Parse the LLM's answer response."""
    result = {
        "answer": "",
        "confidence": 0.5,
        "confidence_reasoning": "",
        "uncertainties": [],
    }

    json_start = response.find("{")
    json_end = response.rfind("}")
    if json_start != -1 and json_end != -1:
        try:
            parsed = json.loads(response[json_start:json_end + 1])
            result.update(parsed)
            return result
        except json.JSONDecodeError:
            pass

    lines = response.split("\n")
    current_section = None
    current_content = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("##") or stripped.startswith("#"):
            if current_section and current_content:
                content = "\n".join(current_content).strip()
                if current_section == "answer":
                    result["answer"] = content
                elif current_section == "confidence":
                    result["confidence_reasoning"] = content
                elif current_section == "uncertainties":
                    result["uncertainties"] = [
                        l.strip().lstrip("-* ")
                        for l in current_content
                        if l.strip()
                    ]
            current_content = []

            heading = stripped.lower().lstrip("# ")
            if "answer" in heading:
                current_section = "answer"
            elif "confidence" in heading:
                current_section = "confidence"
            elif "uncertain" in heading:
                current_section = "uncertainties"
            else:
                current_section = None
        elif current_section:
            current_content.append(line)

    if current_section and current_content:
        content = "\n".join(current_content).strip()
        if current_section == "answer":
            result["answer"] = content
        elif current_section == "confidence":
            result["confidence_reasoning"] = content
        elif current_section == "uncertainties":
            result["uncertainties"] = [
                l.strip().lstrip("-* ")
                for l in current_content
                if l.strip()
            ]

    if not result["answer"]:
        result["answer"] = response[:3000]

    conf_text = response.lower()
    if "high confidence" in conf_text or "very confident" in conf_text:
        result["confidence"] = 0.85
    elif "moderate confidence" in conf_text or "somewhat confident" in conf_text:
        result["confidence"] = 0.65
    elif "low confidence" in conf_text or "uncertain" in conf_text:
        result["confidence"] = 0.4

    return result


def answer_to_markdown(answer: Answer) -> str:
    """Convert answer to markdown format."""
    lines = [
        f"# {answer.question}",
        "",
        f"**Confidence:** {answer.confidence:.0%}",
        f"**Research depth:** {answer.depth}",
        f"**Sources consulted:** {len(answer.sources)}",
        f"**Research iterations:** {answer.iterations}",
        "",
        "## Answer",
        "",
        answer.direct_answer,
        "",
    ]

    if answer.uncertainties:
        lines.append("## Uncertainties")
        lines.append("")
        for u in answer.uncertainties:
            lines.append(f"- {u}")
        lines.append("")

    if answer.confidence_reasoning:
        lines.append("## Confidence Reasoning")
        lines.append("")
        lines.append(answer.confidence_reasoning)
        lines.append("")

    if answer.conflicting_evidence:
        lines.append("## Conflicting Evidence")
        lines.append("")
        for c in answer.conflicting_evidence:
            lines.append(f"- **{c['title']}**: {'; '.join(c.get('claims', [])[:3])}")
        lines.append("")

    if answer.sources:
        lines.append("## Sources")
        lines.append("")
        for i, s in enumerate(answer.sources, 1):
            lines.append(f"{i}. [{s['title']}]({s['url']}) ({s['type']})")
        lines.append("")

    return "\n".join(lines)


def answer_to_json(answer: Answer) -> str:
    """Convert answer to JSON format."""
    data = {
        "question": answer.question,
        "answer": answer.direct_answer,
        "confidence": answer.confidence,
        "confidence_reasoning": answer.confidence_reasoning,
        "uncertainties": answer.uncertainties,
        "supporting_evidence": answer.supporting_evidence,
        "conflicting_evidence": answer.conflicting_evidence,
        "sources": answer.sources,
        "iterations": answer.iterations,
        "depth": answer.depth,
    }
    return json.dumps(data, indent=2)
