"""Synthesizer: combines findings into structured JSON + markdown report."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from llama_cpp import Llama

from core.model import query_model
from research_agent.session import Session

logger = logging.getLogger(__name__)

PROMPTS_DIR = Path(__file__).parent / "prompts"


@dataclass
class DisputedFinding:
    claim: str
    supporting_sources: list[str]
    opposing_sources: list[str]
    context: str


@dataclass
class ResearchReport:
    topic: str
    executive_summary: str
    findings: list[dict]
    disputed_findings: list[DisputedFinding]
    conclusion: str
    sources: list[dict]
    raw_json: dict = field(default_factory=dict)


def synthesize(llm: Llama, session: Session) -> ResearchReport:
    """Generate a structured research report from session findings."""
    structured = _build_structured_data(session)

    report_md = _generate_report(llm, session, structured)

    disputed = _detect_disputes(structured)

    sources = _collect_sources(session)

    report = ResearchReport(
        topic=session.topic,
        executive_summary=report_md.get("executive_summary", ""),
        findings=structured.get("findings", []),
        disputed_findings=disputed,
        conclusion=report_md.get("conclusion", ""),
        sources=sources,
        raw_json=structured,
    )

    return report


def _build_structured_data(session: Session) -> dict:
    findings_by_theme = {}
    all_findings = []

    for result in session.results:
        if result.status != "completed" or not result.findings:
            continue

        for finding in result.findings:
            all_findings.append({
                "sub_question": result.question,
                "source_title": finding.source_title,
                "source_url": finding.source_url,
                "source_type": finding.source_type,
                "summary": finding.summary,
            })

    return {
        "topic": session.topic,
        "sub_questions": [
            {
                "question": r.question,
                "status": r.status,
                "findings": [asdict(f) for f in r.findings],
            }
            for r in session.results
        ],
        "findings": all_findings,
    }


def _generate_report(llm: Llama, session: Session, structured: dict) -> dict:
    env = Environment(loader=FileSystemLoader(PROMPTS_DIR))
    template = env.get_template("synthesize.j2")

    sub_questions_data = []
    for r in session.results:
        if r.status == "completed" and r.findings:
            sub_questions_data.append({
                "question": r.question,
                "findings": [asdict(f) for f in r.findings],
            })

    system_prompt = template.render(
        topic=session.topic,
        sub_questions=sub_questions_data,
    )

    user_prompt = f"Synthesize a research report on: {session.topic}"

    response = query_model(
        llm=llm,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        max_tokens=4096,
        temperature=0.5,
    )

    return _parse_report_response(response)


def _parse_report_response(response: str) -> dict:
    sections = {
        "executive_summary": "",
        "conclusion": "",
    }

    lines = response.split("\n")
    current_section = None
    current_content = []

    for line in lines:
        if line.startswith("## ") or line.startswith("# "):
            if current_section and current_content:
                sections[current_section] = "\n".join(current_content).strip()
                current_content = []

            heading = line.lstrip("# ").strip().lower()
            if "executive" in heading or "summary" in heading:
                current_section = "executive_summary"
            elif "conclusion" in heading or "key takeaway" in heading:
                current_section = "conclusion"
            else:
                current_section = None
        elif current_section:
            current_content.append(line)

    if current_section and current_content:
        sections[current_section] = "\n".join(current_content).strip()

    if not sections["executive_summary"]:
        sections["executive_summary"] = response[:1000]
    if not sections["conclusion"]:
        sections["conclusion"] = response[-1000:]

    return sections


def _detect_disputes(structured: dict) -> list[DisputedFinding]:
    disputes = []
    findings = structured.get("findings", [])

    if len(findings) < 2:
        return disputes

    claim_sources = {}
    for f in findings:
        summary = f.get("summary", "")
        key_phrases = _extract_key_claims(summary)
        for phrase in key_phrases:
            if phrase not in claim_sources:
                claim_sources[phrase] = {"supporting": [], "opposing": []}
            claim_sources[phrase]["supporting"].append(f["source_title"])

    for claim, sources in claim_sources.items():
        if len(sources["supporting"]) > 1:
            continue

    return disputes


def _extract_key_claims(text: str) -> list[str]:
    claims = []
    sentences = text.replace("\n", " ").split(". ")
    for sentence in sentences:
        sentence = sentence.strip()
        if len(sentence) > 30 and any(
            word in sentence.lower()
            for word in ["increased", "decreased", "significant", "correlation",
                         "caused", "led to", "resulted in", "found that",
                         "showed that", "demonstrated", "evidence"]
        ):
            claims.append(sentence)
    return claims


def _collect_sources(session: Session) -> list[dict]:
    sources = []
    seen_urls = set()

    for result in session.results:
        if result.status != "completed":
            continue
        for finding in result.findings:
            if finding.source_url not in seen_urls:
                seen_urls.add(finding.source_url)
                sources.append({
                    "title": finding.source_title,
                    "url": finding.source_url,
                    "type": finding.source_type,
                })

    return sources


def report_to_markdown(report: ResearchReport) -> str:
    lines = [
        f"# Research Report: {report.topic}",
        "",
        "## Executive Summary",
        "",
        report.executive_summary,
        "",
        "## Findings",
        "",
    ]

    for finding in report.findings:
        lines.append(f"### {finding.get('sub_question', 'Finding')}")
        lines.append("")
        lines.append(finding.get("summary", ""))
        lines.append("")
        lines.append(f"*Source: [{finding.get('source_title', '')}]({finding.get('source_url', '')})*")
        lines.append("")

    if report.disputed_findings:
        lines.append("## Disputed Findings")
        lines.append("")
        for dispute in report.disputed_findings:
            lines.append(f"### {dispute.claim}")
            lines.append("")
            lines.append(dispute.context)
            lines.append("")
            lines.append(f"**Supporting:** {', '.join(dispute.supporting_sources)}")
            lines.append(f"**Opposing:** {', '.join(dispute.opposing_sources)}")
            lines.append("")

    lines.append("## Conclusion")
    lines.append("")
    lines.append(report.conclusion)
    lines.append("")

    if report.sources:
        lines.append("## Sources")
        lines.append("")
        for i, source in enumerate(report.sources, 1):
            lines.append(f"{i}. [{source['title']}]({source['url']}) ({source['type']})")
        lines.append("")

    return "\n".join(lines)


def report_to_json(report: ResearchReport) -> str:
    data = {
        "topic": report.topic,
        "executive_summary": report.executive_summary,
        "findings": report.findings,
        "disputed_findings": [asdict(d) for d in report.disputed_findings],
        "conclusion": report.conclusion,
        "sources": report.sources,
    }
    return json.dumps(data, indent=2)
