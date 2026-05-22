"""Tests for research_agent.synthesizer — parsing, formatting, helpers."""

from research_agent.synthesizer import (
    _parse_report_response,
    _extract_key_claims,
    report_to_markdown,
    report_to_json,
    ResearchReport,
    DisputedFinding,
)


class TestParseReportResponse:
    def test_parse_executive_summary(self):
        response = "## Executive Summary\nThis is a summary.\n## Conclusion\nThis is the conclusion."
        result = _parse_report_response(response)
        assert "This is a summary" in result["executive_summary"]
        assert "This is the conclusion" in result["conclusion"]

    def test_parse_with_hash_variant(self):
        response = "# Executive Summary\nSummary here\n# Conclusion\nConclusion here"
        result = _parse_report_response(response)
        assert "Summary here" in result["executive_summary"]

    def test_parse_fallback_no_headings(self):
        response = "Some plain text."
        result = _parse_report_response(response)
        assert result["executive_summary"] == response[:1000]


class TestExtractKeyClaims:
    def test_finds_causal_claims(self):
        text = "The study found that increased temperatures caused sea levels to rise."
        claims = _extract_key_claims(text)
        assert len(claims) >= 1
        assert "increased" in claims[0]

    def test_no_claims_for_bland_text(self):
        text = "The sky is blue. Grass is green."
        claims = _extract_key_claims(text)
        assert claims == []


class TestResearchReport:
    def test_minimal_report_markdown(self):
        report = ResearchReport(
            topic="Test",
            executive_summary="Summary",
            findings=[],
            disputed_findings=[],
            conclusion="Conclusion",
            sources=[],
        )
        md = report_to_markdown(report)
        assert "Research Report: Test" in md
        assert "Executive Summary" in md
        assert "Conclusion" in md

    def test_report_markdown_with_sources(self):
        report = ResearchReport(
            topic="T",
            executive_summary="S",
            findings=[],
            disputed_findings=[],
            conclusion="C",
            sources=[{"title": "Src", "url": "https://s", "type": "web"}],
        )
        md = report_to_markdown(report)
        assert "Src" in md
        assert "https://s" in md

    def test_report_markdown_with_disputes(self):
        report = ResearchReport(
            topic="T",
            executive_summary="S",
            findings=[],
            disputed_findings=[
                DisputedFinding(claim="X causes Y", supporting_sources=["A"], opposing_sources=["B"], context="debate")
            ],
            conclusion="C",
            sources=[],
        )
        md = report_to_markdown(report)
        assert "X causes Y" in md
        assert "Disputed" in md

    def test_report_json(self):
        report = ResearchReport(
            topic="Test",
            executive_summary="S",
            findings=[{"key": "val"}],
            disputed_findings=[],
            conclusion="C",
            sources=[],
        )
        import json
        data = json.loads(report_to_json(report))
        assert data["topic"] == "Test"
        assert data["findings"] == [{"key": "val"}]
