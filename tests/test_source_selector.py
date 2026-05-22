"""Tests for research_agent.source_selector — _parse_source_plan."""

from research_agent.source_selector import _parse_source_plan


class TestParseSourcePlan:
    def test_parse_valid_json(self):
        response = '{"sources": ["web", "arxiv"], "reasoning": "needs academic and general", "question_type": "academic"}'
        result = _parse_source_plan(response)
        assert result.selected_sources == ["web", "arxiv"]
        assert result.question_type == "academic"
        assert "academic" in result.reasoning

    def test_parse_with_flags(self):
        response = '{"sources": ["web"], "reasoning": "r", "question_type": "t", "academic": true, "time_sensitive": true}'
        result = _parse_source_plan(response)
        assert result.academic is True
        assert result.time_sensitive is True

    def test_invalid_source_filtered(self):
        response = '{"sources": ["web", "invalid_source"]}'
        result = _parse_source_plan(response)
        assert "invalid_source" not in result.selected_sources
        assert "web" in result.selected_sources

    def test_non_list_sources(self):
        response = '{"sources": "web"}'
        result = _parse_source_plan(response)
        assert "web" in result.selected_sources or "wikipedia" in result.selected_sources

    def test_invalid_json_returns_defaults(self):
        response = "not valid json"
        result = _parse_source_plan(response)
        assert "web" in result.selected_sources
        assert "wikipedia" in result.selected_sources

    def test_empty_response(self):
        result = _parse_source_plan("")
        assert len(result.selected_sources) >= 2
