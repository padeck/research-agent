"""Tests for research_agent.evidence — parsing and dataclass logic."""

from research_agent.evidence import (
    Evidence,
    EvidenceSet,
    _parse_queries,
    _clean_queries,
    _parse_claims,
    _parse_gaps,
)


class TestEvidenceDataclass:
    def test_minimal_evidence(self):
        e = Evidence(
            source_title="Test",
            source_url="https://example.com",
            source_type="web",
            summary="summary",
            relevance_score=4,
        )
        assert e.source_title == "Test"
        assert e.supports_answer is True


class TestEvidenceSet:
    def test_empty_evidence_set(self):
        es = EvidenceSet(question="Test?")
        assert es.source_count == 0
        assert es.all_claims == []

    def test_source_count(self):
        es = EvidenceSet(question="Q")
        es.evidences.append(
            Evidence(source_title="A", source_url="u1", source_type="web", summary="s", relevance_score=3)
        )
        es.evidences.append(
            Evidence(source_title="B", source_url="u2", source_type="web", summary="s", relevance_score=4)
        )
        assert es.source_count == 2

    def test_all_claims(self):
        es = EvidenceSet(question="Q")
        es.evidences.append(
            Evidence(source_title="A", source_url="u", source_type="web", summary="s",
                     relevance_score=3, key_claims=["claim1", "claim2"])
        )
        assert es.all_claims == ["claim1", "claim2"]


class TestParseQueries:
    def test_parse_json_array(self):
        response = '["query one", "query two", "query three"]'
        result = _parse_queries(response)
        assert len(result) == 3
        assert result[0] == "query one"

    def test_parse_line_based(self):
        response = "- query one\n- query two\n"
        result = _parse_queries(response)
        assert len(result) >= 2

    def test_parse_numbered_list(self):
        response = "1. first query\n2. second query\n"
        result = _parse_queries(response)
        assert len(result) >= 2

    def test_empty_response(self):
        assert _parse_queries("") == []


class TestCleanQueries:
    def test_removes_query_prefix(self):
        result = _clean_queries(["query 1: actual query"])
        assert result == ["actual query"]

    def test_removes_quotes(self):
        result = _clean_queries(['"quoted query"'])
        assert result == ["quoted query"]

    def test_rejects_old_years(self):
        result = _clean_queries(["latest AI trends 2023"])
        assert result == []

    def test_accepts_current_year(self):
        result = _clean_queries(["latest AI trends 2026"])
        assert result == ["latest AI trends 2026"]

    def test_removes_short_queries(self):
        result = _clean_queries(["ab"])
        assert result == []


class TestParseClaims:
    def test_parse_bullet_list(self):
        response = "- a very specific claim one\n- a very specific claim two\n"
        result = _parse_claims(response)
        assert "a very specific claim one" in result
        assert "a very specific claim two" in result

    def test_parse_numbered_list(self):
        response = "1. first claim\n2. second claim\n"
        result = _parse_claims(response)
        assert "first claim" in result

    def test_filters_short_lines(self):
        response = "- short\n- this is a long enough claim\n"
        result = _parse_claims(response)
        assert all(len(c) > 10 for c in result)

    def test_empty(self):
        assert _parse_claims("") == []


class TestParseGaps:
    def test_parse_gaps(self):
        response = "- gap one\n- gap two\n"
        result = _parse_gaps(response)
        assert "gap one" in result
        assert "gap two" in result

    def test_filters_very_short(self):
        result = _parse_gaps("ab")
        assert result == []

    def test_empty(self):
        assert _parse_gaps("") == []
