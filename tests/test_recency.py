"""Tests for research_agent.recency."""

from research_agent.recency import (
    is_time_sensitive,
    is_realtime,
    extract_recency_info,
    compute_recency_score,
    add_recency_to_answer,
)


class TestIsTimeSensitive:
    def test_latest_keyword(self):
        assert is_time_sensitive("What are the latest developments in AI?")

    def test_recent_keyword(self):
        assert is_time_sensitive("Recent breakthroughs in fusion energy")

    def test_year_mention(self):
        assert is_time_sensitive("AI trends in 2026")

    def test_historical_question_not_time_sensitive(self):
        assert not is_time_sensitive("What caused the fall of the Roman Empire?")

    def test_generic_question_not_time_sensitive(self):
        assert not is_time_sensitive("How does photosynthesis work?")


class TestIsRealtime:
    def test_right_now(self):
        assert is_realtime("What is happening right now in Ukraine?")

    def test_live_keyword(self):
        assert is_realtime("Live updates on the election")

    def test_not_realtime(self):
        assert not is_realtime("What is the capital of France?")


class TestExtractRecencyInfo:
    def test_finds_years(self):
        result = extract_recency_info("Research from 2024 and 2025 showed...")
        assert 2025 in result["years_found"]
        assert 2024 in result["years_found"]

    def test_finds_dates(self):
        result = extract_recency_info("Published on 2026-01-15")
        assert "2026-01-15" in result["dates_found"]

    def test_no_dates(self):
        result = extract_recency_info("No dates here")
        assert result["years_found"] == []
        assert result["dates_found"] == []


class TestComputeRecencyScore:
    def test_non_time_sensitive_returns_mid(self):
        score = compute_recency_score({"metadata": {}}, "What is a tree?")
        assert score == 0.5

    def test_current_year_high_score(self):
        score = compute_recency_score(
            {"metadata": {"year": 2026}},
            "latest news",
        )
        assert score >= 0.9

    def test_old_year_low_score(self):
        score = compute_recency_score(
            {"metadata": {"year": 2010}},
            "latest news",
        )
        assert score < 0.5


class TestAddRecencyToAnswer:
    def test_non_time_sensitive_returns_empty(self):
        assert add_recency_to_answer("What is gravity?", []) == ""

    def test_time_sensitive_returns_note(self):
        result = add_recency_to_answer("latest AI news", [])
        assert "recency" in result.lower() or "Note" in result

    def test_with_recent_sources(self):
        sources = [{"metadata": {"year": 2026}}]
        result = add_recency_to_answer("latest AI news", sources)
        assert "current" in result.lower() or "2026" in result
