"""Tests for research_agent.searcher — SearchResult, filters, helpers."""

from research_agent.searcher import SearchResult, _filter_results, _simplify_query


class TestSearchResult:
    def test_junk_domain_filter(self):
        r = SearchResult(
            title="test",
            url="https://dict.cc/word",
            snippet="translation",
            source_type="web",
        )
        assert r.is_junk()

    def test_junk_pattern_filter(self):
        r = SearchResult(
            title="How to translate hello",
            url="https://example.com",
            snippet="übersetzung",
            source_type="web",
        )
        assert r.is_junk()

    def test_clean_result_not_junk(self):
        r = SearchResult(
            title="A good article",
            url="https://example.com/article",
            snippet="interesting content",
            source_type="web",
        )
        assert not r.is_junk()


class TestFilterResults:
    def test_filters_junk(self):
        results = [
            SearchResult(title="good", url="https://example.com", snippet="ok", source_type="web"),
            SearchResult(title="bad", url="https://dict.cc", snippet="no", source_type="web"),
        ]
        filtered = _filter_results(results)
        assert len(filtered) == 1
        assert filtered[0].url == "https://example.com"

    def test_empty_input(self):
        assert _filter_results([]) == []


class TestSimplifyQuery:
    def test_removes_stop_words(self):
        result = _simplify_query("What are the causes of climate change?")
        assert "what" not in result
        assert "are" not in result
        assert "causes" in result
        assert "climate" in result
        assert "change" in result

    def test_short_words_removed(self):
        result = _simplify_query("Is AI good or bad")
        assert result == "good bad"

    def test_strips_short_words(self):
        result = _simplify_query("a an the")
        assert result == ""
