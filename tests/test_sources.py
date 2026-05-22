"""Tests for research_agent.sources — base SearchResult."""

from research_agent.sources import SearchResult, SourcePlugin


class TestSearchResult:
    def test_default_credibility(self):
        r = SearchResult(title="t", url="u", snippet="s", source_type="web")
        assert r.credibility_score == 0.5

    def test_default_metadata(self):
        r = SearchResult(title="t", url="u", snippet="s", source_type="web")
        assert r.metadata == {}

    def test_is_junk_default_false(self):
        r = SearchResult(title="t", url="u", snippet="s", source_type="web")
        assert r.is_junk() is False


class TestSourcePlugin:
    def test_minimal_plugin(self):
        def fake_search(q, max_results):
            return []

        p = SourcePlugin(name="test", search=fake_search)
        assert p.name == "test"
        assert p.fetch is None
