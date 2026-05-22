"""Tests for research_agent.chunker — chunk_text, Chunk dataclass, helpers."""

from research_agent.chunker import Chunk, chunk_text, _split_by_headings, _split_paragraphs, _split_sentences, _get_overlap


class TestChunkDataclass:
    def test_char_count_auto(self):
        c = Chunk(text="hello world")
        assert c.char_count == 11

    def test_char_count_explicit(self):
        c = Chunk(text="hello", char_count=99)
        assert c.char_count == 99


class TestSplitHelpers:
    def test_split_by_headings(self):
        text = "## Intro\nsome intro text\n## Details\nmore details"
        sections = _split_by_headings(text)
        assert len(sections) == 2
        assert sections[0] == ("Intro", "some intro text")
        assert sections[1] == ("Details", "more details")

    def test_split_by_headings_no_headings(self):
        text = "just a paragraph\n\nanother paragraph"
        sections = _split_by_headings(text)
        assert len(sections) == 1
        assert sections[0] == (None, text)

    def test_split_paragraphs(self):
        text = "para one\n\npara two\n\npara three"
        result = _split_paragraphs(text)
        assert result == ["para one", "para two", "para three"]

    def test_split_paragraphs_empty(self):
        assert _split_paragraphs("") == []

    def test_split_sentences(self):
        text = "First sentence. Second sentence! Third?"
        result = _split_sentences(text)
        assert len(result) == 3
        assert result[0] == "First sentence."

    def test_split_sentences_single(self):
        assert _split_sentences("Just one sentence.") == ["Just one sentence."]


class TestGetOverlap:
    def test_basic_overlap(self):
        text = "hello world foo bar"
        result = _get_overlap(text, 8)
        assert result == "foo bar"

    def test_overlap_larger_than_text(self):
        assert _get_overlap("short", 100) == ""

    def test_overlap_zero(self):
        assert _get_overlap("hello world", 0) == ""

    def test_overlap_skips_leading_newline(self):
        text = "line1\nline2\nline3"
        result = _get_overlap(text, 12)
        assert "line3" in result


class TestChunkText:
    def test_empty_text(self):
        assert chunk_text("") == [Chunk(text="")]

    def test_short_text(self):
        result = chunk_text("hello world", chunk_size=100)
        assert len(result) == 1
        assert result[0].text == "hello world"

    def test_exact_fit(self):
        text = "A" * 100
        result = chunk_text(text, chunk_size=100)
        assert len(result) == 1

    def test_preserves_headings(self):
        text = "## Title\ncontent here\n## Another\nmore stuff"
        result = chunk_text(text, chunk_size=500)
        assert len(result) >= 2
        assert result[0].section_heading == "Title"
        assert result[1].section_heading == "Another"

    def test_paragraph_split(self):
        text = "short para.\n\n" * 20
        result = chunk_text(text, chunk_size=50, chunk_overlap=0)
        assert len(result) >= 2
        assert all(r.text for r in result)

    def test_reasonable_chunk_count(self):
        text = ("hello world. " * 100)
        result = chunk_text(text, chunk_size=200, chunk_overlap=20)
        assert 1 < len(result) < 50
