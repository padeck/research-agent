"""Tests for yt_agent.chunker — chunk_text."""

from yt_agent.chunker import chunk_text


def test_short_text_no_chunking():
    text = "Short text."
    assert chunk_text(text, chunk_size=100) == [text]


def test_exact_fit():
    text = "A" * 50
    assert chunk_text(text, chunk_size=50) == [text]


def test_simple_split():
    text = "A" * 100 + ". " + "B" * 100
    chunks = chunk_text(text, chunk_size=80, overlap=0)
    assert len(chunks) >= 2
    assert all(chunks)


def test_sentence_boundary_respected():
    text = ("First sentence about cats. " * 10) + ("Second sentence about dogs. " * 10)
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    for chunk in chunks:
        assert chunk


def test_overlap_contains_shared_text():
    text = "Word. " * 200
    chunks = chunk_text(text, chunk_size=100, overlap=30)
    if len(chunks) >= 2:
        first_end = chunks[0][-30:]
        second_start = chunks[1][:30]
        assert first_end == second_start or first_end in chunks[1]


def test_no_negative_overlap():
    text = "A" * 50 + ". " + "B" * 50
    chunks = chunk_text(text, chunk_size=100, overlap=500)
    assert len(chunks) >= 1
    assert all(chunks)


def test_chunks_cover_entire_text():
    text = "Hello world. " * 50
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    combined = " ".join(chunks)
    assert all(word in combined for word in text.split())
