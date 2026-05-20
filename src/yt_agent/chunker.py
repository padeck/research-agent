"""Split transcript text into overlapping chunks for context windows."""


def chunk_text(text: str, chunk_size: int = 4000, overlap: int = 500) -> list[str]:
    """Split text into overlapping chunks.

    Args:
        text: Input text to split.
        chunk_size: Maximum characters per chunk.
        overlap: Number of overlapping characters between chunks.

    Returns:
        List of text chunks.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if end < len(text):
            sentence_break = chunk.rfind(". ")
            if sentence_break > chunk_size * 0.5:
                end = start + sentence_break + 2
                chunk = text[start:end]

        chunks.append(chunk.strip())

        start = end - overlap
        if start <= 0:
            start = end

    return chunks
