"""Research-aware text chunker with structure preservation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    section_heading: str | None = None
    char_count: int = 0
    chunk_index: int = 0

    def __post_init__(self):
        if self.char_count == 0:
            self.char_count = len(self.text)


def _split_by_headings(text: str) -> list[tuple[str | None, str]]:
    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
    sections = []
    current_heading = None
    current_content = []

    lines = text.split("\n")
    for line in lines:
        match = heading_pattern.match(line)
        if match:
            if current_content or current_heading is not None:
                sections.append((current_heading, "\n".join(current_content).strip()))
            current_heading = match.group(2).strip()
            current_content = []
        else:
            current_content.append(line)

    if current_content:
        sections.append((current_heading, "\n".join(current_content).strip()))

    return sections


def _split_paragraphs(text: str) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)
    return [p.strip() for p in paragraphs if p.strip()]


def _split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(
    text: str,
    chunk_size: int = 3000,
    chunk_overlap: int = 300,
    preserve_headings: bool = True,
) -> list[Chunk]:
    """Split text into overlapping chunks, preserving document structure.

    Strategy:
    1. If headings exist, split by sections first
    2. Within each section, split by paragraphs
    3. If a single paragraph exceeds chunk_size, split by sentences
    4. Apply overlap between chunks
    """
    if not text or len(text) <= chunk_size:
        heading = None
        if preserve_headings:
            sections = _split_by_headings(text)
            if sections and sections[0][0]:
                heading = sections[0][0]
        return [Chunk(text=text, section_heading=heading)]

    chunks = []
    index = 0

    if preserve_headings:
        sections = _split_by_headings(text)
        if len(sections) > 1:
            for heading, content in sections:
                if not content:
                    continue
                sub_chunks = chunk_text(
                    content,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    preserve_headings=False,
                )
                for sub in sub_chunks:
                    sub.section_heading = heading
                    sub.chunk_index = index
                    chunks.append(sub)
                    index += 1
            return chunks

    paragraphs = _split_paragraphs(text)
    current_chunk_parts = []
    current_length = 0

    for para in paragraphs:
        if len(para) > chunk_size:
            if current_chunk_parts:
                chunk_text_combined = "\n\n".join(current_chunk_parts)
                chunks.append(Chunk(
                    text=chunk_text_combined,
                    chunk_index=index,
                ))
                index += 1
                overlap_text = _get_overlap(chunk_text_combined, chunk_overlap)
                current_chunk_parts = [overlap_text] if overlap_text else []
                current_length = len(overlap_text)

            sentences = _split_sentences(para)
            sentence_chunk = []
            sentence_length = 0
            for sentence in sentences:
                if sentence_length + len(sentence) > chunk_size and sentence_chunk:
                    s_text = " ".join(sentence_chunk)
                    chunks.append(Chunk(text=s_text, chunk_index=index))
                    index += 1
                    overlap_text = _get_overlap(s_text, chunk_overlap)
                    sentence_chunk = [overlap_text] if overlap_text else []
                    sentence_length = len(overlap_text)
                sentence_chunk.append(sentence)
                sentence_length += len(sentence) + 1

            if sentence_chunk:
                s_text = " ".join(sentence_chunk)
                chunks.append(Chunk(text=s_text, chunk_index=index))
                index += 1

        elif current_length + len(para) + 2 > chunk_size and current_chunk_parts:
            chunk_text_combined = "\n\n".join(current_chunk_parts)
            chunks.append(Chunk(
                text=chunk_text_combined,
                chunk_index=index,
            ))
            index += 1
            overlap_text = _get_overlap(chunk_text_combined, chunk_overlap)
            current_chunk_parts = [overlap_text] if overlap_text else []
            current_length = len(overlap_text)
            current_chunk_parts.append(para)
            current_length += len(para) + 2
        else:
            current_chunk_parts.append(para)
            current_length += len(para) + 2

    if current_chunk_parts:
        chunks.append(Chunk(
            text="\n\n".join(current_chunk_parts),
            chunk_index=index,
        ))

    return chunks


def _get_overlap(text: str, overlap_size: int) -> str:
    if overlap_size <= 0 or len(text) <= overlap_size:
        return ""

    overlap_text = text[-overlap_size:]
    first_newline = overlap_text.find("\n")
    if first_newline != -1 and first_newline < overlap_size // 2:
        overlap_text = overlap_text[first_newline + 1:]

    return overlap_text.strip()
