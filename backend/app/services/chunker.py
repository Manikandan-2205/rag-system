"""Recursive text chunking with overlap for symmetric RAG ingestion."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TextChunk:
    """A single text chunk with index and approximate token count."""

    chunk_index: int
    text: str
    token_count: int


def estimate_token_count(text: str) -> int:
    """Estimate token count (~4 chars per token for English prose)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _split_segment(segment: str, chunk_size: int) -> list[str]:
    """Split a single oversized segment on sentence, word, or character boundaries."""
    if len(segment) <= chunk_size:
        return [segment]

    parts: list[str] = []
    remaining = segment
    while len(remaining) > chunk_size:
        window = remaining[:chunk_size]
        split_at = max(window.rfind(". "), window.rfind("\n"), window.rfind(" "))
        if split_at <= chunk_size // 4:
            split_at = chunk_size
        else:
            split_at += 1
        piece = remaining[:split_at].strip()
        if piece:
            parts.append(piece)
        remaining = remaining[split_at:].strip()

    if remaining:
        parts.append(remaining)
    return parts


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split text into overlapping chunks while preserving paragraph boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in normalized.split("\n\n") if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        units.extend(_split_segment(para, chunk_size))

    raw_chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                raw_chunks.append(current)
            if chunk_overlap > 0 and raw_chunks:
                overlap_tail = raw_chunks[-1][-chunk_overlap:].lstrip()
                merged = f"{overlap_tail}\n{unit}".strip()
                current = merged if len(merged) <= chunk_size else unit
            else:
                current = unit

    if current:
        raw_chunks.append(current)

    return [
        TextChunk(
            chunk_index=idx,
            text=chunk,
            token_count=estimate_token_count(chunk),
        )
        for idx, chunk in enumerate(raw_chunks)
    ]
