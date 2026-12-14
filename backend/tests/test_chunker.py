"""Unit tests for the recursive text chunker."""

from __future__ import annotations

import pytest

from app.services.chunker import chunk_text, estimate_token_count


def test_chunk_text_empty_returns_empty() -> None:
    assert chunk_text("   \n\n  ") == []


def test_chunk_text_preserves_content_and_indices() -> None:
    text = (
        "First paragraph about symmetric embeddings and vector search.\n\n"
        "Second paragraph about Neon PostgreSQL metadata storage.\n\n"
        "Third paragraph about Weaviate Cloud hybrid retrieval."
    )
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.token_count > 0 for c in chunks)
    assert "First paragraph" in chunks[0].text


def test_chunk_text_splits_oversized_paragraph() -> None:
    long_para = " ".join(["token"] * 120)
    chunks = chunk_text(long_para, chunk_size=120, chunk_overlap=20)
    assert len(chunks) >= 3
    assert all(len(c.text) <= 120 for c in chunks)


def test_chunk_text_validates_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0, chunk_overlap=0)


def test_estimate_token_count() -> None:
    assert estimate_token_count("") == 0
    assert estimate_token_count("abcd") == 1
    assert estimate_token_count("abcdefgh") == 2
