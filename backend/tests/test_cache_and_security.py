"""Unit tests for TTL cache management and session/password security."""

from __future__ import annotations

from uuid import uuid4

from app.core.security import (
    create_session_token,
    hash_password,
    hash_token,
    verify_password,
)
from app.services.cache import RagCacheManager


def test_password_hashing_and_verification() -> None:
    hashed = hash_password("StrongPass!123")
    assert hashed.startswith("pbkdf2_sha256$")
    assert verify_password("StrongPass!123", hashed) is True
    assert verify_password("WrongPass", hashed) is False


def test_session_token_creation_and_hashing() -> None:
    user_id = uuid4()
    token, expires_at = create_session_token(
        user_id=user_id,
        email="alice@example.com",
        role="user",
        tenant_id="acme",
        secret_key="test-secret-key-at-least-32-bytes-long",
        ttl_hours=24,
    )
    assert isinstance(token, str) and len(token) > 20
    assert expires_at is not None
    assert len(hash_token(token)) == 64


def test_cache_manager_embedding_and_tenant_invalidation() -> None:
    cache = RagCacheManager()
    cache.set_embedding("embed-1", "hello world", [0.1, 0.2])
    assert cache.get_embedding("embed-1", "hello world") == [0.1, 0.2]

    cache.set_answer(
        tenant_id="tenant-a",
        query="What is RAG?",
        document_ids=None,
        top_k=5,
        answer="Grounded answer [Source 1].",
        citations=[],
    )
    hit = cache.get_answer("tenant-a", "What is RAG?", None, 5)
    assert hit is not None
    assert hit.answer == "Grounded answer [Source 1]."

    cache.invalidate_tenant("tenant-a")
    assert cache.get_answer("tenant-a", "What is RAG?", None, 5) is None
