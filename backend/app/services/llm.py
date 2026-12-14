"""Streaming chat LLM client with retry and automatic fallback model."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator

import httpx

logger = logging.getLogger(__name__)


class LLMClient:
    """OpenAI-compatible streaming chat completion client."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        fallback_model: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key.strip()
        self._model = model.strip()
        self._fallback_model = fallback_model.strip() if fallback_model else None
        self._timeout = timeout

    async def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
    ) -> AsyncIterator[str]:
        """Stream text tokens from primary model, falling back on failure."""
        if not self._api_key or "your_openrouter" in self._api_key:
            raise RuntimeError("LLM_API_KEY is not configured.")

        models_to_try = [self._model]
        if self._fallback_model and self._fallback_model != self._model:
            models_to_try.append(self._fallback_model)

        last_error: Exception | None = None
        for model_name in models_to_try:
            try:
                async for token in self._stream_once(model_name, messages, temperature):
                    yield token
                return
            except Exception as exc:
                last_error = exc
                logger.warning("LLM model %s failed (%s); trying fallback if available.", model_name, exc)

        raise RuntimeError(f"All configured LLM models failed: {last_error}")

    async def _stream_once(
        self,
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float,
    ) -> AsyncIterator[str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            async with client.stream(
                "POST",
                f"{self._base_url}/chat/completions",
                headers=headers,
                json=payload,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield content
