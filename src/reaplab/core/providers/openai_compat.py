"""Any OpenAI-compatible endpoint: LM Studio (default), Ollama, llama-server,
OpenRouter, OpenAI. Also serves /embeddings for the embedding dedup backend."""

from __future__ import annotations

import os

import httpx

from reaplab.core.providers.base import (
    JSON_ONLY_INSTRUCTION,
    LLMProvider,
    LLMResponse,
    ProviderError,
)

DEFAULT_BASE_URL = "http://localhost:1234/v1"  # LM Studio's default server


class OpenAICompatProvider(LLMProvider):
    name = "openai-compat"

    @property
    def base_url(self) -> str:
        return (self.cfg.base_url or DEFAULT_BASE_URL).rstrip("/")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key_env:
            key = os.environ.get(self.cfg.api_key_env)
            if not key:
                raise ProviderError(
                    f"api_key_env={self.cfg.api_key_env!r} is set but that environment variable is empty."
                )
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        body = f"{prompt}\n\n{JSON_ONLY_INSTRUCTION}" if json_mode else prompt
        messages.append({"role": "user", "content": body})
        payload: dict = {
            "model": self.cfg.model or "default",
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        payload.update(self.cfg.extra.get("request_overrides") or {})
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
                timeout=self.cfg.timeout_s,
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(f"openai-compat call to {self.base_url} failed: {e}") from e
        try:
            data = resp.json()
        except ValueError as e:
            raise ProviderError(
                f"openai-compat server at {self.base_url} returned non-JSON body: {resp.text[:300]!r}"
            ) from e
        try:
            msg = data["choices"][0]["message"]
            if not isinstance(msg, dict):
                raise TypeError("message is not an object")
            text = msg.get("content") or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"unexpected response shape from {self.base_url}: {str(data)[:300]}") from e
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        return LLMResponse(
            text=text,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return []
        model = self.cfg.extra.get("embedding_model") or self.cfg.model or "default"
        try:
            resp = httpx.post(
                f"{self.base_url}/embeddings",
                json={"model": model, "input": texts},
                headers=self._headers(),
                timeout=self.cfg.timeout_s,
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise ProviderError(f"embeddings call to {self.base_url} failed: {e}") from e
        try:
            data = resp.json()
            raw_rows = data.get("data")
            if not isinstance(raw_rows, list):
                raise TypeError("missing data array")
            rows = sorted(raw_rows, key=lambda d: d.get("index", 0))
            vectors = [r["embedding"] for r in rows]
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise ProviderError(
                f"unexpected embeddings response shape from {self.base_url}: {resp.text[:300]}"
            ) from e
        if len(vectors) != len(texts):
            raise ProviderError(
                f"embeddings count mismatch from {self.base_url}: sent {len(texts)} texts, got {len(vectors)}"
            )
        return vectors
