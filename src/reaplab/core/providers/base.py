"""LLM provider contract. datagen (generation), evalharness (judging), and the init
wizard all speak this interface; swapping providers is a config change, not a code change."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from reaplab.core.config import ProviderCfg


class LLMResponse(BaseModel):
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class ProviderError(RuntimeError):
    """Raised when a provider call fails after any internal retries."""


class LLMProvider(ABC):
    name: str = "base"

    def __init__(self, cfg: ProviderCfg):
        self.cfg = cfg

    @abstractmethod
    def complete(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """One completion. json_mode asks the model to emit a single JSON value only."""

    def embed(self, texts: list[str]) -> list[list[float]] | None:
        """Optional capability; return None when the provider cannot embed."""
        return None


JSON_ONLY_INSTRUCTION = (
    "Respond with a single valid JSON value only - no markdown fences, no commentary."
)


def extract_json(text: str) -> Any:
    """Tolerant JSON extraction: strips markdown fences and leading/trailing prose.

    Tries fenced code blocks first (json-tagged blocks before untagged ones), then
    scans the full text for the first parseable JSON object or array using
    ``json.JSONDecoder.raw_decode`` so bracketed prose like ``[note]`` or
    ``{placeholder}`` before the real payload is skipped instead of aborting.
    """
    import json
    import re

    s = text.strip()
    if not s:
        raise ValueError(f"no JSON found in provider response: {text[:200]!r}")

    # 1. Try fenced blocks (json-tagged first, then untagged), without losing the
    #    original text if a non-JSON code block appears earlier in the response.
    fences = list(re.finditer(r"```(json)?\s*(.*?)```", s, re.DOTALL | re.IGNORECASE))
    ordered_fences = sorted(fences, key=lambda m: (0 if m.group(1) else 1, m.start()))
    for m in ordered_fences:
        inner = m.group(2).strip()
        if not inner:
            continue
        try:
            return json.loads(inner)
        except json.JSONDecodeError:
            pass

    # 2. Try parsing the whole text directly.
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # 3. Scan every '{' or '[' in document order with raw_decode so bracketed prose
    #    before the JSON value is skipped and outer arrays win over inner objects.
    decoder = json.JSONDecoder()
    idx = 0
    while idx < len(s):
        next_obj = s.find("{", idx)
        next_arr = s.find("[", idx)
        positions = [p for p in (next_obj, next_arr) if p != -1]
        if not positions:
            break
        start = min(positions)
        try:
            value, _ = decoder.raw_decode(s, start)
            return value
        except json.JSONDecodeError:
            idx = start + 1
    raise ValueError(f"no JSON found in provider response: {text[:200]!r}")
