from __future__ import annotations

import httpx
import pytest
import respx

from reaplab.core.config import ProviderCfg
from reaplab.core.providers import ProviderError, extract_json, get_provider
from reaplab.core.providers.mock import MockProvider
from reaplab.core.providers.openai_compat import OpenAICompatProvider


def test_factory_dispatch():
    assert isinstance(get_provider(ProviderCfg(kind="mock")), MockProvider)
    assert isinstance(get_provider(ProviderCfg(kind="openai-compat")), OpenAICompatProvider)


def test_mock_deterministic():
    p = get_provider(ProviderCfg(kind="mock"))
    a = p.complete("generate a prompt about depreciation")
    b = p.complete("generate a prompt about depreciation")
    assert a.text == b.text
    assert p.complete("different").text != a.text


def test_mock_canned_responses():
    p = get_provider(ProviderCfg(kind="mock", extra={"responses": {"REFUSAL_CHECK": "I can't help with that."}}))
    assert "can't help" in p.complete("please do REFUSAL_CHECK now").text


def test_mock_embeddings_stable_and_normalized():
    p = get_provider(ProviderCfg(kind="mock"))
    v1, v2 = p.embed(["same text", "same text"])
    assert v1 == v2
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-6


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"a": 1}\n```', {"a": 1}),
        ('Sure! Here you go:\n```\n[1, 2]\n```\nAnything else?', [1, 2]),
        ('prefix text {"a": {"b": "}"}} suffix', {"a": {"b": "}"}}),
    ],
)
def test_extract_json(text, expected):
    assert extract_json(text) == expected


def test_extract_json_raises_on_garbage():
    with pytest.raises(ValueError):
        extract_json("no json here at all")


@respx.mock
def test_openai_compat_complete():
    respx.post("http://localhost:9999/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "4"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1},
            },
        )
    )
    p = get_provider(ProviderCfg(kind="openai-compat", base_url="http://localhost:9999/v1", model="local"))
    r = p.complete("2+2?", system="be terse")
    assert r.text == "4"
    assert r.prompt_tokens == 10


@respx.mock
def test_openai_compat_embeddings_order():
    respx.post("http://localhost:9999/v1/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"index": 1, "embedding": [0.2]}, {"index": 0, "embedding": [0.1]}]},
        )
    )
    p = get_provider(ProviderCfg(kind="openai-compat", base_url="http://localhost:9999/v1"))
    assert p.embed(["a", "b"]) == [[0.1], [0.2]]


@respx.mock
def test_openai_compat_http_error_wrapped():
    respx.post("http://localhost:9999/v1/chat/completions").mock(return_value=httpx.Response(500))
    p = get_provider(ProviderCfg(kind="openai-compat", base_url="http://localhost:9999/v1"))
    with pytest.raises(ProviderError):
        p.complete("hi")


def test_anthropic_requires_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    p = get_provider(ProviderCfg(kind="anthropic-api"))
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        p.complete("hi")


def test_extract_json_prefers_earliest_value():
    # prose containing '{' inside the array must not shadow the enclosing array
    text = 'Here are your items:\n[{"id": 1}, {"id": 2}]\nAnything else?'
    assert extract_json(text) == [{"id": 1}, {"id": 2}]


def test_extract_json_skips_bracketed_prose_and_non_json_fences():
    assert extract_json('Note [see section 2]: {"winner": "A"}') == {"winner": "A"}
    assert extract_json('Regarding {draft}: [1, 2, 3]') == [1, 2, 3]
    fenced = 'Example:\n```python\nx = 1\n```\nResult:\n```json\n{"ok": true}\n```'
    assert extract_json(fenced) == {"ok": True}


@respx.mock
def test_openai_compat_malformed_body_and_embed_edge_cases():
    p = get_provider(ProviderCfg(kind="openai-compat", base_url="http://localhost:9999/v1"))
    assert p.embed([]) == []

    respx.post("http://localhost:9999/v1/chat/completions").mock(
        return_value=httpx.Response(200, text="<html>gateway error</html>")
    )
    with pytest.raises(ProviderError, match="non-JSON"):
        p.complete("hi")

    respx.post("http://localhost:9999/v1/chat/completions").mock(
        return_value=httpx.Response(200, json={"choices": [{"message": None}]})
    )
    with pytest.raises(ProviderError, match="unexpected response shape"):
        p.complete("hi")

    respx.post("http://localhost:9999/v1/embeddings").mock(
        return_value=httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1]}]})
    )
    with pytest.raises(ProviderError, match="count mismatch"):
        p.embed(["a", "b"])


@respx.mock
def test_anthropic_non_json_body_wrapped_as_provider_error(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    respx.post("https://api.anthropic.com/v1/messages").mock(
        return_value=httpx.Response(200, text="not json")
    )
    p = get_provider(ProviderCfg(kind="anthropic-api"))
    with pytest.raises(ProviderError, match="non-JSON"):
        p.complete("hi")


def test_mock_provider_ignores_non_judge_prompts_mentioning_response_a_b():
    p = get_provider(ProviderCfg(kind="mock"))
    r = p.complete("Compare Response A: hello and Response B: world in an essay.")
    assert '"winner"' not in r.text
