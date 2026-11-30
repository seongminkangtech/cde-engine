"""LLM 클라이언트: 외부 호스트 차단, JSON 응답 처리 (네트워크·GPU 없이)."""

import json

import httpx
import pytest

from engine.config import DEFAULT_ALLOWED_HOSTS, Settings
from engine.llm_client import LLMClient, LLMOutputError, NonLocalLLMError, assert_local_url


@pytest.mark.parametrize("url", [
    "http://localhost:8000/v1", "http://127.0.0.1:8000/v1", "http://llm:8000/v1",
    "http://192.168.0.10:8000/v1", "http://10.0.0.5/v1",
])
def test_local_urls_allowed(url):
    assert_local_url(url, DEFAULT_ALLOWED_HOSTS)


@pytest.mark.parametrize("url", [
    "https://api.openai.com/v1", "https://api.anthropic.com", "http://8.8.8.8/v1", "not a url",
])
def test_external_urls_blocked(url):
    with pytest.raises(NonLocalLLMError):
        assert_local_url(url, DEFAULT_ALLOWED_HOSTS)


def test_client_refuses_external_base_url():
    with pytest.raises(NonLocalLLMError):
        LLMClient(Settings(llm_base_url="https://api.openai.com/v1"))


def _client(content: str) -> tuple[LLMClient, list]:
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content))
        return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": content}}], "usage": {}})

    return LLMClient(Settings(llm_base_url="http://localhost:8000/v1", llm_model="m"),
                     transport=httpx.MockTransport(handler)), seen


def test_chat_json_sends_schema_and_parses():
    client, seen = _client('{"a": 1}')
    res = client.chat_json([{"role": "user", "content": "x"}], {"type": "object"})
    assert res.data == {"a": 1}
    assert seen[0]["temperature"] == 0.0
    assert seen[0]["response_format"]["type"] == "json_schema"


def test_chat_json_invalid_raises_without_content():
    client, _ = _client("SECRET not json")
    with pytest.raises(LLMOutputError) as e:
        client.chat_json([{"role": "user", "content": "x"}], {"type": "object"})
    assert "SECRET" not in str(e.value)
