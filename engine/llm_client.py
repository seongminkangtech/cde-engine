"""OpenAI 호환 로컬 LLM 클라이언트 (vLLM 서버).

- 출력은 JSON Schema로 강제한다 (`response_format=json_schema`, vLLM structured outputs)
- **로컬 호스트만 허용한다.** 허용 목록 밖이거나 사설망이 아닌 주소면 요청 전에 막는다
  (실데이터가 기관 밖으로 나가는 경로를 코드 수준에서 차단)
"""

from __future__ import annotations

import ipaddress
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx

from engine.config import Settings, get_settings


class NonLocalLLMError(RuntimeError):
    """허용되지 않은(외부) LLM 주소."""


class LLMOutputError(RuntimeError):
    """LLM 응답을 JSON으로 해석하지 못함. 숨기지 않고 호출자에게 올린다."""


def assert_local_url(url: str, allowed_hosts: tuple[str, ...]) -> None:
    """URL 호스트가 허용 목록 또는 loopback/사설 IP인지 확인한다."""
    host = (urlparse(url).hostname or "").lower()
    if not host:
        raise NonLocalLLMError(f"호스트가 없는 LLM URL: {url!r}")
    if host in {h.lower() for h in allowed_hosts}:
        return
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        raise NonLocalLLMError(f"허용 목록에 없는 LLM 호스트: {host!r} (ALLOWED_LLM_HOSTS로 지정)") from None
    if not (ip.is_loopback or ip.is_private):
        raise NonLocalLLMError(f"외부 IP로의 LLM 요청 차단: {host!r}")


@dataclass
class LLMResult:
    data: dict[str, Any]
    model: str
    latency_s: float
    usage: dict[str, Any]


class LLMClient:
    def __init__(self, settings: Settings | None = None, transport: httpx.BaseTransport | None = None):
        self.settings = settings or get_settings()
        assert_local_url(self.settings.llm_base_url, self.settings.allowed_llm_hosts)
        # trust_env=False: 시스템 프록시 설정을 타고 외부로 나가지 않게 한다
        self._http = httpx.Client(
            base_url=self.settings.llm_base_url.rstrip("/"),
            timeout=self.settings.llm_timeout_s,
            transport=transport,
            trust_env=False,
        )

    def chat_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        schema_name: str = "output",
        max_tokens: int = 512,
    ) -> LLMResult:
        """메시지를 보내고 schema에 맞는 JSON 객체를 돌려받는다."""
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "seed": self.settings.seed,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
            # Qwen 계열 reasoning 모드 끔 (지원하지 않는 모델은 무시)
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        resp = self._http.post("/chat/completions", json=payload)
        resp.raise_for_status()
        body = resp.json()
        latency = time.perf_counter() - t0
        content = body["choices"][0]["message"]["content"] or ""
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            # 내용은 실데이터일 수 있으므로 메시지에 넣지 않는다
            raise LLMOutputError(f"JSON 파싱 실패 (길이 {len(content)})") from e
        return LLMResult(data=data, model=body.get("model", self.settings.llm_model), latency_s=latency,
                         usage=body.get("usage", {}))

    def health(self) -> bool:
        try:
            return self._http.get("/models").status_code == 200
        except httpx.HTTPError:
            return False
