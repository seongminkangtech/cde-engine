"""엔진 설정 한 곳. 값은 환경변수로 덮어쓴다 (도메인 지식은 domains/ 에 둔다)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

# 로컬(기관 내부)로 간주하는 LLM 호스트. compose 서비스명 `llm` 포함.
DEFAULT_ALLOWED_HOSTS = ("localhost", "127.0.0.1", "::1", "llm", "host.docker.internal")


@dataclass(frozen=True)
class Settings:
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "Qwen/Qwen3.5-9B"))
    llm_timeout_s: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "120")))
    allowed_llm_hosts: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            h.strip() for h in os.getenv("ALLOWED_LLM_HOSTS", ",".join(DEFAULT_ALLOWED_HOSTS)).split(",") if h.strip()
        )
    )
    # 검색 풀 경로 덮어쓰기 (기본: domains/<name>/pool.jsonl 합성 풀). 기관 내부 운영 시 실데이터 풀 지정
    pool_path: str | None = field(default_factory=lambda: os.getenv("CDE_POOL_PATH") or None)
    # 임베딩 캐시 디렉터리 (.gitignore 대상)
    index_dir: str = field(default_factory=lambda: os.getenv("CDE_INDEX_DIR", "indexes"))
    seed: int = 42
    temperature: float = 0.0


def get_settings() -> Settings:
    return Settings()
