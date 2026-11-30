"""도메인별 분류기 로딩·캐시 (API·UI 공용).

- 검색 풀: 기본은 domains/<name>/pool.jsonl (합성). CDE_POOL_PATH 로 기관 내부 풀 지정
- 풀 임베딩은 index_dir 에 텍스트 해시 기준으로 캐시한다
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from engine.config import Settings, get_settings
from engine.llm_client import LLMClient
from engine.pipeline import Classifier
from engine.retrieval import HybridRetriever, load_embedder
from engine.schema import DOMAINS_DIR, Domain, load_domain, load_records


@dataclass
class DomainEngine:
    domain: Domain
    classifier: Classifier
    pool_source: str


class EngineRegistry:
    def __init__(self, settings: Settings | None = None,
                 client_factory: Callable[[], LLMClient] = LLMClient,
                 embedder_factory: Callable[[str], Callable] = load_embedder):
        self.settings = settings or get_settings()
        self.client_factory = client_factory
        self.embedder_factory = embedder_factory
        self._engines: dict[str, DomainEngine] = {}
        self._client: LLMClient | None = None
        self._lock = threading.Lock()

    @staticmethod
    def available() -> list[str]:
        return sorted(p.name for p in DOMAINS_DIR.iterdir() if (p / "domain.yaml").exists())

    @property
    def client(self) -> LLMClient:
        if self._client is None:
            self._client = self.client_factory()
        return self._client

    def _embeddings(self, model: str, embed: Callable, texts: list[str]) -> np.ndarray:
        h = hashlib.sha256((model + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
        path = Path(self.settings.index_dir) / f"emb_{h}.npy"
        if path.exists():
            return np.load(path)
        emb = embed(texts)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, emb)
        return emb

    def get(self, name: str) -> DomainEngine:
        with self._lock:
            if name in self._engines:
                return self._engines[name]
            if name not in self.available():
                raise KeyError(name)
            dom = load_domain(name)
            pool_path = Path(self.settings.pool_path) if self.settings.pool_path else dom.file("pool.jsonl")
            pool = load_records(pool_path) if pool_path.exists() else []
            retr = None
            if pool:
                embed = self.embedder_factory(dom.embedding_model)
                texts = [r[dom.text_field] for r in pool]
                retr = HybridRetriever([r["id"] for r in pool], texts,
                                       embeddings=self._embeddings(dom.embedding_model, embed, texts),
                                       embed_fn=embed)
            eng = DomainEngine(dom, Classifier(dom, self.client, retriever=retr, pool=pool),
                               pool_source="custom" if self.settings.pool_path else "synthetic")
            self._engines[name] = eng
            return eng
