"""Hybrid 검색: BM25(약어 보존 토크나이저) + dense 임베딩(FAISS, cosine) → RRF.

도메인 지식은 없다. 임베딩 모델 이름은 domain.yaml 에서 받는다.
임베딩은 미리 계산한 행렬을 넘길 수 있다 (풀 크기를 바꿔 가며 실험할 때 재계산 방지).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import numpy as np
from rank_bm25 import BM25Okapi

Method = Literal["bm25", "dense", "hybrid"]

# r/o, s/p, t2-flair 같은 슬래시·하이픈 약어를 한 토큰으로 유지, 한글 토큰 포함
_TOKEN = re.compile(r"[a-z0-9]+(?:[/\-][a-z0-9]+)*|[가-힣]+")
# 비식별 치환 자리([DATE] 등)는 검색 신호가 아니므로 버린다
_PLACEHOLDER = re.compile(r"\[[A-Z]+\]")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(_PLACEHOLDER.sub(" ", text).lower())


_SENT_SPLIT = re.compile(r"(?<=[.;:])\s+|\n+")
_DIGITS = re.compile(r"\d+")


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENT_SPLIT.split(text) if s.strip()]


def norm_sentence(s: str) -> str:
    """문장 비교용 정규화: 숫자 → 0, 토큰화 후 공백 결합."""
    return " ".join(tokenize(_DIGITS.sub("0", s)))


class TemplateFilter:
    """풀에서 자주 반복되는 서식 문장(템플릿)을 찾아 검색 입력에서 지운다.

    - fit: 정규화 문장이 풀 문서의 min_df_frac 이상에 나오면 템플릿으로 본다 (라벨은 쓰지 않음)
    - transform: 템플릿 문장을 지운 텍스트. 남는 내용이 없으면 원문을 그대로 쓴다
      (전부 서식으로 된 판독문, 예: 정상 판독은 원문끼리 비교되게 한다)
    """

    def __init__(self, min_df_frac: float = 0.05):
        self.min_df_frac = min_df_frac
        self.templates: set[str] = set()
        self.min_df = 0

    def fit(self, texts: Sequence[str]) -> "TemplateFilter":
        from collections import Counter

        df = Counter(s for t in texts for s in {norm_sentence(x) for x in split_sentences(t)} if s)
        self.min_df = max(2, int(-(-self.min_df_frac * len(texts) // 1)))
        self.templates = {s for s, c in df.items() if c >= self.min_df}
        return self

    def residual(self, text: str) -> str:
        """템플릿 문장을 뺀 나머지 (비어 있을 수 있음)."""
        return " ".join(s for s in split_sentences(text) if norm_sentence(s) not in self.templates)

    def transform(self, text: str) -> str:
        r = self.residual(text)
        return r if tokenize(r) else text


def load_embedder(model_name: str, device: str | None = None) -> Callable[[Sequence[str]], np.ndarray]:
    """sentence-transformers 임베더 (로컬 캐시만 사용, L2 정규화)."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device, local_files_only=True)

    def embed(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), batch_size=32, normalize_embeddings=True,
                            convert_to_numpy=True, show_progress_bar=False).astype("float32")

    return embed


def rrf(rankings: Sequence[Sequence[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion. rankings: 문서 인덱스의 순위 리스트들."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores


@dataclass
class Hit:
    index: int      # 풀 내 위치
    id: str
    score: float    # 방법별 점수 (bm25 점수 / cosine / RRF)


class HybridRetriever:
    def __init__(self, ids: Sequence[str], texts: Sequence[str], embeddings: np.ndarray | None = None,
                 embed_fn: Callable[[Sequence[str]], np.ndarray] | None = None, rrf_k: int = 60):
        self.ids = list(ids)
        self.texts = list(texts)
        self.rrf_k = rrf_k
        self.embed_fn = embed_fn
        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in self.texts])
        self.index = None
        if embeddings is None and embed_fn is not None:
            embeddings = embed_fn(self.texts)
        if embeddings is not None:
            import faiss

            self.index = faiss.IndexFlatIP(embeddings.shape[1])
            self.index.add(np.ascontiguousarray(embeddings, dtype="float32"))

    def __len__(self) -> int:
        return len(self.ids)

    def _bm25_rank(self, query: str, exclude: set[int]) -> tuple[list[int], np.ndarray]:
        scores = self.bm25.get_scores(tokenize(query) or ["_"])
        order = [int(i) for i in np.argsort(-scores, kind="stable") if int(i) not in exclude]
        return order, scores

    def _dense_rank(self, query_vec: np.ndarray, exclude: set[int]) -> tuple[list[int], np.ndarray]:
        if self.index is None:
            raise RuntimeError("dense 검색에 임베딩이 필요함")
        n = len(self)
        sims, idx = self.index.search(query_vec.reshape(1, -1).astype("float32"), n)
        scores = np.empty(n, dtype="float32")
        scores[idx[0]] = sims[0]
        order = [int(i) for i in idx[0] if int(i) not in exclude]
        return order, scores

    def search(self, query: str, k: int, method: Method = "hybrid", query_vec: np.ndarray | None = None,
               exclude: Sequence[int] = ()) -> list[Hit]:
        """상위 k개. exclude: 제외할 풀 인덱스 (leave-one-out 등)."""
        ex = set(exclude)
        if method in ("dense", "hybrid") and query_vec is None:
            if self.embed_fn is None:
                raise RuntimeError("query_vec 또는 embed_fn 필요")
            query_vec = self.embed_fn([query])[0]
        if method == "bm25":
            order, s = self._bm25_rank(query, ex)
            return [Hit(i, self.ids[i], float(s[i])) for i in order[:k]]
        if method == "dense":
            order, s = self._dense_rank(query_vec, ex)
            return [Hit(i, self.ids[i], float(s[i])) for i in order[:k]]
        b, _ = self._bm25_rank(query, ex)
        d, _ = self._dense_rank(query_vec, ex)
        fused = rrf([b, d], self.rrf_k)
        top = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [Hit(i, self.ids[i], fused[i]) for i in top]
