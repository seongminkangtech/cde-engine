"""classify(record, use_rule, use_rag) → 결과 + 근거.

- LLM 출력은 JSON Schema로 강제하고 Pydantic으로 다시 검증한다. 실패는 숨기지 않고 errors 에 남긴다
- 의존 규칙 위반은 고치지 않고 dependency_violations 로 보고한다
- 근거: 적용 규칙 id, 검색 예시(id·점수·라벨), 모델, 지연시간
"""

from __future__ import annotations

from typing import Any, Sequence

from pydantic import ValidationError

from engine.llm_client import LLMClient, LLMOutputError
from engine.prompt import build_messages, load_fewshot, load_rules
from engine.retrieval import HybridRetriever, Method
from engine.schema import Domain


class Classifier:
    def __init__(self, domain: Domain, client: LLMClient, retriever: HybridRetriever | None = None,
                 pool: Sequence[dict[str, Any]] | None = None, method: Method = "hybrid"):
        self.domain = domain
        self.client = client
        self.retriever = retriever
        self.pool = list(pool or [])
        self.method = method
        self.rules = load_rules(domain)
        self.fewshot = load_fewshot(domain)
        if retriever is not None and len(retriever) != len(self.pool):
            raise ValueError("retriever 와 pool 의 크기가 다름")

    def retrieve(self, text: str, k: int | None = None, exclude_ids: Sequence[str] = ()) -> list[dict[str, Any]]:
        if self.retriever is None:
            raise RuntimeError("RAG를 쓰려면 retriever 와 pool 이 필요함")
        k = k or self.domain.top_k
        ex = {i for i, r in enumerate(self.pool) if r["id"] in set(exclude_ids)}
        hits = self.retriever.search(text, k, method=self.method, exclude=sorted(ex))
        return [{**self.pool[h.index], "_score": h.score} for h in hits]

    def classify(self, text: str, *, use_rule: bool = False, use_rag: bool = False,
                 examples: Sequence[dict[str, Any]] | None = None,
                 exclude_ids: Sequence[str] = ()) -> dict[str, Any]:
        """examples 를 주면 검색 대신 그 예시를 넣는다 (평가용 대조 arm)."""
        if examples is not None:
            retrieved = list(examples)
        elif use_rag:
            retrieved = self.retrieve(text, exclude_ids=exclude_ids)
        else:
            retrieved = []
        rules = self.rules if use_rule else []
        msgs = build_messages(self.domain, text, rules=rules, fewshot=self.fewshot, retrieved=retrieved)

        result: dict[str, Any] = {
            "output": None, "raw": None, "valid": False, "errors": [], "dependency_violations": [],
            "evidence": {
                "rules": [r.id for r in rules],
                "retrieved": [{"id": r["id"], "score": r.get("_score"),
                               "labels": {f: r.get(f) for f in self.domain.fields}} for r in retrieved],
                "model": None, "latency_s": None,
            },
        }
        try:
            res = self.client.chat_json(msgs, self.domain.json_schema(), schema_name=self.domain.name, max_tokens=64)
        except LLMOutputError as e:
            result["errors"].append(f"llm_output: {e}")
            return result
        result["raw"] = res.data
        result["evidence"].update(model=res.model, latency_s=round(res.latency_s, 3))
        try:
            out = self.domain.output_model(**res.data).model_dump()
        except ValidationError as e:
            result["errors"].append(f"validation: {e.error_count()} error(s)")
            return result
        result.update(output=out, valid=True, dependency_violations=self.domain.dependency_violations(out))
        return result
