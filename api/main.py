"""CDE Engine API (FastAPI). 외부 URL을 부르지 않는다. LLM은 로컬 vLLM만.

  GET  /health                      LLM 연결, 로드된 도메인
  GET  /domains                     도메인 목록 (필드·규칙 id·풀 크기)
  GET  /domains/{name}/samples      데모용 합성 eval 레코드
  POST /classify                    분류 + 근거
  POST /search                      유사 사례 검색
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from engine.schema import load_records
from engine.service import EngineRegistry

app = FastAPI(title="CDE Engine", version="0.1.0",
              description="On-prem LLM classification with rule injection and hybrid retrieval. 판정 보조용.")
registry = EngineRegistry()


class ClassifyRequest(BaseModel):
    domain: str = "mri_epilepsy"
    text: str = Field(min_length=1, max_length=20000)
    use_rule: bool = True
    use_rag: bool = False


class SearchRequest(BaseModel):
    domain: str = "mri_epilepsy"
    text: str = Field(min_length=1, max_length=20000)
    k: int = Field(default=3, ge=1, le=20)
    method: Literal["bm25", "dense", "hybrid"] = "hybrid"


def _engine(name: str):
    try:
        return registry.get(name)
    except KeyError:
        raise HTTPException(404, f"unknown domain: {name}") from None


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "llm": registry.client.health(), "llm_model": registry.settings.llm_model,
            "domains": registry.available()}


@app.get("/domains")
def domains() -> list[dict[str, Any]]:
    out = []
    for name in registry.available():
        eng = _engine(name)
        d = eng.domain
        out.append({"name": d.name, "description": d.description.strip(), "text_field": d.text_field,
                    "fields": {f: s.model_dump() for f, s in d.fields.items()}, "top_k": d.top_k,
                    "rules": [{"id": r.id, "title": r.title, "body": r.body} for r in eng.classifier.rules],
                    "n_pool": len(eng.classifier.pool), "pool_source": eng.pool_source})
    return out


@app.get("/domains/{name}/samples")
def samples(name: str, n: int = 20) -> list[dict[str, Any]]:
    """데모용 합성 eval 레코드 (정답 라벨 포함)."""
    eng = _engine(name)
    p = eng.domain.file("eval.jsonl")
    return load_records(p)[:n] if p.exists() else []


@app.post("/classify")
def classify(req: ClassifyRequest) -> dict[str, Any]:
    eng = _engine(req.domain)
    if req.use_rag and eng.classifier.retriever is None:
        raise HTTPException(400, "이 도메인에는 검색 풀이 없음")
    return eng.classifier.classify(req.text, use_rule=req.use_rule, use_rag=req.use_rag)


@app.post("/search")
def search(req: SearchRequest) -> list[dict[str, Any]]:
    eng = _engine(req.domain)
    clf = eng.classifier
    if clf.retriever is None:
        raise HTTPException(400, "이 도메인에는 검색 풀이 없음")
    hits = clf.retriever.search(req.text, req.k, method=req.method)
    d = eng.domain
    return [{"id": h.id, "score": h.score, "text": clf.pool[h.index][d.text_field],
             "labels": {f: clf.pool[h.index].get(f) for f in d.fields}} for h in hits]
