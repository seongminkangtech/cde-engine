"""API (LLM mock, 가짜 임베더, 합성 풀)."""

import json

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from engine.config import Settings
from engine.llm_client import LLMClient
from engine.service import EngineRegistry


def _fake_embed_factory(name):
    def embed(texts):
        rng = np.random.default_rng(len(texts))
        v = rng.normal(size=(len(texts), 8)).astype("float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    return embed


def _client():
    def handler(req):
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        content = json.dumps({"abnormality": "abnormal", "finding": "tumors"})
        return httpx.Response(200, json={"model": "mock", "choices": [{"message": {"content": content}}]})
    return LLMClient(Settings(llm_base_url="http://localhost:8000/v1", llm_model="mock"),
                     transport=httpx.MockTransport(handler))


@pytest.fixture
def api(tmp_path, monkeypatch):
    from api import main

    reg = EngineRegistry(Settings(index_dir=str(tmp_path / "idx")), client_factory=_client,
                         embedder_factory=_fake_embed_factory)
    monkeypatch.setattr(main, "registry", reg)
    return TestClient(main.app)


def test_health_and_domains(api):
    h = api.get("/health").json()
    assert h["llm"] is True and "mri_epilepsy" in h["domains"]
    d = api.get("/domains").json()[0]
    assert d["name"] == "mri_epilepsy" and d["n_pool"] > 0 and d["pool_source"] == "synthetic"
    assert d["rules"][0]["id"] == "R1"


def test_classify_with_evidence(api):
    r = api.post("/classify", json={"text": "Enhancing mass, r/o tumor.", "use_rule": True, "use_rag": True}).json()
    assert r["valid"] and r["output"]["finding"] == "tumors"
    assert r["evidence"]["rules"] and len(r["evidence"]["retrieved"]) == 3


def test_search_and_samples(api):
    hits = api.post("/search", json={"text": "hippocampal atrophy", "k": 2, "method": "bm25"}).json()
    assert len(hits) == 2 and "labels" in hits[0]
    assert len(api.get("/domains/mri_epilepsy/samples?n=5").json()) == 5


def test_unknown_domain_404(api):
    assert api.post("/classify", json={"domain": "nope", "text": "x"}).status_code == 404
