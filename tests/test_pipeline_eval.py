"""프롬프트·파이프라인·7-arm 평가 (LLM mock, 합성 문장만)."""

import json

import httpx
import numpy as np
import pytest

from engine.config import Settings
from engine.llm_client import LLMClient
from engine.pipeline import Classifier
from engine.prompt import build_messages, load_fewshot, load_rules
from engine.retrieval import HybridRetriever
from engine.schema import load_domain

DOM = load_domain("mri_epilepsy")


def _mock_client(reply):
    """reply(messages) → dict 를 돌려주는 가짜 vLLM."""
    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        content = json.dumps(reply(body["messages"]))
        return httpx.Response(200, json={"model": "mock", "choices": [{"message": {"content": content}}]})

    return LLMClient(Settings(llm_base_url="http://localhost:8000/v1", llm_model="mock"),
                     transport=httpx.MockTransport(handler))


def test_rules_and_fewshot_load():
    rules = load_rules(DOM)
    assert [r.id for r in rules][:3] == ["R1", "R2", "R3"] and all(r.body for r in rules)
    fs = load_fewshot(DOM)
    assert len(fs) == 3 and all("SYNTHETIC" in r["report"] for r in fs)


def test_build_messages_blocks():
    plain = build_messages(DOM, "x", fewshot=load_fewshot(DOM))
    assert "[R1]" not in plain[0]["content"] and "Similar records" not in plain[1]["content"]
    full = build_messages(DOM, "x", rules=load_rules(DOM), fewshot=load_fewshot(DOM),
                          retrieved=[{"id": "P1", "report": "y", "abnormality": "normal", "finding": "none",
                                      "_score": 0.5}])
    assert "[R1]" in full[0]["content"] and "Similar records" in full[1]["content"]
    assert full[1]["content"].rstrip().endswith("x")


POOL = [
    {"id": "P1", "report": "Left hippocampal atrophy with high T2 signal.", "abnormality": "abnormal",
     "finding": "epileptogenic_lesions"},
    {"id": "P2", "report": "s/p right ATL, resection cavity.", "abnormality": "abnormal",
     "finding": "post_operative_changes"},
    {"id": "P3", "report": "No abnormal finding.", "abnormality": "normal", "finding": "none"},
    {"id": "P4", "report": "Enhancing mass, r/o tumor.", "abnormality": "abnormal", "finding": "tumors"},
]


def _fake_embed(texts):
    rng = np.random.default_rng(0)
    v = rng.normal(size=(len(texts), 8)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _retr():
    return HybridRetriever([r["id"] for r in POOL], [r["report"] for r in POOL],
                           embeddings=_fake_embed([r["report"] for r in POOL]), embed_fn=_fake_embed)


def test_classify_valid_with_evidence():
    clf = Classifier(DOM, _mock_client(lambda m: {"abnormality": "abnormal", "finding": "tumors"}),
                     retriever=_retr(), pool=POOL)
    r = clf.classify("mass r/o tumor", use_rule=True, use_rag=True)
    assert r["valid"] and r["output"]["finding"] == "tumors"
    assert r["evidence"]["rules"][0] == "R1" and len(r["evidence"]["retrieved"]) == DOM.top_k
    assert r["evidence"]["model"] == "mock" and r["dependency_violations"] == []


def test_classify_reports_invalid_and_dependency():
    bad = Classifier(DOM, _mock_client(lambda m: {"abnormality": "abnormal", "finding": "banana"}))
    r = bad.classify("x")
    assert not r["valid"] and r["errors"] and r["output"] is None
    dep = Classifier(DOM, _mock_client(lambda m: {"abnormality": "normal", "finding": "tumors"}))
    r = dep.classify("x")
    assert r["valid"] and r["dependency_violations"]


def test_eval_ablation_smoke(tmp_path, monkeypatch):
    from scripts import eval_ablation as ea

    pool = tmp_path / "pool.jsonl"
    ev = tmp_path / "eval.jsonl"
    pool.write_text("\n".join(json.dumps(r) for r in POOL), encoding="utf-8")
    ev.write_text("\n".join(json.dumps({**r, "id": "E" + r["id"]}) for r in POOL), encoding="utf-8")

    def reply(messages):  # 예시 블록에 tumors 가 있으면 tumors 로 답하는 '복사' 모델
        if "tumors" in messages[1]["content"].split("Record to classify")[0].split("Examples:")[-1]:
            return {"abnormality": "abnormal", "finding": "tumors"}
        return {"abnormality": "normal", "finding": "none"}

    monkeypatch.setattr(ea, "load_embedder", lambda name: _fake_embed)
    monkeypatch.setattr(ea, "LLMClient", lambda: _mock_client(reply))
    ea.main(["--pool", str(pool), "--eval", str(ev), "--tag", "t", "--out-dir", str(tmp_path),
             "--workers", "2", "--bootstrap", "50"])
    m = json.loads((tmp_path / "t" / "metrics.json").read_text(encoding="utf-8"))
    assert set(m["arms"]) == set(ea.ALL_ARMS)
    assert m["arms"]["baseline"]["invalid"] == 0
    assert "rag-count_matched" in m["comparisons"]
    rows = (tmp_path / "t" / "preds.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(rows) == len(POOL) * len(ea.ALL_ARMS)
    assert "report" not in json.loads(rows[0])  # 예측 파일에 텍스트를 남기지 않는다


def test_eval_rejects_id_overlap(tmp_path, monkeypatch):
    from scripts import eval_ablation as ea

    p = tmp_path / "p.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in POOL), encoding="utf-8")
    with pytest.raises(SystemExit):
        ea.main(["--pool", str(p), "--eval", str(p), "--tag", "t", "--out-dir", str(tmp_path)])
