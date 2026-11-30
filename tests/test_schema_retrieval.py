"""domain pack 스키마, 검색, probe 스모크 (모델·GPU 없이, 합성 문장만)."""

import json

import numpy as np
import pytest
from pydantic import ValidationError

from engine.retrieval import HybridRetriever, rrf, tokenize
from engine.schema import load_domain


def test_domain_schema_and_dependencies():
    dom = load_domain("mri_epilepsy")
    schema = dom.json_schema()
    assert schema["required"] == ["abnormality", "finding"]
    assert "none" in schema["properties"]["finding"]["enum"]
    dom.output_model(abnormality="normal", finding="none")
    with pytest.raises(ValidationError):
        dom.output_model(abnormality="normal", finding="banana")
    assert dom.dependency_violations({"abnormality": "normal", "finding": "none"}) == []
    assert dom.dependency_violations({"abnormality": "normal", "finding": "tumors"})
    assert dom.dependency_violations({"abnormality": "abnormal", "finding": "none"})


def test_tokenize_keeps_abbreviations_and_drops_placeholders():
    toks = tokenize("r/o FCD, s/p ATL. T2-FLAIR high. [DATE] [NAME] 소견")
    assert {"r/o", "s/p", "t2-flair", "소견"} <= set(toks)
    assert "date" not in toks and "name" not in toks


def test_rrf_prefers_items_ranked_high_in_both():
    s = rrf([[0, 1, 2], [1, 0, 2]])
    assert s[0] == s[1] > s[2]


def _fake_embed(texts):
    vocab = ["hippocampal", "atrophy", "resection", "normal", "tumor", "infarct"]
    v = np.array([[t.lower().count(w) for w in vocab] for t in texts], dtype="float32") + 1e-3
    return v / np.linalg.norm(v, axis=1, keepdims=True)


TEXTS = [
    "Right hippocampal atrophy with high signal.",
    "Left hippocampal atrophy and volume loss.",
    "s/p resection cavity in the temporal lobe.",
    "No abnormal finding. normal study.",
    "Enhancing tumor in the frontal lobe.",
]


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_search_methods_and_exclude(method):
    r = HybridRetriever([f"S{i}" for i in range(5)], TEXTS, embed_fn=_fake_embed)
    hits = r.search("hippocampal atrophy", k=2, method=method)
    assert {h.id for h in hits} == {"S0", "S1"}
    hits = r.search(TEXTS[0], k=1, method=method, exclude=[0])
    assert hits[0].id != "S0"


def test_retrieval_probe_smoke(tmp_path, monkeypatch):
    from scripts import retrieval_probe as rp

    labels = ["epileptogenic_lesions", "epileptogenic_lesions", "post_operative_changes", "none", "tumors"]
    recs = [{"id": f"S{i}", "report": t, "finding": l} for i, (t, l) in enumerate(zip(TEXTS * 4, labels * 4))]
    pool, q = tmp_path / "pool.jsonl", tmp_path / "q.jsonl"
    pool.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    q.write_text("\n".join(json.dumps(r) for r in recs[:5]), encoding="utf-8")
    monkeypatch.setattr(rp, "load_embedder", lambda name: _fake_embed)
    rp.main(["--pool", str(pool), "--queries", str(q), "--tag", "t", "--out-dir", str(tmp_path),
             "--pool-sizes", "10", "--repeats", "2"])
    res = json.loads((tmp_path / "t.json").read_text(encoding="utf-8"))
    assert res["dev"]["hybrid"]["match_at_k"] > res["dev"]["hybrid"]["chance_match"]
    assert [r["pool_size"] for r in res["pool_size_curve"]] == [10, 20]


def test_template_filter_strips_repeated_sentences_and_falls_back():
    from engine.retrieval import TemplateFilter

    boiler = "No abnormal signal in the brainstem. Ventricles are normal in size."
    sites = ["hippocampus", "amygdala", "insula", "cuneus", "precuneus", "fornix", "thalamus", "pons", "uncus", "vermis"]
    texts = [f"{boiler} Lesion in the right {s}." for s in sites] + [boiler] * 5
    f = TemplateFilter(0.5).fit(texts)
    assert "Ventricles" not in f.transform(texts[0]) and "hippocampus" in f.transform(texts[0])
    assert f.transform(boiler) == boiler  # 전부 템플릿이면 원문 유지
    assert f.residual(boiler) == ""


def test_retrieval_probe_strip_option(tmp_path, monkeypatch):
    from scripts import retrieval_probe as rp

    recs = [{"id": f"S{i}", "report": t, "finding": "none"} for i, t in enumerate(TEXTS * 4)]
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    monkeypatch.setattr(rp, "load_embedder", lambda name: _fake_embed)
    rp.main(["--pool", str(pool), "--queries", str(pool), "--tag", "s", "--out-dir", str(tmp_path),
             "--pool-sizes", "--strip-min-df-frac", "0.1"])
    res = json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))
    assert res["meta"]["strip_templates"]["n_templates"] > 0


def test_gen_synthetic_deterministic_and_valid(tmp_path):
    from scripts import gen_synthetic as g

    dom = load_domain("mri_epilepsy")
    for div in ("low", "high"):
        g.main(["--diversity", div, "--n-pool", "40", "--n-eval", "10", "--out-dir", str(tmp_path / div)])
    a = (tmp_path / "low" / "pool.jsonl").read_text(encoding="utf-8")
    g.main(["--diversity", "low", "--n-pool", "40", "--n-eval", "10", "--out-dir", str(tmp_path / "again")])
    assert a == (tmp_path / "again" / "pool.jsonl").read_text(encoding="utf-8")
    pool = [json.loads(x) for x in a.splitlines()]
    ev = [json.loads(x) for x in (tmp_path / "low" / "eval.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not ({r["id"] for r in pool} & {r["id"] for r in ev})
    assert {r["finding"] for r in pool} == set(dom.fields["finding"].allowed)
    for r in pool:
        dom.output_model(abnormality=r["abnormality"], finding=r["finding"])
        assert dom.dependency_violations(r) == []
        assert "{" not in r["report"]
    # 다양성이 높으면 고유 문장이 더 많다
    def uniq(p):
        return len({s for x in p.read_text(encoding="utf-8").splitlines() for s in json.loads(x)["report"].split(". ")})
    assert uniq(tmp_path / "high" / "pool.jsonl") > uniq(tmp_path / "low" / "pool.jsonl")
