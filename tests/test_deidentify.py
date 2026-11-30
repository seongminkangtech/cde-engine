"""비식별화: 정규식·span 치환·출력 경로 제한. 모든 입력은 합성 문장이다."""

import json
from collections import Counter

import pandas as pd
import pytest

from scripts import deidentify as d


def test_regex_scrub_removes_dates_ids_contacts():
    stats = Counter()
    text = ("Synthetic note. MRI 2024-01-02 and 2023.5.7, f/u 3/14/2022. "
            "Reg 12345678, tel 010-1234-5678, mail a.b@example.com, 900101-1234567.")
    out = d.regex_scrub(text, stats)
    for s in ["2024-01-02", "2023.5.7", "3/14/2022", "12345678", "010-1234-5678", "a.b@example.com", "900101-1234567"]:
        assert s not in out
    assert stats["regex:DATE"] >= 3


def test_regex_keeps_medical_tokens():
    text = "Rt hippocampal T2/FLAIR high signal, r/o FCD, s/p ATL, 3 mm lesion, 1.5T."
    assert d.regex_scrub(text, Counter()) == text


def test_apply_spans_only_replaces_present_text():
    stats = Counter()
    out = d.apply_spans(
        "Read by Dr. Hong Gildong at Example Hospital.",
        [{"text": "Hong Gildong", "type": "NAME"}, {"text": "Example Hospital", "type": "ORGANIZATION"},
         {"text": "Not There", "type": "NAME"}, {"text": "x", "type": "NAME"}],
        stats,
    )
    assert out == "Read by Dr. [NAME] at [ORGANIZATION]."
    assert stats["llm:not_found"] == 1 and stats["llm:skipped"] == 1


def test_run_writes_only_under_data(tmp_path, monkeypatch, capsys):
    src = tmp_path / "in.csv"
    pd.DataFrame({
        "pid": ["P1", "P1", "P2"],
        "report": ["Synthetic, 2024-01-02, Dr. Kim Cheolsu", "normal study", "s/p ATL"],
        "finding": ["tumor", "none", "post-op"],
    }).to_csv(src, index=False)

    fake_data = tmp_path / "data"
    monkeypatch.setattr(d, "DATA_DIR", fake_data)
    monkeypatch.setattr(d, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(d, "make_llm_scrubber",
                        lambda: lambda t, s: d.apply_spans(t, [{"text": "Kim Cheolsu", "type": "NAME"}], s))

    out = fake_data / "deid" / "out.jsonl"
    d.main(["run", str(src), "--text-cols", "report", "--keep-cols", "finding",
            "--group-col", "pid", "--out", str(out)])
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["R00001", "R00002", "R00003"]
    assert [r["group"] for r in rows] == ["G00001", "G00001", "G00002"]
    assert "pid" not in rows[0]
    assert rows[0]["report"] == "Synthetic, [DATE], Dr. [NAME]"
    # 화면 출력에 텍스트가 없어야 한다
    printed = capsys.readouterr().out
    assert "Synthetic" not in printed and "s/p ATL" not in printed

    with pytest.raises(SystemExit):
        d.main(["run", str(src), "--text-cols", "report", "--out", str(tmp_path / "outside.jsonl"), "--no-llm"])


def test_failed_llm_drops_text(tmp_path, monkeypatch):
    src = tmp_path / "in.csv"
    pd.DataFrame({"report": ["Synthetic, Dr. Kim Cheolsu"], "finding": ["none"]}).to_csv(src, index=False)
    monkeypatch.setattr(d, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(d, "REPO_ROOT", tmp_path)

    def failing(t, s):
        raise d.DeidFailed("x")

    monkeypatch.setattr(d, "make_llm_scrubber", lambda: failing)
    out = tmp_path / "data" / "o.jsonl"
    d.main(["run", str(src), "--text-cols", "report", "--keep-cols", "finding", "--out", str(out)])
    row = json.loads(out.read_text(encoding="utf-8"))
    assert row["report"] is None and row["deid_ok"] is False
