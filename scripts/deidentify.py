"""실데이터 비식별화 (로컬 전용).

원칙
- 레코드 텍스트는 **로컬 LLM**(engine.llm_client, 외부 호스트 차단)으로만 보낸다
- 화면 출력은 건수·컬럼명·치환 통계뿐이다. 텍스트·샘플은 절대 출력하지 않는다
- 결과는 `data/` 아래(.gitignore)에만 쓴다

처리 순서 (텍스트 컬럼마다)
1. 정규식: 날짜, 전화번호, 주민번호, 이메일, 긴 숫자열(등록번호 등)
2. 로컬 LLM: 사람 이름·기관명·주소 등 정규식으로 못 잡는 식별자를 span으로 받아 치환
   (LLM이 돌려준 문자열이 원문에 실제로 있을 때만 치환)
3. ID 컬럼은 순번 ID(`R00001`)로 바꾸고, 원 ID와의 대응표는 만들지 않는다
   (같은 환자 여부가 필요하면 --group-col 로 그룹 순번만 남긴다)

사용 예
  python scripts/deidentify.py inspect data/processed/test_209.xlsx
  python scripts/deidentify.py run data/processed/test_209.xlsx --text-cols report \
      --keep-cols abnormality finding --out data/deid/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

PHI_TYPES = ["NAME", "ID", "DATE", "LOCATION", "CONTACT", "ORGANIZATION", "OTHER"]

# 정규식 규칙: (타입, 패턴). 순서대로 적용한다
REGEX_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("CONTACT", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("ID", re.compile(r"\b\d{6}-?[1-4]\d{6}\b")),  # 주민등록번호 형태
    ("CONTACT", re.compile(r"\b0\d{1,2}[-\s.]?\d{3,4}[-\s.]?\d{4}\b")),  # 전화번호
    ("DATE", re.compile(r"\b(19|20)\d{2}\s*[-./년]\s*\d{1,2}\s*[-./월]\s*\d{1,2}\s*일?")),  # 2024-01-02, 2024.1.2, 2024년 1월 2일
    ("DATE", re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-](19|20)?\d{2}\b")),  # 01/02/2024, 1-2-24
    ("DATE", re.compile(r"\b(19|20)\d{6}\b")),  # 20240102
    ("ID", re.compile(r"\b\d{7,}\b")),  # 등록번호 등 긴 숫자열
]

LLM_SYSTEM = (
    "You are a de-identification tool for radiology reports. "
    "Return every substring that could identify a patient, clinician, or institution: "
    "person names, hospital or department names with proper nouns, addresses, phone numbers, "
    "record or accession numbers, and explicit dates. "
    "Do NOT return medical terms, anatomy, imaging sequences (e.g. T2, FLAIR), abbreviations "
    "(e.g. r/o, s/p, Rt, Lt), measurements, or placeholders already in square brackets. "
    "Copy each substring exactly as it appears. List each distinct substring only once. "
    "Return an empty list if there is none."
)

LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "spans": {
            "type": "array",
            "maxItems": 40,
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "type": {"type": "string", "enum": PHI_TYPES},
                },
                "required": ["text", "type"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["spans"],
    "additionalProperties": False,
}

class DeidFailed(RuntimeError):
    """로컬 LLM 비식별화 실패. 해당 레코드 텍스트는 저장하지 않는다."""


PLACEHOLDER = re.compile(r"\[[A-Z]+\]")


def regex_scrub(text: str, stats: Counter) -> str:
    """정규식으로 식별자를 [TYPE]으로 치환한다."""
    for kind, pat in REGEX_RULES:
        text, n = pat.subn(f"[{kind}]", text)
        if n:
            stats[f"regex:{kind}"] += n
    return text


def apply_spans(text: str, spans: Iterable[dict], stats: Counter) -> str:
    """LLM이 준 span을 원문에서 찾아 치환한다. 원문에 없는 span은 버린다."""
    # 긴 span부터 치환해 부분 문자열 충돌을 줄인다
    for sp in sorted(spans, key=lambda s: -len(s.get("text", ""))):
        s, kind = sp.get("text", "").strip(), sp.get("type", "OTHER")
        if len(s) < 2 or PLACEHOLDER.fullmatch(s) or kind not in PHI_TYPES:
            stats["llm:skipped"] += 1
            continue
        n = text.count(s)
        if n == 0:
            stats["llm:not_found"] += 1
            continue
        text = text.replace(s, f"[{kind}]")
        stats[f"llm:{kind}"] += n
    return text


def make_llm_scrubber() -> Callable[[str, Counter], str]:
    """로컬 LLM 기반 치환 함수. 외부 호스트면 LLMClient 생성 단계에서 막힌다."""
    from engine.llm_client import LLMClient, LLMOutputError

    client = LLMClient()
    if not client.health():
        sys.exit(f"로컬 LLM 서버에 연결할 수 없음: {client.settings.llm_base_url}")

    def scrub(text: str, stats: Counter) -> str:
        if not text.strip():
            return text
        msgs = [{"role": "system", "content": LLM_SYSTEM}, {"role": "user", "content": text}]
        last_err: Exception | None = None
        for max_tokens in (1024, 2048):
            try:
                res = client.chat_json(msgs, LLM_SCHEMA, schema_name="phi_spans", max_tokens=max_tokens)
            except LLMOutputError as e:  # 잘린 JSON 등 → 한 번 더 길게
                last_err = e
                continue
            # 중복 span 제거
            uniq = {(sp.get("text"), sp.get("type")): sp for sp in res.data.get("spans", [])}
            return apply_spans(text, uniq.values(), stats)
        raise DeidFailed(str(last_err))

    return scrub



def deidentify_text(text: str, stats: Counter, llm_scrub: Callable[[str, Counter], str] | None) -> str:
    text = regex_scrub(text, stats)
    if llm_scrub is not None:
        text = llm_scrub(text, stats)
    return text


def _ensure_under_data(path: Path) -> Path:
    path = path.resolve()
    if DATA_DIR.resolve() not in path.parents:
        sys.exit(f"출력은 data/ 아래에만 쓸 수 있음: {path}")
    return path


def _read_table(path: Path):
    import pandas as pd

    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".json":
        return pd.read_json(path)
    sys.exit(f"지원하지 않는 형식: {path.suffix}")


def cmd_inspect(args: argparse.Namespace) -> None:
    """행 수, 컬럼명, 타입, 결측 수만 출력한다 (값은 출력하지 않음)."""
    df = _read_table(Path(args.input))
    print(f"rows={len(df)}")
    for c in df.columns:
        s = df[c]
        avg_len = s.dropna().astype(str).str.len().mean() if s.notna().any() else 0
        print(f"  {c!s:40} dtype={s.dtype!s:10} nonnull={int(s.notna().sum()):5} "
              f"nunique={int(s.nunique()):5} avg_len={avg_len:.0f}")


def cmd_run(args: argparse.Namespace) -> None:
    df = _read_table(Path(args.input))
    missing = [c for c in [*args.text_cols, *args.keep_cols, *([args.group_col] if args.group_col else [])]
               if c not in df.columns]
    if missing:
        sys.exit(f"없는 컬럼: {missing}")
    out = _ensure_under_data(Path(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)

    llm_scrub = None if args.no_llm else make_llm_scrubber()
    stats: Counter = Counter()
    group_ids: dict = {}
    with out.open("w", encoding="utf-8") as f:
        for i, row in enumerate(df.itertuples(index=False), start=1):
            rec = dict(zip(df.columns, row))
            o: dict = {"id": f"{args.id_prefix}{i:05d}"}
            if args.group_col:
                g = rec[args.group_col]
                o["group"] = group_ids.setdefault(g, f"G{len(group_ids) + 1:05d}")
            o["deid_ok"] = True
            for c in args.text_cols:
                v = rec[c]
                if v is None or (isinstance(v, float) and v != v):
                    o[c] = ""
                    continue
                try:
                    o[c] = deidentify_text(str(v), stats, llm_scrub)
                except DeidFailed:
                    # 정규식만 거친 텍스트를 남기지 않는다 (이름 등 누출 가능) → 텍스트 제외
                    o[c] = None
                    o["deid_ok"] = False
                    stats["failed_records"] += 1
            for c in args.keep_cols:
                v = rec[c]
                o[c] = None if isinstance(v, float) and v != v else v
            f.write(json.dumps(o, ensure_ascii=False, default=str) + "\n")
            stats["rows"] += 1
            if i % 100 == 0:
                print(f"  {i}/{len(df)}", flush=True)

    print(f"wrote {stats['rows']} rows -> {out.relative_to(REPO_ROOT)}")
    for k in sorted(stats):
        if k != "rows":
            print(f"  {k:20} {stats[k]}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect", help="컬럼 구조만 출력")
    pi.add_argument("input")
    pi.set_defaults(func=cmd_inspect)

    pr = sub.add_parser("run", help="비식별화해 data/ 아래 jsonl로 저장")
    pr.add_argument("input")
    pr.add_argument("--text-cols", nargs="+", required=True, help="비식별화할 자유 텍스트 컬럼")
    pr.add_argument("--keep-cols", nargs="*", default=[], help="그대로 남길 라벨 컬럼 (식별자 금지)")
    pr.add_argument("--group-col", help="환자 단위 그룹 컬럼 (순번으로만 대체)")
    pr.add_argument("--id-prefix", default="R")
    pr.add_argument("--out", required=True)
    pr.add_argument("--no-llm", action="store_true", help="정규식만 (테스트용)")
    pr.set_defaults(func=cmd_run)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
