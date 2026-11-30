"""비식별 사본(data/deid) → domain pack 형식(data/real). 로컬 전용, 출력은 건수만.

키 변경: context → report, overall_impression → abnormality, primary_category → finding.
텍스트가 비었거나 비식별 실패(deid_ok=false)인 레코드는 제외하고 건수를 알린다.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RENAME = {"context": "report", "overall_impression": "abnormality", "primary_category": "finding"}


def main() -> None:
    out_dir = ROOT / "data" / "real"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("pool", "dev", "test"):
        kept = dropped = 0
        with open(ROOT / "data" / "deid" / f"{split}.jsonl", encoding="utf-8") as fin, \
                open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as fout:
            for line in fin:
                r = json.loads(line)
                if not r.get("deid_ok") or not (r.get("context") or "").strip():
                    dropped += 1
                    continue
                o = {"id": r["id"], "group": r.get("group")}
                o.update({new: r[old] for old, new in RENAME.items()})
                fout.write(json.dumps(o, ensure_ascii=False) + "\n")
                kept += 1
        print(f"{split}: kept={kept} dropped={dropped}")


if __name__ == "__main__":
    main()
