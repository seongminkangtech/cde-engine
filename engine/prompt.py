"""필드 설명 + 규칙 + 예시(고정 few-shot, 검색 예시) → chat 메시지.

도메인 지식은 domains/<name>/ 의 domain.yaml, rules.md, fewshot.jsonl 에서만 온다.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from engine.schema import Domain, load_records

_RULE_HEAD = re.compile(r"^###\s+(?P<id>[A-Za-z0-9_-]+)\s*:\s*(?P<title>.+)$")


@dataclass(frozen=True)
class Rule:
    id: str
    title: str
    body: str


def load_rules(domain: Domain) -> list[Rule]:
    """rules.md 의 '### <id>: <제목>' 블록을 읽는다 (HTML 주석은 무시)."""
    p = domain.file("rules.md")
    if not p.exists():
        return []
    text = re.sub(r"<!--.*?-->", "", p.read_text(encoding="utf-8"), flags=re.S)
    rules, cur, buf = [], None, []
    for line in text.splitlines():
        m = _RULE_HEAD.match(line.strip())
        if m:
            if cur:
                rules.append(Rule(cur[0], cur[1], "\n".join(buf).strip()))
            cur, buf = (m["id"], m["title"].strip()), []
        elif cur:
            buf.append(line)
    if cur:
        rules.append(Rule(cur[0], cur[1], "\n".join(buf).strip()))
    return rules


def load_fewshot(domain: Domain) -> list[dict[str, Any]]:
    p = domain.file("fewshot.jsonl")
    return load_records(p) if p.exists() else []


def _labels(domain: Domain, rec: dict[str, Any]) -> str:
    return json.dumps({f: rec[f] for f in domain.fields}, ensure_ascii=False)


def _example_block(domain: Domain, recs: Sequence[dict[str, Any]], header: str) -> str:
    parts = [header]
    for i, r in enumerate(recs, 1):
        score = f" (similarity {r['_score']:.3f})" if "_score" in r else ""
        parts.append(f"Example {i}{score}:\nRecord: {r[domain.text_field]}\nOutput: {_labels(domain, r)}")
    return "\n\n".join(parts)


def build_messages(domain: Domain, text: str, *, rules: Sequence[Rule] = (),
                   fewshot: Sequence[dict[str, Any]] = (),
                   retrieved: Sequence[dict[str, Any]] = ()) -> list[dict[str, str]]:
    """분류 요청 메시지. rules/retrieved 가 비면 해당 블록을 넣지 않는다."""
    field_lines = []
    for name, spec in domain.fields.items():
        field_lines.append(f'- "{name}": {spec.description.strip()} Allowed values: {", ".join(spec.allowed)}.')
    dep_lines = [
        "- If " + ", ".join(f"{k} = {v}" for k, v in d.if_.items()) + ", then "
        + ", ".join(f"{k} = {v}" for k, v in d.then.items()) + "."
        for d in domain.dependencies
    ]
    system = [
        "You are a careful classifier of institutional records. " + domain.description.strip(),
        "Output fields:\n" + "\n".join(field_lines),
    ]
    if dep_lines:
        system.append("Consistency rules:\n" + "\n".join(dep_lines))
    if rules:
        system.append("Institutional classification rules:\n"
                      + "\n".join(f"[{r.id}] {r.title}: {r.body}" for r in rules))
    if retrieved:
        system.append("Similar past records from this institution, with verified labels, are provided as "
                      "additional reference. Use them as evidence, but classify the new record on its own content.")
    system.append("Respond with a single JSON object containing only the output fields.")

    user = []
    if fewshot:
        user.append(_example_block(domain, fewshot, "Examples:"))
    if retrieved:
        user.append(_example_block(domain, retrieved, "Similar records from this institution:"))
    user.append(f"Record to classify:\n{text}")
    return [{"role": "system", "content": "\n\n".join(system)}, {"role": "user", "content": "\n\n".join(user)}]
