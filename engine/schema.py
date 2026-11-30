"""domain.yaml → 도메인 설정, Pydantic 출력 모델, JSON Schema."""

from __future__ import annotations

import json
from enum import Enum
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, create_model

DOMAINS_DIR = Path(__file__).resolve().parents[1] / "domains"


class FieldSpec(BaseModel):
    description: str
    allowed: list[str]


class Dependency(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    if_: dict[str, str] = Field(alias="if")
    then: dict[str, str]


class Domain(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    text_field: str
    fields: dict[str, FieldSpec]
    dependencies: list[Dependency] = []
    primary_field: str
    embedding_model: str
    top_k: int = 3
    path: Path | None = None

    @cached_property
    def output_model(self) -> type[BaseModel]:
        """필드마다 허용값만 받는 Pydantic 모델."""
        defs: dict[str, Any] = {}
        for fname, spec in self.fields.items():
            defs[fname] = (Literal[tuple(spec.allowed)], Field(description=spec.description))
        return create_model(f"{self.name}_output", __config__=ConfigDict(extra="forbid"), **defs)

    def json_schema(self) -> dict[str, Any]:
        """LLM guided decoding용 JSON Schema (필드 순서 유지, 추가 필드 금지)."""
        return {
            "type": "object",
            "properties": {
                f: {"type": "string", "enum": spec.allowed, "description": spec.description}
                for f, spec in self.fields.items()
            },
            "required": list(self.fields),
            "additionalProperties": False,
        }

    def dependency_violations(self, output: dict[str, str]) -> list[str]:
        """의존 규칙 위반 목록 (빈 리스트면 일관됨)."""
        out = []
        for dep in self.dependencies:
            if all(output.get(k) == v for k, v in dep.if_.items()):
                for k, v in dep.then.items():
                    if output.get(k) != v:
                        out.append(f"{json.dumps(dep.if_)} → {k}={v} (got {output.get(k)})")
        return out

    def file(self, name: str) -> Path:
        assert self.path is not None
        return self.path / name


def load_domain(name_or_path: str | Path) -> Domain:
    p = Path(name_or_path)
    if not p.exists():
        p = DOMAINS_DIR / str(name_or_path)
    data = yaml.safe_load((p / "domain.yaml").read_text(encoding="utf-8"))
    dom = Domain(**data, path=p)
    if dom.primary_field not in dom.fields:
        raise ValueError(f"primary_field {dom.primary_field!r}가 fields에 없음")
    return dom


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """jsonl 레코드 로드."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
