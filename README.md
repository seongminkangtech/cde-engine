# CDE Engine

외부로 반출할 수 없는 기관 기록(예: 뇌 MRI 판독문)을 **기관 내부망에서 돌아가는 오픈소스 LLM**으로 정형화하고, 판단 근거(적용 규칙, 유사 사례)를 함께 돌려주는 분류 엔진입니다. [출판된 연구](#원-연구--citation)(뇌전증 MRI 판독문 8분류, 온프레미스 LLM + 규칙 주입 + 예시 검색)의 방법을 서비스 형태로 새로 구현했고, 연구에서 풀지 못한 질문인 **"예시 검색(RAG)은 왜 효과가 없었나"를 실데이터로 다시 시험해 원인을 분해**했습니다.

> **판정 보조용 데모입니다.** 레포에 커밋된 예시·검색 풀·평가 데이터는 모두 합성 데이터입니다. 실데이터 재실험은 기관 PC 안에서 로컬 LLM으로 비식별화한 사본으로만 수행했고, 레포에는 집계 지표만 있습니다.

![RAG 켬/끔 비교 화면 (합성 예시)](docs/images/ui_compare.jpg)

## 보여 주는 것

| 역량 | 이 레포에서 |
|---|---|
| 비정형 → 정형 | 판독문 1건 → JSON Schema로 강제한 구조화 출력(vLLM structured outputs), Pydantic 재검증. 검증 실패·의존 규칙 위반은 숨기지 않고 응답에 남김 |
| 근거 기반 RAG | BM25(약어 보존) + dense(bge, FAISS) → RRF. 응답마다 적용 규칙 id, 유사 사례 id·점수·라벨, 모델, 지연시간 |
| 폐쇄망 온프레미스 서빙 | vLLM(OpenAI 호환) + Docker Compose. `llm`·`api`는 `internal` 네트워크(외부 차단), 오프라인 env, LLM 클라이언트는 외부 호스트 요청을 코드에서 차단. 24 GB GPU 1장(RTX 3090) |
| 평가·판단 근거 | 9-arm ablation, paired bootstrap CI, 라벨 복사율, 설정 고정 후 test 1회 실행, 재현 명령·실행 간 변동까지 기록 ([분석 노트](docs/rag_analysis.md)) |
| 데이터 거버넌스 | 실데이터는 로컬 LLM으로만 비식별화·분류. 코딩 에이전트(클라우드)는 레코드 내용을 보지 않고 집계만 확인 (아래 [데이터와 보안](#데이터와-보안)) |

## 구조

```mermaid
flowchart LR
  subgraph edge["edge 망 (127.0.0.1:8501)"]
    UI["ui<br/>Streamlit"]
  end
  subgraph closed["closed 망 (internal: true, 외부 차단)"]
    API["api<br/>FastAPI"]
    LLM["llm<br/>vLLM · Qwen3.5-9B"]
    IDX[("검색 풀<br/>BM25 + FAISS")]
  end
  DP["domains/mri_epilepsy<br/>domain.yaml · rules.md<br/>fewshot · pool(합성)"]
  UI -->|/classify /search| API
  API -->|guided JSON| LLM
  API --- IDX
  DP --> API
```

```
engine/     도메인 무관 엔진
  schema.py      domain.yaml → Pydantic 모델 + JSON Schema + 의존 규칙 검사
  prompt.py      필드 설명 + 규칙(rules.md) + 고정 예시 + 검색 예시 → 메시지
  retrieval.py   BM25 + dense + RRF, 템플릿 문장 필터(TemplateFilter)
  llm_client.py  OpenAI 호환 로컬 클라이언트, JSON Schema 강제, 외부 호스트 차단
  pipeline.py    classify(text, use_rule, use_rag) → 출력 + 검증 + 근거
  service.py     도메인별 분류기·검색 풀 로딩, 임베딩 캐시
api/main.py   FastAPI
ui/app.py     Streamlit
domains/mri_epilepsy/   domain.yaml · rules.md(R1–R11) · fewshot.jsonl · pool.jsonl · eval.jsonl (합성)
scripts/      gen_synthetic · deidentify · prepare_real · retrieval_probe · eval_ablation
```

엔진 코드에는 도메인 지식이 없습니다. 필드·허용값·규칙·예시는 전부 `domains/<name>/`에 있고, 새 도메인은 폴더 하나를 추가하면 됩니다.

## 실행

```bash
cp .env.example .env                      # HF_TOKEN은 비공개 모델일 때만
docker compose run --rm model-download    # 온라인 1회: Qwen3.5-9B, bge-base-en-v1.5 → ./models
docker compose build                      # 온라인 1회: 앱 이미지
docker compose up -d llm api ui           # 이후 오프라인 기동 → http://127.0.0.1:8501
```

```bash
# API 예시 (api 컨테이너 안 또는 closed 망에서)
curl -s localhost:8080/classify -H 'content-type: application/json' \
  -d '{"text": "Findings: Old infarction in the left MCA territory. Conclusion: Chronic infarction.", "use_rule": true, "use_rag": true}'
```

응답(요약):
```json
{"output": {"abnormality": "abnormal", "finding": "stroke"}, "valid": true, "errors": [],
 "dependency_violations": [],
 "evidence": {"rules": ["R1", "...", "R11"],
              "retrieved": [{"id": "SYNP00214", "score": 0.0325, "labels": {"abnormality": "abnormal", "finding": "stroke"}}],
              "model": "Qwen/Qwen3.5-9B", "latency_s": 0.85}}
```

테스트(GPU·LLM 불필요, LLM 호출은 mock): `python -m pytest -q`

## 결과: 예시 검색(RAG)은 왜 효과가 없었나

원 연구에서는 기관 분류 기준을 담은 규칙은 효과가 있었지만, 유사 판독문 검색은 효과가 없었습니다. "판독문이 템플릿화되어 있고 데이터가 부족하기 때문"이라는 가설을 같은 실데이터(로컬 비식별 사본: pool 901, dev 99, test 206)로 다시 시험했습니다. 아래 수치는 이 레포의 스크립트 출력이며, 논문 수치와 섞지 않았습니다. 자세한 표·재현 명령은 [docs/rag_analysis.md](docs/rag_analysis.md)에 있습니다.

**1) 검색이 주는 신호부터 측정 (LLM 없음)**
- 판독문 문장의 **72%가 서식(템플릿) 문장**. 임베딩 유사도는 같은 라벨 0.836 vs 다른 라벨 0.813으로 **분리도 0.024**
- 검색 이웃 3개 중 같은 라벨 비율 ≈ 0.49 (무작위 0.20). 이웃 라벨 다수결 macro-F1 ≈ 0.48 — 모델 단독보다 낮음
- 템플릿 문장을 지우면 dense 검색은 회복(0.42 → 0.53)되지만 이웃 라벨 신호 전체는 거의 그대로

**2) LLM 9-arm (Qwen3.5-9B, test 206건, 설정 고정 후 1회)**

| 비교 (finding macro-F1) | Δ | 95% CI |
|---|---|---|
| 검색 예시 − 기본 | +0.030 | −0.043 ~ +0.110 |
| 무작위 예시 − 기본 | −0.053 | −0.127 ~ +0.024 |
| **정답 라벨 예시(oracle) − 검색 예시** | **+0.130** | +0.063 ~ +0.192 |
| **같은 이웃·라벨만 섞음 − 검색 예시** | **−0.085** | −0.162 ~ −0.014 |
| 템플릿 제거 검색 − 검색 | −0.010 | −0.088 ~ +0.060 |

| 이웃 다수결 라벨이 틀렸을 때 그 라벨을 따른 비율 | test | dev |
|---|---|---|
| 예시 없음 (같은 이웃 기준, 우연 일치) | 0.17 | 0.14 |
| 검색 예시 | **0.36** | **0.37** |

**결론**: "예시로 배우기"는 작동합니다(oracle +0.13~0.16). 하지만 템플릿화된 판독문과 적은 희귀 사례 때문에 검색이 같은 라벨 예시를 절반 정도만 찾고, 모델은 넣어 준 예시의 라벨을 실제로 따라갑니다(라벨을 섞으면 유의하게 하락, 틀린 다수결을 두 배 이상 추종). 좋은 이웃과 틀린 이웃의 효과가 상쇄되어 순효과가 0 근처에 머뭅니다. **예시 검색을 넣기 전에 "검색된 예시의 라벨 정확도"를 먼저 재고, 모델 단독보다 낮으면 넣지 않는 것**이 실무적 결론입니다.

규칙(rules.md)은 주 소견 F1은 바꾸지 않았지만 정상 판독 재현율(특이도)을 0.26 → 0.77로 올리고 의존 규칙 위반을 19 → 1건으로 줄였습니다.

한계: 단일 기관·단일 모델·k = 3, 희귀 카테고리 표본이 적음, 다중 비교 미보정(사전 지정한 주 비교 6개 외는 탐색), vLLM 배치 처리로 실행 간 ±0.04 변동.

## 데이터와 보안

- 레포에는 실데이터가 없습니다. `domains/mri_epilepsy/*.jsonl`은 `scripts/gen_synthetic.py`(규칙 기반, 시드 고정)로 만든 합성 판독문입니다
- 실데이터 처리 흐름: 원본(기관 PC) → `scripts/deidentify.py`(정규식 + **로컬 vLLM**, closed 망 `tools` 컨테이너) → 비식별 사본 → 평가. 출력·로그는 건수와 집계만 남깁니다
- `engine/llm_client.py`는 loopback·사설망·허용 목록 밖의 LLM 주소로는 요청을 보내지 않습니다
- 비식별 사본·인덱스·예측 원자료는 `.gitignore` 경로(`data/`)에만 둡니다

## 원 연구 / Citation

이 레포는 아래 논문의 방법을 새로 구현한 것입니다. 원 연구 코드는 쓰지 않았고, 위 결과 수치는 논문 수치가 아니라 이 레포의 재실험 결과입니다.

> Kang SM, Kim S, Choi Y, Koo YS. On-Premises Open-Weight Large Language Models for Classifying Epilepsy Brain MRI Reports: A Retrospective Study. *Journal of Imaging Informatics in Medicine*. Published online 2026-11-18. https://doi.org/10.1007/s10278-026-02533-7

## 참고

- 코드 라이선스: MIT ([LICENSE](LICENSE))
- 사용 모델: [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) — 각 모델 카드의 라이선스를 따릅니다
