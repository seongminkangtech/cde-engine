# 계획 — 3일 안에 공개 레포 (2026-11-30 기준)

## 변경 이력
- **2026-11-30 (사용자 변경, 이전 7일 계획보다 우선)**
  - 마감 **2026-12-07 → 2026-12-02**. 채용 지원 포트폴리오용
  - 목적 재정의: 채용 과제(항공 정비 가상 데이터)는 과제 때 따로 한다. 이 레포는 **MRI 판독문 분류 논문을 공고 방식(비정형 기록 정형화 · 근거 기반 RAG · 폐쇄망 온프레미스 LLM 서빙)으로 재구성**한 포트폴리오다
  - 원 연구 자료: `paper/`(원고)는 프로젝트 파악용으로 읽어도 된다. `data/`는 읽지 않는다. 두 폴더 모두 `.gitignore`. 원고 문장·표·리뷰어 답변은 레포에 옮기지 않는다(심사 중). 논문 수치를 README에 쓸지는 사용자 확인 후
  - **RAG 재시험**: 논문에서 예시 검색은 효과가 없었다. 가설 "판독문이 템플릿화되어 있고 데이터가 부족해서"를 합성 데이터로 시험한다. 효과가 여전히 없으면 **그 이유를 근거와 함께 설명하는 것**을 어필 포인트로 삼는다. 결과를 좋게 보이게 조정하지 않는다
- **2026-11-30 (사용자 답변, 위 항목 일부 대체)**
  - `paper/`, `data/` **둘 다 읽어도 된다.** 단 실데이터는 **비식별화한 사본으로만** 작업한다. 비식별 사본·실데이터 인덱스·예측은 `data/` 아래(무시 경로)에만 두고, 레포에는 집계 지표만 남긴다 (`AGENTS.md` 2장 개정)
  - 논문은 출판됨 → 논문 수치는 **인용(DOI)과 함께** README에 쓸 수 있다. 원고 문장·표를 그대로 옮기지는 않는다
  - 모델은 논문 재현에 묶이지 않는다. 24GB 1장에서 도는 더 나은 모델이 있으면 쓴다
  - `aviation_maintenance` pack은 만들지 않는다. 이 레포는 LLM · 폐쇄망 · 배포 역량을 보여 주는 용도다
  - **비식별화는 로컬 LLM으로만** 한다. AI 코딩 에이전트(Claude Code)도 외부 서비스이므로 실데이터 내용을 직접 보지 않는다. 에이전트는 스크립트만 작성·실행하고 출력은 건수·집계만 받는다. 실데이터 처리는 closed 네트워크의 `tools` 컨테이너 → `llm`(vLLM)에서 한다

## 이 레포가 보여 줄 것
1. **비정형 → 정형**: 판독문 1건 → JSON Schema로 강제된 구조화 결과 (Pydantic 재검증, 실패는 오류로 노출)
2. **근거 기반**: 응답마다 적용 규칙 id, 검색된 유사 사례(id, 점수), 모델, 지연시간
3. **폐쇄망 온프레미스 서빙**: vLLM(OpenAI 호환) + Docker Compose `internal` 네트워크, 오프라인 env, 24GB GPU 1장
4. **RAG가 언제 도움이 되는가**: 템플릿 다양성 × 풀 크기 × 4-arm 실험과 원인 분석 (`docs/rag_analysis.md`)

## 논문에서 가져오는 방법 (방법만, 코드·문장·데이터는 가져오지 않음)
- 출력 2필드: abnormality(normal/abnormal), finding(7개 이상 카테고리 + none), 의존 규칙 finding=none ⇔ normal
- Rule Injection: 키워드→라벨 매핑이 아니라 **카테고리 정의와 경계** 규칙. 규칙마다 id
- Hybrid RAG: BM25(약어 보존 토크나이저) + dense 임베딩(FAISS), RRF(k=60), 라벨이 달린 유사 사례 top-k를 예시로 제공
- Constrained decoding: vLLM structured outputs + JSON Schema, temperature 0
- 4-arm: baseline / rule / rag / rule+rag
- 하드웨어: 24GB GPU 1장 (현재 개발 PC도 RTX 3090 24GB)

## RAG 재시험 설계
**두 축으로 시험한다**
- **실데이터(비식별) 축**: 실제 판독문이 얼마나 템플릿화되어 있는지 직접 측정하고(카테고리 내/간 어휘·임베딩 유사도, 이웃 라벨 일치율), pool을 줄이거나 늘려(subsample) 검색 일치율과 LLM 성능이 어떻게 변하는지 본다. 가설을 실제 분포에서 확인하는 주 증거
- **합성 축**: 템플릿 다양성을 직접 조절할 수 있는 통제 실험. "다양성이 높으면 RAG가 도움이 되는가"처럼 실데이터로는 바꿀 수 없는 변수를 시험한다

**질문**: 예시 검색이 효과 없는 이유가 (a) 템플릿화로 이웃이 표면만 닮아서인가, (b) 카테고리당 예시가 부족해서인가, (c) 실험 설계(예시 개수 교란, 라벨 복사)인가?

**합성 데이터 생성기** (`scripts/gen_synthetic.py`, 외부 LLM 없이 규칙 기반·시드 고정 → 다양성을 정확히 조절 가능)
- 카테고리별 소견 구문 + 문장 템플릿 + 부정 표현 + 경계 사례(두 카테고리 단서가 섞인 문장)를 조합
- 조절 변수
  - `template_diversity`: low(카테고리 공통 템플릿 1~2개, 기관 서식처럼) / mid / high(문장 구조·어휘·순서 다양)
  - `pool_size`: 예) 100 / 300 / 900, 논문과 비슷한 **불균형** 분포 유지 (희귀 카테고리 소수)
  - `boundary_rate`: 경계 사례 비율 (규칙이 필요한 어려운 케이스)
- eval 셋은 고정 크기, pool과 id 비중복

**실험 arm** (같은 eval, 같은 모델)
- baseline / rule / rag / rule+rag (논문 재현)
- **count-matched baseline**: 검색 대신 무작위(또는 고정) 예시를 같은 개수 → 예시 개수 효과 분리
- **oracle rag**: 정답과 같은 카테고리 예시를 준다 → 검색이 완벽할 때의 상한
- **label-shuffled rag**: 같은 이웃, 라벨만 섞음 → 모델이 이웃 라벨을 복사하는지 확인

**측정**
- 실데이터 템플릿화 지표: 카테고리 내/간 평균 유사도(BM25·임베딩), 판독문 상위 n-gram 공유율, top-k 이웃 라벨 일치율 (pool 크기별, 카테고리별)
- LLM 없이: 검색 top-k 카테고리 일치율 (diversity × pool_size × 카테고리별) — 가장 싸고 원인을 직접 보여 줌
- LLM: finding macro-F1, abnormality macro-F1·특이도, 카테고리별 F1, paired bootstrap CI (seed 42)
- 오류 분석: rag가 틀린 사례에서 이웃 라벨 다수결과 예측의 일치 비율

**해석 원칙**: 결과는 그대로 쓴다. 합성 데이터라서 생기는 한계(생성기가 만든 분포가 곧 정답 구조)를 분석 문서에 명시한다. 논문 수치 / 실데이터 재실험 / 합성 결과는 표를 나눈다

## 모델 선택
- 기준: 24GB GPU 1장 + vLLM에서 structured outputs가 되는 오픈 웨이트, 상업 이용 가능한 라이선스, 오프라인 서빙
- 12-01 오전: Qwen3.5-9B(논문 모델, 기준점)와 24GB에 들어가는 상위 후보 1~2개(현재 HF 공개 모델 중 확인 후 결정, 예: 더 큰 Qwen3.5 계열 양자화본, gpt-oss-20b)를 **비식별 dev set**에서 비교해 하나를 고른다. test set은 최종 1회만 쓴다
- 임베딩: bge-base-en-v1.5 기준, 여유 있으면 다국어/최신 임베딩 1개 비교

## 범위
| 넣는다 | 뺀다 (시간 남으면) |
|---|---|
| `mri_epilepsy` domain pack (합성 데이터 + 로컬 비식별 실데이터 로더) | 항공 정비 pack (만들지 않음) |
| engine: schema / prompt / retrieval / llm_client / pipeline | Ollama CPU 백엔드 |
| `scripts/deidentify.py`(로컬 전용 출력), `gen_synthetic.py`, `build_index.py`, `eval_ablation.py`, `retrieval_probe.py` | 배치 업로드 UI, QA 에이전트 |
| FastAPI `/classify` `/search` `/health` | 데모 영상 (12-02 저녁 여유 시 짧은 GIF/영상) |
| Streamlit 단건 분류 + Rule/RAG 토글 + 근거 카드 | |
| docker-compose 폐쇄망 기동 | |
| `docs/rag_analysis.md` + README | |

## 일정
| 날짜 | 작업 | 완료 기준 |
|---|---|---|
| **11-30 (오늘)** | `.gitignore`(paper/, data/) ✅, 계획 확정, 첫 커밋. `scripts/deidentify.py` → `data/deid/`(pool/dev/test, 환자 단위 분할 유지). `domains/mri_epilepsy/` (domain.yaml, rules.md — 규칙은 새로 작성), `engine/schema.py`·`prompt.py`·`retrieval.py`, `gen_synthetic.py`(다양성·풀 크기 조절) | 비식별 사본 생성·검수 결과(집계만) 보고, 스키마·생성기 테스트 통과, 합성 pool/eval 생성 |
| **12-01** (RAG 재시험 1일차) | 실데이터 템플릿화 지표 + `retrieval_probe.py` 검색 일치율 grid (LLM 불필요, 실데이터·합성 둘 다). `llm_client.py`(vLLM guided JSON) + `pipeline.py`, vLLM 기동, dev set 모델 선택. `eval_ablation.py` 7-arm 실행 (실데이터 pool 크기별 + 합성 diversity × pool_size, 밤새 배치) | 템플릿화·일치율 표, CLI로 1건 분류+근거, ablation 원자료(`data/`·`outputs/`) 저장 |
| **12-02** (RAG 재시험 2일차 + 마감) | 결과 집계·bootstrap CI, `docs/rag_analysis.md`(효과 유무와 이유를 근거로). FastAPI + Streamlit 최소 화면, docker-compose(internal 네트워크·오프라인 env), README, 공개 전 체크리스트 | `pytest` 통과(LLM mock), compose로 외부 차단 기동, 분석 문서, README. public 전환은 사용자 확인 후 |

시간이 부족하면 줄이는 순서: 데모 영상 → Streamlit(→ API만) → grid 크기(pool_size 2단계, diversity 2단계) → oracle/shuffled arm. **RAG 분석 문서와 폐쇄망 compose는 줄이지 않는다.**

## 정해야 할 것
- [x] `AGENTS.md` 2장 개정 (paper/·data/ 읽기 허용, 비식별 사본으로만 작업) — 11-30
- [x] 항공 정비 pack 제외 — 11-30
- [ ] 논문 DOI·서지 정보 (사용자에게 받기)
- [ ] LLM 최종 선택 (12-01 dev set 비교 후)
- [ ] 비식별화 범위 확인: 제거 대상(환자 ID, 등록번호, 날짜, 이름, 기관·의사명 등)과 날짜 처리 방식

## 공개 전 체크리스트
- [ ] `git ls-files`에 `paper/`, `data/`, `.env`, 가중치, 인덱스, 실데이터 예측 원자료 없음
- [ ] 코드·프롬프트·테스트·커밋 이력에 실제 판독문 문장, 원고 문장·표 없음
- [ ] README에 "모든 예시·평가 데이터는 합성" 명시, 논문 결과와 합성 결과 분리
- [x] 라이선스(MIT), 사용 모델 라이선스 표기 — 11-30
- [x] public 전환·push (사용자 확인, 2026-11-30)
