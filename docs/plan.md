# 계획과 진행 상황 (2026-12-02 기준)

## 현재 상태
- 레포 공개 완료 (2026-11-30). 엔진 · API · UI · 폐쇄망 compose · 실데이터 RAG 재시험 · README가 들어가 있다
- 원 논문 출간: Kang SM, Kim S, Choi Y, Koo YS. *Journal of Imaging Informatics in Medicine*, 2026-11-18 online. https://doi.org/10.1007/s10278-026-02533-7 (README "원 연구 / Citation")
- 남은 것은 선택 과제뿐이다 (아래 "남은 선택 과제")

## 이 레포가 보여 주는 것
1. **비정형 → 정형**: 판독문 1건 → JSON Schema로 강제한 구조화 결과 (Pydantic 재검증, 실패는 오류로 노출)
2. **근거 기반**: 응답마다 적용 규칙 id, 검색된 유사 사례(id, 점수, 라벨), 모델, 지연시간
3. **폐쇄망 온프레미스 서빙**: vLLM(OpenAI 호환) + Docker Compose `internal` 네트워크, 오프라인 env, 24GB GPU 1장
4. **RAG가 왜 효과가 없었나**: 실데이터(비식별) 재시험과 원인 분해 (`docs/rag_analysis.md`)

## 정한 원칙
- 원 연구의 **방법만** 가져와 새로 구현한다. 원 연구 코드·원고 문장·표는 옮기지 않고, 논문 결과는 DOI 인용으로만 쓴다
- 레포의 예시·검색 풀·평가 데이터는 모두 합성(`scripts/gen_synthetic.py`)이다
- 실데이터는 **로컬 LLM으로 비식별화한 사본으로만** 다룬다. 비식별화·분류는 closed 네트워크의 `tools` 컨테이너 → `llm`(vLLM)에서 하고, 클라우드 AI 코딩 도구는 레코드 내용을 보지 않고 집계만 확인한다. 비식별 사본·인덱스·예측 원자료는 커밋하지 않는다
- 논문 수치 / 실데이터 재실험 / 합성 결과는 표를 나눈다. 결과는 좋게 보이게 조정하지 않는다
- 도메인 pack은 `mri_epilepsy` 하나다. 엔진은 도메인 무관하게 두고, 새 도메인은 `domains/<name>/` 폴더 하나로 추가한다

## 논문에서 가져온 방법 (방법만)
- 출력 2필드: abnormality(normal/abnormal), finding(7개 카테고리 + none), 의존 규칙 finding=none ⇔ normal
- 규칙 주입: 키워드→라벨 매핑이 아니라 **카테고리 정의와 경계** 규칙. 규칙마다 id (`rules.md` R1–R11, 새로 작성)
- Hybrid 검색: BM25(약어 보존 토크나이저) + dense 임베딩(FAISS), RRF(k=60), 라벨이 달린 유사 사례 top-k를 예시로 제공
- Constrained decoding: vLLM structured outputs + JSON Schema, temperature 0
- 모델: Qwen3.5-9B (bf16, 24GB GPU 1장). 다른 모델과의 비교는 하지 않았다

## RAG 재시험 — 한 것
**질문**: 예시 검색이 효과 없는 이유가 (a) 템플릿화로 이웃이 표면만 닮아서인가, (b) 카테고리당 예시가 부족해서인가, (c) 실험 설계(예시 개수 교란, 라벨 복사)인가?

- [x] 실데이터 템플릿화 지표, 검색 이웃 라벨 일치율, 풀 크기 곡선 (LLM 없음, `scripts/retrieval_probe.py`)
- [x] 템플릿 문장 제거 후 검색
- [x] dev 7-arm 탐색 → 설정 고정 → test 9-arm 1회 실행 (`scripts/eval_ablation.py`)
  - baseline / rule / rag / rule+rag, count-matched(무작위 예시 같은 개수), oracle(정답 카테고리 예시), label-shuffled(같은 이웃, 라벨만 섞음), 템플릿 제거 검색 2종
  - finding macro-F1, abnormality 특이도, 카테고리별 F1, paired bootstrap CI (seed 42), 이웃 다수결 라벨 추종률
- 결론과 수치: README "결과" 절, 상세 표·재현 명령은 `docs/rag_analysis.md`

## 남은 선택 과제
- [ ] **합성 통제 실험**: `gen_synthetic.py`로 템플릿 다양성(low/mid/high) × 풀 크기(예: 100/300/900)를 바꿔 같은 arm을 돌린다. 실데이터로는 바꿀 수 없는 변수를 통제해, 다양성이 높을 때 검색 예시가 도움이 되는지 본다. 합성 데이터의 한계(생성기 분포가 곧 정답 구조)를 같이 적는다
- [ ] **데모 영상/GIF**: Streamlit에서 합성 예시 분류 → 적용 규칙·유사 사례 근거 → RAG 켬/끔 비교
- [ ] 검색 품질 기반 게이팅(이웃 합의도가 낮으면 예시를 넣지 않음) — test를 이미 썼으므로 새 평가 데이터가 있을 때

## 범위
| 넣었다 | 넣지 않았다 |
|---|---|
| `mri_epilepsy` domain pack (합성 데이터) | 다른 도메인 pack |
| engine: schema / prompt / retrieval / llm_client / pipeline / service | Ollama CPU 백엔드 |
| `scripts/`: deidentify(로컬 전용 출력) · prepare_real · gen_synthetic · retrieval_probe · eval_ablation | 배치 업로드 UI, QA 에이전트 |
| FastAPI `/classify` `/search` `/domains` `/health` | |
| Streamlit 단건 분류 + Rule/RAG 토글 + 근거 + RAG 켬/끔 비교 | |
| docker-compose 폐쇄망 기동 (`llm`·`api` internal, `ui`만 127.0.0.1) | |
| `docs/rag_analysis.md` + README | |

## 공개 전 체크리스트
- [x] 추적 파일·이력에 실데이터, 원고, `.env`, 가중치, 인덱스, 실데이터 예측 원자료 없음
- [x] 코드·프롬프트·테스트에 실제 판독문 문장, 원고 문장·표 없음
- [x] README에 "모든 예시·평가 데이터는 합성" 명시, 논문 결과와 재실험 결과 분리
- [x] 라이선스(MIT), 사용 모델 라이선스 표기
- [x] 원 논문 서지·DOI 인용
- [x] public 공개 (2026-11-30)
