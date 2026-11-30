# AGENTS.md — CDE Engine (폐쇄망 문서 분류·검색 엔진)

> 이 파일은 사람과 AI 코딩 에이전트(Claude Code 등)가 함께 따르는 프로젝트 규칙이다.
> Claude Code용 `CLAUDE.md`는 이 파일을 가져오기만 한다 (`@AGENTS.md`).

## 1. 프로젝트 목적
- publish된 논문(오픈소스 LLM + Hybrid RAG + Rule Injection 기반 뇌전증 MRI 판독문 분류)의 **방법과 방향**을 현장 배포 가능한 서비스로 새로 구현한다. 원 연구 코드는 재사용하지 않는다
- 핵심 메시지: "외부 반출이 안 되는 기관 데이터를, 기관 내부망에서 돌아가는 LLM이 정형화·판정하고 근거를 보여준다"
- 공고(비정형 기록 정형화 · 근거 기반 RAG · 폐쇄망 온프레미스 LLM 서빙·배포) 역량을 보여 주는 포트폴리오다
- 엔진은 도메인 무관하게 만들고, 도메인 지식은 **domain pack**에 둔다. 이 레포의 pack은 `mri_epilepsy` 하나다 (항공 정비 pack은 만들지 않음, 2026-11-30 결정)
- 마감: **2026-12-02 공개 레포** (계획: `docs/plan.md`)

## 2. 데이터 규칙 (최우선)
- **레포(커밋·이력)에는 실제 데이터가 한 건도 없다.** 레포에 들어가는 예시·검색 풀·평가셋·테스트 픽스처는 `scripts/gen_synthetic.py`로 만든 합성 데이터다
- 원 연구 자료는 레포 안 `paper/`(원고)와 `data/`(판독문·라벨)에 있고 둘 다 `.gitignore` 대상이다. **둘 다 읽어도 된다** (2026-11-30 사용자 결정)
- **실데이터 내용은 외부(클라우드) LLM에 절대 보내지 않는다. AI 코딩 에이전트(Claude Code 등)도 외부 서비스이므로 `data/`의 레코드 내용(원본·비식별 사본·예측 원자료)을 직접 읽거나 출력하지 않는다.** 에이전트는 스크립트를 작성·실행하되 화면에는 건수·컬럼명·집계 지표만 나오게 한다. 레코드 텍스트를 다루는 처리(비식별화, 분류, 오류 검토)는 **로컬 LLM**(이 PC의 vLLM 등)과 사용자만 한다 (2026-11-30 사용자 결정)
- 실데이터(`data/`)는 **로컬 LLM으로 비식별화한 사본으로만 작업한다.** 비식별화 산출물과 실데이터로 만든 인덱스·예측·중간 결과는 `data/` 아래(무시 경로)에만 둔다
- 실제 판독문 문장, 환자 식별 정보, 실데이터 예측 원자료를 코드·프롬프트·테스트·문서·커밋 메시지에 넣지 않는다. 레포에 남길 수 있는 것은 **집계 지표**뿐이고, 실데이터 결과와 합성 데이터 결과는 표를 나눠 출처를 밝힌다
- 원 연구 코드는 재사용하지 않는다. 원고 문장·표를 그대로 옮기지 않고, 논문 결과는 인용으로 쓴다
- 합성 데이터 생성 규칙·프롬프트에 실제 기록 문장을 넣지 않는다
- 시크릿(HF 토큰 등)은 `.env`에만 두고 커밋하지 않는다. 레포에는 `.env.example`만 둔다
- 커밋 전 확인: `git diff --cached`에 `.env`, 모델 가중치, 대용량 인덱스, 실데이터처럼 보이는 파일이 없는지

## 3. 구조
```
engine/        # 도메인 무관 엔진
  schema.py      # domain.yaml → Pydantic 모델 + JSON Schema
  prompt.py      # 필드 설명 + 규칙 + RAG 예시 → 메시지
  retrieval.py   # dense + BM25 + RRF hybrid
  llm_client.py  # OpenAI 호환 클라이언트 (vLLM 서버 / Ollama), guided JSON
  pipeline.py    # classify(record, domain, use_rule, use_rag) → 결과 + 근거
api/main.py    # FastAPI
ui/app.py      # Streamlit
domains/<name>/  domain.yaml  rules.md  pool.jsonl  eval.jsonl
scripts/       # gen_synthetic.py, build_index.py, eval_ablation.py
tests/
docs/          # plan.md, 설계 메모, 데모 시나리오
```
- **엔진 코드에 도메인 지식을 하드코딩하지 않는다.** 필드명, 허용값, 규칙, 예시는 전부 `domains/<name>/`에 있다. 새 도메인 추가 = 폴더 하나 추가

## 4. domain pack 규격
- `domain.yaml`: `name`, `description`, `text_field`(입력 텍스트 키), `fields`(각 필드의 `allowed`, `description`), `dependencies`(예: A가 normal이면 B는 none), `embedding_model`, `top_k`
- `rules.md`: 프롬프트에 주입할 규칙 텍스트. 규칙마다 id를 붙여, 응답에 "적용된 규칙"으로 반환할 수 있게 한다
- `pool.jsonl` / `eval.jsonl`: `{"id", "<text_field>", "<label fields>..."}`. pool과 eval은 id가 겹치지 않는다 (누수 금지)

## 5. 기술 스택과 실행
- Python 3.11+, vLLM(OpenAI 호환 서버), FastAPI, Streamlit, FAISS, rank_bm25, sentence-transformers, Pydantic v2
- 실행은 Docker Compose: `model-download`(온라인 1회) → `llm` + `api` + `ui`
- **폐쇄망 모드가 기본이다.** `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `llm`·`api`는 외부 차단 네트워크(`internal: true`). 런타임에 외부 URL을 부르는 코드를 넣지 않는다
- 자주 쓰는 명령 (구현하면서 갱신):
  - `docker compose run --rm model-download`
  - `docker compose up llm api ui`
  - `python scripts/build_index.py --domain <name>`
  - `python scripts/eval_ablation.py --domain <name>`
  - `pytest -q`

## 6. 코드 규칙
- 주석·docstring은 한국어, 식별자·기술 용어는 영어
- 설정값은 domain pack 또는 `engine/config.py` 한 곳에서만 관리
- LLM 출력은 반드시 JSON Schema로 강제하고 Pydantic으로 다시 검증한다. 검증 실패는 숨기지 않고 응답에 오류로 남긴다
- 모든 분류 응답에는 **근거**를 같이 반환한다: 검색된 유사 사례(id, 점수), 적용 규칙 id, 사용 모델, 지연시간
- 시드 고정, temperature 0
- 최소 변경 원칙: 요청한 것만 바꾸고, 관련 없는 리팩터링은 하지 않는다

## 7. 테스트·완료 기준
- LLM 호출은 테스트에서 mock 처리한다 (GPU 없이 `pytest` 통과)
- 기능 하나가 "완료"이려면: 테스트 통과 + README 또는 `docs/`에 사용법 반영 + `mri_epilepsy` pack으로 수동 확인
- 평가 숫자는 `scripts/eval_ablation.py` 출력만 README에 옮긴다. **논문 결과 / 실데이터(비식별) 재실험 결과 / 합성 데이터 결과를 같은 표에 섞지 않는다.** 논문 숫자는 논문 인용으로만 쓴다

## 8. 커밋·브랜치
- 작은 단위로 자주 커밋한다. 커밋 이력도 결과물이다
- 메시지는 `<영역>: <무엇을, 왜>` (예: `retrieval: domain pack 경로 기준으로 인덱스 로드`)
- `main`에 바로 커밋해도 된다. 큰 변경은 브랜치에서 한다
- force push, 히스토리 재작성 금지

## 9. 하지 말 것
- 비식별화 전 실데이터로 작업하기, 실데이터·그 파생물을 `data/` 밖에 저장하거나 커밋하기, 비식별 정보 복원 시도
- 외부 API(LLM SaaS 포함)를 런타임 경로에 넣기, 실데이터를 외부 API로 보내기 (합성 데이터 생성 스크립트는 예외이고, 쓰면 README에 명시)
- 의학적 판단을 사실처럼 단정하는 문구 (데모는 "판정 보조"로 표현)
- 사용자 확인 없이 레포를 public으로 전환하거나 푸시하기

## 상태 기록 규칙 (총괄 관리자와 공유, 2026-11-30)
- 상태 문서는 `wiki/status.md`다. 총괄 관리자(`D:\workspace\_manager`)가 현황을 볼 때 이 파일만 읽는다
- 맨 위 "현재 요약" 블록을 항상 최신으로 둔다: 최종 갱신일 · 현재 단계 · 다음 할 일 · 막힌 것 · 마감
- 사용자 지시로 마감·범위·우선순위가 바뀌거나 작업을 멈추면, 그날 날짜와 함께 바로 남긴다
- 작업 단위(기능·실험·문서 하나)가 끝나면 진행상황을 갱신하고 세션을 마친다

## 검증·코드 품질 (2026-11-30)
- 루트 `D:\workspace\CLAUDE.md`의 1절(검증)·2절(코드의 깨끗함)을 따른다. 이 프로젝트의 실제 검증 명령은 아래다 (린터·타입 검사는 레포에 설정이 없다)
- 단위 테스트(GPU·LLM 불필요, 호출은 mock): `python -m pytest -q` (`pytest.ini`, 2026-11-30 기준 37 passed)
- 비식별화 스모크(합성 문장만, 출력해도 됨): `llm`을 띄운 뒤 `docker compose run --rm tools python -m scripts.smoke_deid`. 정규식·LLM 치환 건수가 출력된다
- 비식별화 스크립트 점검: 정규식만 쓰는 `--no-llm` 옵션(`python -m scripts.deidentify run <합성 csv> --text-cols text --out data/<폴더>/o.csv --no-llm`, 출력은 `data/` 아래만 허용)으로 동작을 보고, 실데이터는 `inspect`/`run`을 `tools` 컨테이너에서만 돌린다. 출력은 건수·집계만 확인한다
- 실데이터 준비·검색 신호 측정 (tools 컨테이너, 출력은 집계만): `docker compose run --rm tools sh -c "python -m scripts.prepare_real && python -m scripts.retrieval_probe --pool data/real/pool.jsonl --queries data/real/dev.jsonl --tag real --out-dir data/probe"`
- 데모 기동 (온라인 1회 `docker compose run --rm model-download` + `docker compose build` 후): `docker compose up -d llm api ui` → http://127.0.0.1:8501 . 합성 예시를 골라 [분류] → 결과·적용 규칙·유사 사례가 보이면 정상. 외부 차단 확인: `docker compose run --rm tools python -c "import httpx; httpx.get('https://pypi.org', timeout=5)"`가 ConnectError
- 7-arm 평가 스모크(합성 소량, llm 기동 후): `docker compose run --rm tools python -m scripts.eval_ablation --pool outputs/smoke/pool.jsonl --eval outputs/smoke/eval.jsonl --tag smoke --out-dir outputs/eval --bootstrap 100` (합성 파일은 `tests/test_pipeline_eval.py`의 POOL과 같은 형식으로 만든다)
- 7-arm 실데이터 (dev): `docker compose run --rm tools python -m scripts.eval_ablation --pool data/real/pool.jsonl --eval data/real/dev.jsonl --tag real_dev_qwen35_9b --out-dir data/eval`
- 새 실험·평가 스크립트(`eval_ablation.py` 등)를 만들면 작은 입력(합성 pool/eval 소량)으로 먼저 스모크 실행하고, 위 목록에 명령을 추가한다
- 수치 결과(ablation, 검색 일치율, 템플릿화 지표)는 다시 만들 수 있게 남긴다: 실행 스크립트와 인자, 설정(모델 id·`top_k`·임베딩), 시드(42), 데이터 버전(합성은 생성기 인자와 시드, 실데이터는 비식별 사본의 건수·생성 시점)을 결과 옆(README·`docs/`의 표 주석, 원자료는 `data/` 또는 `outputs/`)에 적는다
