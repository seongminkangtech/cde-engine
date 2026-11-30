## 현재 요약 (최종 갱신: 2026-11-30)
- 현재 단계: 실데이터 1,210건의 로컬 vLLM 비식별화 완료 (실패 0, 커밋 `0b1c211`). 비식별 텍스트 품질은 사용자가 샘플로 확인함(큰 문제 없음). 엔진·API·UI·compose 구현 완료, `docker compose up -d llm api ui`로 기동 확인
- 다음 할 일: (완료: 실데이터 템플릿화·검색 신호 측정, `docs/rag_analysis.md` 1절) → (완료: 템플릿 제거 검색 2절, dev 7-arm 3절, test 9-arm 1회·결론 5–6절) → (완료: 합성 생성기·API·UI·폐쇄망 compose·README, 11-30) → (완료: 공개 전 점검·public push, 11-30; 논문 서지는 생략하기로 함) → 합성 통제 실험(시간 되면)(합성 `gen_synthetic.py` + 7-arm) → 엔진(schema·prompt·retrieval·pipeline)·API·UI·compose 구현 → `docs/rag_analysis.md`·README
- 막힌 것: 논문 DOI·서지 정보 미수령. LLM 최종 선택은 dev set 비교 후
- 마감: 공개 레포 2026-12-02 — **public 공개 완료(2026-11-30)** https://github.com/seongminkangtech/cde-engine . 채용 지원 마감 2026-12-17

## 기록
- 2026-11-30: 마감 12-07 → 12-02로 변경(사용자). 목적을 MRI 판독문 분류 논문의 공고 방식 재구성 포트폴리오로 재정의, 항공 정비 pack 제외, 실데이터는 로컬 LLM으로 비식별화한 사본으로만 작업. 상세는 [계획](../docs/plan.md)
- 2026-11-30: 상태 기록 규칙·검증 규칙을 `AGENTS.md`에 추가 (총괄 관리자와 공유)
- 2026-11-30: 실데이터 1,210건 로컬 vLLM 비식별화 완료(`data/deid/`, 실패 0), 사용자가 샘플 품질 확인
- 2026-11-30: 실데이터 템플릿화 측정 — 문서당 템플릿 문장 72%, 라벨 간 임베딩 분리도 0.024, 이웃 다수결 macro-F1 0.48 (dev). 상세 `docs/rag_analysis.md`
- 2026-11-30: 템플릿 제거 검색 — dense match@3 0.42→0.49–0.53로 BM25 수준 회복, 그러나 hybrid 이웃 신호·다수결 F1은 일관된 향상 없음, 희귀 카테고리 그대로. 상세 `docs/rag_analysis.md` 2절
- 2026-11-30: dev 7-arm — rag −0.06(무의미), 무작위 예시 −0.064(유의), rag≈무작위, oracle +0.11(유의), 틀린 이웃 다수결 복사 37% vs 14%. 규칙은 특이도 0.52→0.86. 상세 `docs/rag_analysis.md` 3절
- 2026-11-30: test 206건 9-arm 1회 실행 — rag +0.030(무의미, 논문 재현), oracle−rag +0.130(유의), shuffled−rag −0.085(유의), 틀린 이웃 복사 0.36 vs 0.17, rag_strip−rag −0.010. vLLM 배치로 실행 간 ±0.04 변동 확인. 결론 `docs/rag_analysis.md` 6절
- 2026-11-30: 합성 생성기(`gen_synthetic.py`)·FastAPI·Streamlit·폐쇄망 compose(ui만 edge 망) 구현, 브라우저로 합성 예시 분류·근거 표시 확인, README 작성. MTBF·FMEA는 레포에 섞지 않기로 함(사용자)
- 2026-11-30: 공개 전 점검 — 추적 파일·전체 이력에 data/paper/models/.env 없음. 지원처 문구·로컬 경로는 현재 파일에서만 정리(사용자 결정, 이력 재작성 안 함). MIT 라이선스 추가
- 2026-11-30: 사용자 확인 후 GitHub public 저장소 생성·main push (seongminkangtech/cde-engine)
