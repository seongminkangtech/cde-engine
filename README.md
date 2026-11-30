# CDE Engine

외부 반출이 안 되는 기관 문서(예: MRI 판독문)를 **기관 내부망에서 돌아가는 오픈소스 LLM**으로 정형화·판정하고, 판단 근거(유사 사례, 적용 규칙)를 함께 보여주는 엔진.

- 방법: Rule Injection + Hybrid RAG(dense + BM25, RRF) + constrained decoding
- 도메인 지식은 설정 묶음(domain pack)에 분리: `mri_epilepsy`
- **이 레포에 커밋된 모든 예시·평가 데이터는 합성 데이터다.** 실데이터 재실험은 기관 내부에서 비식별 사본으로만 수행하고 집계 지표만 싣는다

> 작업 중 (2026-12-02 완성 목표). 계획은 [docs/plan.md](docs/plan.md).
