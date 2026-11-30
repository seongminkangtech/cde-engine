"""CDE Engine 데모 UI (Streamlit). API만 호출한다 (외부 URL 없음).

실행: streamlit run ui/app.py  (API_URL 기본 http://localhost:8080)
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8080")

st.set_page_config(page_title="CDE Engine", layout="wide")


@st.cache_data(ttl=30)
def get(path: str):
    return httpx.get(f"{API}{path}", timeout=60, trust_env=False).json()


def post(path: str, body: dict):
    r = httpx.post(f"{API}{path}", json=body, timeout=180, trust_env=False)
    r.raise_for_status()
    return r.json()


st.title("CDE Engine")
st.caption("폐쇄망 온프레미스 LLM으로 비정형 기록을 정형화하고 근거를 보여 주는 **판정 보조** 데모. "
           "화면의 예시·검색 풀은 모두 **합성 데이터**다.")

try:
    health = get("/health")
    domains = {d["name"]: d for d in get("/domains")}
except httpx.HTTPError as e:
    st.error(f"API 연결 실패: {API} ({type(e).__name__})")
    st.stop()

with st.sidebar:
    st.subheader("설정")
    dname = st.selectbox("도메인", list(domains))
    dom = domains[dname]
    use_rule = st.toggle("규칙 주입 (Rule)", value=True)
    use_rag = st.toggle("유사 사례 검색 (RAG)", value=False)
    compare = st.checkbox("RAG 켬/끔 나란히 비교", value=False)
    st.divider()
    st.markdown(f"**LLM**: `{health['llm_model']}` {'🟢' if health['llm'] else '🔴'}")
    st.markdown(f"**검색 풀**: {dom['n_pool']}건 ({dom['pool_source']}), top-k {dom['top_k']}")
    with st.expander("출력 필드"):
        for f, s in dom["fields"].items():
            st.markdown(f"- **{f}**: {', '.join(s['allowed'])}")

samples = get(f"/domains/{dname}/samples?n=30")
tf = dom["text_field"]
labels = list(dom["fields"])

col_in, col_out = st.columns([2, 3])
with col_in:
    st.subheader("입력 기록")
    opts = ["(직접 입력)"] + [f"{s['id']} · 정답 {s[labels[-1]]}" for s in samples]
    pick = st.selectbox("합성 예시 불러오기", opts, index=1 if samples else 0)
    sample = samples[opts.index(pick) - 1] if pick != opts[0] else None
    text = st.text_area("기록 텍스트", value=sample[tf] if sample else "", height=260)
    run = st.button("분류", type="primary", disabled=not text.strip())


def show_result(title: str, res: dict, rag: bool):
    st.markdown(f"#### {title}")
    if not res["valid"]:
        st.error("출력 검증 실패: " + "; ".join(res["errors"]))
        return
    for f, v in res["output"].items():
        mark = ""
        if sample is not None:
            mark = " ✅ 정답 일치" if sample.get(f) == v else f" ❌ 정답 `{sample.get(f)}`"
        st.markdown(f"**{f}**: `{v}`{mark}")
    if res["dependency_violations"]:
        st.warning("의존 규칙 위반: " + "; ".join(res["dependency_violations"]))
    ev = res["evidence"]
    st.caption(f"모델 `{ev['model']}` · 지연 {ev['latency_s']} s · 적용 규칙 {', '.join(ev['rules']) or '없음'}")
    if ev["rules"]:
        with st.expander(f"적용 규칙 {len(ev['rules'])}개"):
            for r in dom["rules"]:
                if r["id"] in ev["rules"]:
                    st.markdown(f"**[{r['id']}] {r['title']}** — {r['body']}")
    if rag and ev["retrieved"]:
        hits = {h["id"]: h for h in post("/search", {"domain": dname, "text": text, "k": dom["top_k"]})}
        with st.expander(f"검색된 유사 사례 {len(ev['retrieved'])}건", expanded=True):
            for h in ev["retrieved"]:
                lab = ", ".join(f"{k}={v}" for k, v in h["labels"].items())
                st.markdown(f"**{h['id']}** · RRF {h['score']:.4f} · {lab}")
                if h["id"] in hits:
                    st.caption(hits[h["id"]]["text"])


with col_out:
    st.subheader("결과")
    if run:
        body = {"domain": dname, "text": text, "use_rule": use_rule}
        if compare:
            a, b = st.columns(2)
            with a:
                show_result("RAG 끔", post("/classify", {**body, "use_rag": False}), False)
            with b:
                show_result("RAG 켬", post("/classify", {**body, "use_rag": True}), True)
        else:
            show_result("RAG 켬" if use_rag else "RAG 끔", post("/classify", {**body, "use_rag": use_rag}), use_rag)
    else:
        st.info("왼쪽에서 기록을 고르고 [분류]를 누른다.")
