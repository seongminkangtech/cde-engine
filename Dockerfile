# api·ui·tools 공용 이미지. 빌드만 온라인, 실행은 closed 네트워크
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY engine engine
COPY api api
COPY ui ui
COPY scripts scripts
COPY domains domains
COPY .streamlit .streamlit
ENV PYTHONPATH=/app HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
