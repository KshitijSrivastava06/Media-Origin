FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 mediaorigin

COPY requirements.lock .
RUN python -m pip install --no-cache-dir --only-binary=:all: --constraint requirements.lock \
    av numpy onnxruntime pillow streamlit \
    && python -m pip check

COPY app.py .
COPY media_origin/ ./media_origin/
COPY .streamlit/config.toml ./.streamlit/config.toml
RUN mkdir /app/artifacts

USER mediaorigin
EXPOSE 8501

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3).close()"]

CMD ["python", "-m", "streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
