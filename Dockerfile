# CPU image for the Catalog ML API.
# BASE_IMAGE can be overridden, e.g. with a base image that trusts a corporate HTTPS proxy.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    MLFLOW_DISABLE_TELEMETRY=true

WORKDIR /app

# Install the CPU build of PyTorch first so pip does not pull the much larger CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY configs ./configs
COPY prompts ./prompts
COPY data/sample ./data/sample

RUN useradd --create-home --uid 1000 appuser && mkdir -p /app/artifacts /app/.cache && chown -R appuser /app/artifacts /app/.cache
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "catalog_ml.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
