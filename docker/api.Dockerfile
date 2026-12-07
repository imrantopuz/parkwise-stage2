# FastAPI backend: the chatbot and admin agents (LangChain), guardrails, SQLite and the Weaviate client.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Europe/Istanbul \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends tzdata && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1. Dependencies only (from pyproject.toml). This layer is rebuilt only when the dependency
#    list changes, not on every code change. The pip cache mount keeps downloaded wheels
#    between builds, so a failed or repeated build does not download everything again.
COPY pyproject.toml ./
RUN python -c "import tomllib; d = tomllib.load(open('pyproject.toml', 'rb')); open('/tmp/requirements.txt', 'w').write('\n'.join(d['project']['dependencies']))"
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/requirements.txt \
 && pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

# 2. The application code (fast: no downloads).
COPY README.md ./
COPY src ./src
RUN pip install --no-deps --no-cache-dir .

COPY data/static ./data/static

# The SQLite database lives on a volume; it is generated on first start if missing.
ENV DB_PATH=/app/state/parking.db \
    DOCS_DIR=/app/data/static
RUN useradd --create-home --uid 10001 parkwise && mkdir -p /app/state && chown parkwise /app/state
USER parkwise

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "parkwise.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
