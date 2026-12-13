FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN useradd --create-home --uid 10001 ipind
WORKDIR /app
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install -r requirements.txt "psycopg2-binary>=2.9" "redis>=5.0"
COPY pyproject.toml README.md ./
COPY src ./src
COPY sql ./sql
RUN pip install --no-deps .
USER ipind

# Secrets (IPIND_JWT_SECRET, IPIND_ENCRYPTION_KEY) are never in the image; they are injected at runtime.
ENV IPIND_MODEL_DIR=/models IPIND_DATABASE_URL=sqlite:////data/ipind2.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "ipind2.api.manage", "serve"]
