# Two images from this file:
#   docker build -t acct-proxy .                   the chaos proxy, main:app on :8080 (the default: the last stage)
#   docker build --target study -t acct-study .    the "acct" command with every package of requirements.lock:
#                                                  the dashboard (:8765), the mock CRM (:9009), demo, rehearsal
# docker-compose.yml runs them together.

# ---- The study image ---------------------------------------------------------------------------
FROM python:3.11.9-slim AS study-builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

FROM python:3.11.9-slim AS study

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

COPY --from=study-builder /opt/venv /opt/venv

# data/ is where the dashboard and the CRM write; docker-compose.yml puts a volume on it
RUN useradd -m -u 1000 appuser && \
    mkdir -p /app/data && \
    chown -R appuser:appuser /app

USER appuser

# the checkout without what .dockerignore leaves out (environments, data/, git): code, tasks, configs, results/
COPY --chown=appuser:appuser . .

EXPOSE 8765 9009

ENTRYPOINT ["python", "-m", "acct"]
CMD ["dashboard", "--host", "0.0.0.0", "--no-browser", "--data", "/app/data", "--unpack", "/app/results/results.zip"]

# ---- The chaos proxy (the default image) -------------------------------------------------------
# Stage 1: Builder
FROM python:3.11-slim AS builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: Runtime
FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

# Copy pre-built virtual environment from builder
COPY --from=builder /opt/venv /opt/venv

# Create unprivileged application user
RUN useradd -m -u 1000 appuser && \
    chown -R appuser:appuser /app

USER appuser

# Copy application source and configuration
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser main.py chaos.yaml chaos.study.yaml ./
# The task files: the study's seeded schedule (CHAOS_CONFIG_PATH=chaos.study.yaml) is built from them
COPY --chown=appuser:appuser tasks/ ./tasks/
# For the traces when SQLITE_PATH=/app/var/chaos_traces.db (docker-compose.yml puts a volume here)
RUN mkdir -p /app/var

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]
