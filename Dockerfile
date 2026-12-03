# --- STAGE 1: Builder (risoluzione e installazione dipendenze con uv) ---
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Copia prima SOLO i file di lock per sfruttare la cache dei layer Docker
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# --- STAGE 2: Runtime (immagine finale leggera di produzione) ---
FROM python:3.12-slim AS runtime

# LightGBM su Linux slim richiede la libreria OpenMP libgomp1
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copia solo il virtualenv compilato dal builder e il codice sorgente
COPY --from=builder /app/.venv /app/.venv
COPY src ./src

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

EXPOSE 8000 8501
