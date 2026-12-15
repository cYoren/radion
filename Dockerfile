# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RADION_ARTIFACTS_DIR=/var/lib/radion/artifacts \
    RADION_WORK_DIR=/var/lib/radion/work \
    RADION_INGEST_DIR=/data/inbox

# libgomp1: OpenMP runtime used by numerical wheels.
# curl: container healthchecks.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first so the layer cache survives source edits.
COPY pyproject.toml ./
RUN mkdir -p src/radion \
 && printf '__version__ = "0.1.1"\n' > src/radion/__init__.py \
 && printf '# radion\n' > README.md \
 && pip install --upgrade pip \
 && pip install ".[mcp]"

RUN useradd --uid 10001 --create-home radion \
 && mkdir -p /var/lib/radion/artifacts /var/lib/radion/work \
    /var/lib/radion/packs /var/lib/radion/bench-private /data/inbox \
 && chown -R radion:radion /var/lib/radion /data/inbox

COPY README.md ./
COPY src ./src
RUN pip install --no-deps .

USER radion

EXPOSE 8811
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD curl -fsS http://localhost:8811/healthz >/dev/null || exit 1

CMD ["radion", "serve"]
