# HS AI Gateway - one image. The container runs the controller, which spawns the
# two model workers inside it, so there is nothing else to configure.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HS_MODE=proxy \
    HS_SUPERVISOR=1 \
    HS_MODELS_DIR=/models \
    HS_HOST=0.0.0.0 \
    HS_PORT=8000

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv python3-pip ffmpeg curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml requirements.txt requirements-gpu.txt README.md ./
COPY hsgateway ./hsgateway

RUN python3 -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip \
 && /opt/venv/bin/pip install -e . \
 && /opt/venv/bin/pip install -r requirements-gpu.txt

ENV PATH="/opt/venv/bin:$PATH"
VOLUME ["/models"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s \
  CMD curl -fsS "http://127.0.0.1:${HS_PORT}/healthz" || exit 1

CMD ["python", "-m", "hsgateway"]
