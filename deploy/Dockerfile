FROM python:3.11-slim-bookworm
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
COPY requirements.lock .
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 \
    && python -m pip install --no-cache-dir -r requirements.lock \
    && python -m pip check
COPY ai_engine/ ai_engine/
COPY configs/ configs/
COPY backend/ backend/
COPY scripts/ scripts/
COPY docs/evaluation_protocol.md docs/
RUN useradd --create-home --uid 10001 lab && mkdir data artifacts media && chown lab:lab data artifacts media
USER lab
