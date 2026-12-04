# Pinned Python 3.12 slim base image tag
FROM python:3.12.8-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock

COPY src ./src
COPY policies ./policies
COPY benchmarks ./benchmarks
COPY data ./data
COPY tests ./tests
COPY run.py Makefile README.md ./

CMD ["python", "run.py", "run"]
