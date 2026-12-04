FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

COPY pyproject.toml README.md LICENSE openenv.yaml ./
COPY saas_gym ./saas_gym
COPY eval ./eval
COPY data/eval_gold.jsonl ./data/eval_gold.jsonl

RUN pip install --no-cache-dir ".[openenv]"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://127.0.0.1:8000/health', timeout=3.0); r.raise_for_status()"

CMD ["uvicorn", "saas_gym.adapters.openenv_server:app", "--host", "0.0.0.0", "--port", "8000"]
