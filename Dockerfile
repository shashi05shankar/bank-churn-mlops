# Serving image for the churn API.
# Python and every library version match requirements.txt, which also matches the versions
# that trained the bundle (the API refuses to load a bundle trained with another scikit-learn).
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    CHURN_MODEL_DIR=/app/models/champion \
    CHURN_API_LOG=/app/logs/api_requests.jsonl

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# non-root user; only /app/logs is writable
RUN useradd --system --uid 10001 --no-create-home appuser \
    && mkdir -p /app/logs && chown appuser /app/logs

# only the package and the approved model bundle (no data, no venv, no notebooks)
COPY src/churn ./src/churn
COPY models/champion ./models/champion

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=15s --retries=3 \
  CMD python -c "import sys,urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "churn.api:app", "--host", "0.0.0.0", "--port", "8000"]
