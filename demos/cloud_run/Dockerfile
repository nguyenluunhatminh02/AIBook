# syntax=docker/dockerfile:1
# Sentiment analysis API -> Google Cloud Run
FROM python:3.12-slim

# Cloud Run injects PORT (default 8080). No shell form so exec-form CMD works.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    MODEL_DIR=/app/model

WORKDIR /app

# Dependencies first -> better layer caching.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code + bundled training data.
COPY train.py .
COPY app/ ./app/
COPY model/ ./model/

# Train/refresh the model artifact at build time (offline, ~1s).
RUN python train.py

# Non-root user (Cloud Run security best practice).
RUN useradd --create-home --uid 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080

# Cloud Run sets $PORT; bind to 0.0.0.0 so the runtime can reach us.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers 1"]
