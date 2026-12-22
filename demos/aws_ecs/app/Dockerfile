# AWS ECS Fargate demo — sample web app
# Build:  docker build -t aws-ecs-demo:local .
# Run:    docker run --rm -p 8080:8080 aws-ecs-demo:local
FROM python:3.12-slim

# Non-root user (good practice for Fargate tasks)
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app
COPY server.py .

# Unbuffered stdout so container logs show up immediately in CloudWatch
ENV PYTHONUNBUFFERED=1 \
    PORT=8080 \
    APP_VERSION=1.0.0

USER appuser
EXPOSE 8080

# Local/docker healthcheck (ECS uses the target group health check instead)
HEALTHCHECK --interval=10s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).status==200 else 1)"

CMD ["python", "server.py"]
