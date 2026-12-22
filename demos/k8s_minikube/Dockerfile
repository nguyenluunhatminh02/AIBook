# Minimal demo image: stdlib Python HTTP server, no third-party deps.
FROM python:3.12-alpine

# Run as non-root with a *numeric* UID/GID so Kubernetes' runAsNonRoot
# can verify it (named users cause CreateContainerConfigError).
RUN addgroup -S -g 10001 app && adduser -S -u 10001 -G app app

WORKDIR /app
COPY app/server.py /app/server.py

USER 10001:10001
ENV PORT=8080
EXPOSE 8080

# Readiness/liveness probes hit /healthz and /readyz on this port.
CMD ["python", "-u", "/app/server.py"]
