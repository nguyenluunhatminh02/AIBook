# Docker Setup for Offline RAG Assistant

This directory contains the Docker configuration for containerizing the Offline RAG Assistant service with all dependencies and monitoring stack.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Docker Compose Stack                      │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────────┐      ┌──────────────┐                    │
│  │   RAG API    │◄────►│  ChromaDB    │                    │
│  │  (FastAPI)   │      │ (Vector DB)  │                    │
│  │   :8000      │      │   :8001      │                    │
│  └──────┬───────┘      └──────────────┘                    │
│         │                                                    │
│         │ metrics                                            │
│         ▼                                                    │
│  ┌──────────────┐      ┌──────────────┐                    │
│  │  Prometheus  │◄────►│   Grafana    │                    │
│  │   :9090      │      │   :3000      │                    │
│  └──────────────┘      └──────────────┘                    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Components

### 1. RAG API Service
- **Port**: 8000
- **Framework**: FastAPI with Uvicorn
- **Features**:
  - Multi-stage Docker build for minimal image size
  - Health checks with automatic restart
  - Resource limits (CPU: 4 cores, Memory: 8GB)
  - Offline mode enforced (HF_HUB_OFFLINE=1)
  - Non-root user for security

### 2. ChromaDB
- **Port**: 8001
- **Purpose**: Vector database for document embeddings
- **Features**:
  - Persistent storage via Docker volume
  - Health checks
  - Resource limits (CPU: 2 cores, Memory: 4GB)

### 3. Prometheus
- **Port**: 9090
- **Purpose**: Metrics collection and storage
- **Scrape targets**:
  - RAG API metrics endpoint
  - ChromaDB metrics (if available)
  - Self-monitoring

### 4. Grafana
- **Port**: 3000
- **Purpose**: Metrics visualization and dashboards
- **Default credentials**: admin/admin (change in production!)
- **Pre-configured**: Prometheus datasource

## Prerequisites

1. **Docker and Docker Compose**
   ```bash
   docker --version  # Should be 20.10+
   docker-compose --version  # Should be 2.0+
   ```

2. **Models and Data**
   - Models must be pre-downloaded to `../models/` directory
   - Data corpus must be in `../data/` directory
   - See main project README for model download instructions

3. **Hardware Requirements**
   - **CPU mode**: 8GB RAM minimum, 4 cores recommended
   - **GPU mode**: NVIDIA GPU with 4GB+ VRAM, NVIDIA Docker runtime

## Quick Start

### 1. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env to set your preferences
nano .env
```

Key settings:
- `HARDWARE_PROFILE`: Set to `gpu` if you have NVIDIA GPU, otherwise `cpu`
- `GRAFANA_ADMIN_PASSWORD`: Change default Grafana password

### 2. Build and Start Services

```bash
# Build the RAG API image
docker-compose build

# Start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f rag-api
```

### 3. Verify Services

```bash
# Check RAG API health
curl http://localhost:8000/health

# Check ChromaDB
curl http://localhost:8001/api/v1/heartbeat

# Access Grafana
open http://localhost:3000  # or visit in browser
```

### 4. Stop Services

```bash
# Stop all services
docker-compose down

# Stop and remove volumes (WARNING: deletes data)
docker-compose down -v
```

## GPU Support

To enable GPU acceleration for the RAG API:

1. **Install NVIDIA Docker runtime**
   ```bash
   # Ubuntu/Debian
   distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
   curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
   curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
     sudo tee /etc/apt/sources.list.d/nvidia-docker.list
   sudo apt-get update && sudo apt-get install -y nvidia-docker2
   sudo systemctl restart docker
   ```

2. **Update docker-compose.yml**
   Uncomment the GPU section in the `rag-api` service:
   ```yaml
   deploy:
     resources:
       reservations:
         devices:
           - driver: nvidia
             count: 1
             capabilities: [gpu]
   ```

3. **Set hardware profile**
   ```bash
   echo "HARDWARE_PROFILE=gpu" >> .env
   ```

4. **Restart services**
   ```bash
   docker-compose down
   docker-compose up -d
   ```

## Monitoring

### Prometheus
- **URL**: http://localhost:9090
- **Targets**: RAG API, ChromaDB
- **Metrics**: Request latency, throughput, error rates, model inference time

### Grafana
- **URL**: http://localhost:3000
- **Default login**: admin/admin
- **Pre-configured**: Prometheus datasource

**Useful queries**:
```promql
# Request rate
rate(http_requests_total[5m])

# Latency p95
histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m]))

# Error rate
rate(http_requests_total{status=~"5.."}[5m])
```

## Volumes

| Volume | Purpose | Location |
|--------|---------|----------|
| `chroma-data` | ChromaDB vector storage | `/var/lib/docker/volumes/...` |
| `prometheus-data` | Prometheus metrics | `/var/lib/docker/volumes/...` |
| `grafana-data` | Grafana dashboards | `/var/lib/docker/volumes/...` |
| `rag-cache` | Model cache (HuggingFace) | `/var/lib/docker/volumes/...` |

**Bind mounts** (from host):
- `../models` → `/models` (read-only)
- `../data` → `/data` (read-write)
- `../logs` → `/logs` (read-write)

## Troubleshooting

### Container won't start
```bash
# Check logs
docker-compose logs rag-api

# Check resource usage
docker stats

# Verify models exist
ls -la ../models/
```

### Out of memory
```bash
# Increase memory limit in docker-compose.yml
deploy:
  resources:
    limits:
      memory: 12G  # Increase from 8G

# Restart
docker-compose restart rag-api
```

### GPU not detected
```bash
# Verify NVIDIA runtime
docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi

# Check logs
docker-compose logs rag-api | grep -i gpu
```

### Health check failing
```bash
# Manual health check
docker exec rag-api python /app/healthcheck.py

# Check if service is responding
curl -v http://localhost:8000/health
```

## Production Deployment

For production deployment:

1. **Change default credentials**
   ```bash
   # Edit .env
   GRAFANA_ADMIN_PASSWORD=<strong-password>
   ```

2. **Enable HTTPS**
   - Use reverse proxy (nginx, traefik)
   - Configure SSL certificates

3. **Resource tuning**
   - Adjust CPU/memory limits based on load
   - Configure Uvicorn workers for concurrency

4. **Backup strategy**
   ```bash
   # Backup ChromaDB
   docker exec chromadb tar czf /backup/chroma-$(date +%Y%m%d).tar.gz /chroma/chroma
   
   # Backup Grafana
   docker exec grafana tar czf /backup/grafana-$(date +%Y%m%d).tar.gz /var/lib/grafana
   ```

5. **Log aggregation**
   - Configure Docker logging driver
   - Forward to centralized logging (ELK, Loki)

## Development

### Rebuild after code changes
```bash
docker-compose build --no-cache rag-api
docker-compose up -d rag-api
```

### Run tests in container
```bash
docker-compose run --rm rag-api pytest /app/api/tests/
```

### Access container shell
```bash
docker-compose exec rag-api bash
```

## Security Considerations

- ✅ Non-root user in container
- ✅ Read-only model mounts
- ✅ Network isolation
- ✅ Health checks with automatic restart
- ⚠️ Change default Grafana password
- ⚠️ Use HTTPS in production
- ⚠️ Restrict network access with firewall rules

## Performance Tuning

### CPU Mode
- Increase `UVICORN_WORKERS` for CPU-bound workloads
- Adjust resource limits based on available hardware
- Consider using CPU-optimized models

### GPU Mode
- Monitor VRAM usage with `nvidia-smi`
- Adjust batch sizes for embedding/LLM inference
- Use mixed precision (FP16) if supported

## License

See main project LICENSE file.

## Support

For issues and questions:
- Check logs: `docker-compose logs -f`
- Review documentation: main project README
- Open issue in project repository
