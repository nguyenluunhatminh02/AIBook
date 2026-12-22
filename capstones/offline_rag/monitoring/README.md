# RAG Monitoring Module

Monitoring and observability component for the offline RAG assistant capstone project.

## Features

- **Prometheus Metrics**: Query latency, cache hit rates, retrieval scores, system health
- **Structured Logging**: JSON-formatted logs for production, console logs for development
- **Health Checks**: Comprehensive system health monitoring (disk, memory, models, data)
- **SLO Tracking**: Service Level Objective compliance tracking with configurable windows
- **FastAPI Middleware**: Automatic metrics collection for all API endpoints

## Installation

```bash
cd capstones/offline_rag/monitoring
pip install -r requirements.txt
```

## Configuration

All configuration is via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `MON_LOG_LEVEL` | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL) |
| `MON_LOG_FORMAT` | `json` | Log format (json, console) |
| `MON_LOG_FILE` | None | Optional log file path |
| `MON_METRICS_ENABLED` | `true` | Enable Prometheus metrics |
| `MON_METRICS_PORT` | `9090` | Metrics endpoint port |
| `MON_METRICS_PATH` | `/metrics` | Metrics endpoint path |
| `MON_SLO_P95_LATENCY` | `2.0` | SLO target for p95 latency (seconds) |
| `MON_SLO_AVAILABILITY` | `99.0` | SLO target for availability (%) |
| `MON_SLO_WINDOW` | `86400` | SLO evaluation window (seconds) |
| `MON_ENVIRONMENT` | `development` | Environment (development, staging, production) |
| `MON_SERVICE_NAME` | `offline-rag` | Service name for metrics labels |

## Usage

### Basic Setup

```python
from monitoring import (
    MonitoringConfig,
    setup_structured_logging,
    get_metrics,
    HealthChecker,
    SLOTracker,
)

# Initialize logging
config = MonitoringConfig.from_env()
setup_structured_logging(config)

# Get metrics registry
metrics = get_metrics()

# Initialize health checker
health = HealthChecker(config=config)

# Initialize SLO tracker
slo_tracker = SLOTracker(config=config)
```

### Recording Metrics

```python
import time

# Record query latency
start = time.perf_counter()
result = process_query(query)
duration = time.perf_counter() - start

metrics.record_query_latency(duration, endpoint="/search", method="POST")
metrics.record_search_latency(duration, profile="cpu")

# Record cache hits/misses
if cached:
    metrics.record_cache_hit(cache_type="query")
else:
    metrics.record_cache_miss(cache_type="query")

# Record retrieval scores
for score in retrieval_scores:
    metrics.record_retrieval_score(score)
```

### Health Checks

```python
# Run health check
health_status = health.check()

if health_status.status.value == "healthy":
    print("System is healthy")
else:
    print(f"System is {health_status.status.value}")
    for check in health_status.checks:
        print(f"  {check.name}: {check.status.value} - {check.message}")

# Quick health check
if health.is_healthy():
    # System is OK
    pass
```

### SLO Tracking

```python
# Record latency for SLO tracking
breached = slo_tracker.record_latency(
    slo_name="search_latency_p95",
    latency_seconds=duration,
    endpoint="/search",
)

if breached:
    logger.warning("SLO breach detected!")

# Record availability
slo_tracker.record_availability(available=True)

# Get compliance report
report = slo_tracker.get_compliance_report()
print(f"Overall compliant: {report['overall_compliant']}")
for slo in report['slos']:
    print(f"  {slo['name']}: {slo['compliance_percent']:.2f}%")
```

### FastAPI Integration

```python
from fastapi import FastAPI
from monitoring import MetricsMiddleware, MonitoringConfig

app = FastAPI()

# Add metrics middleware
config = MonitoringConfig.from_env()
app.add_middleware(
    MetricsMiddleware,
    config=config,
    hardware_profile="cpu",  # or "gpu"
)

@app.get("/health")
async def health_endpoint():
    health = HealthChecker()
    status = health.check()
    return status.to_dict()

@app.get("/metrics")
async def metrics_endpoint():
    metrics = get_metrics()
    from fastapi.responses import Response
    return Response(
        content=metrics.get_metrics_output(),
        media_type=metrics.get_metrics_content_type(),
    )
```

## SLO Definitions

The module comes with pre-configured SLOs based on the capstone requirements:

| SLO | Target | Description |
|-----|--------|-------------|
| `search_latency_p95` | < 500ms | p95 latency for `/search` endpoint |
| `ask_latency_p95_gpu` | < 6s | p95 latency for `/ask` on GPU |
| `ask_latency_p95_cpu` | < 15s | p95 latency for `/ask` on CPU |
| `availability` | > 99% | Service availability |
| `health_check_latency` | < 100ms | `/health` endpoint latency |

## Testing

```bash
# Run tests
pytest

# Run with coverage
pytest --cov=monitoring --cov-report=html

# Run specific test file
pytest tests/test_metrics.py
```

## Code Quality

```bash
# Format code
black .

# Lint code
ruff check .

# Type check
mypy monitoring/
```

## Metrics Reference

### Query Metrics
- `rag_query_latency_seconds`: Overall query latency histogram
- `rag_search_latency_seconds`: Search-only latency by profile
- `rag_ask_latency_seconds`: Full ask pipeline latency by profile
- `rag_total_queries_total`: Total queries by endpoint and status

### Cache Metrics
- `rag_cache_hits_total`: Cache hits by type
- `rag_cache_misses_total`: Cache misses by type
- `rag_cache_hit_ratio`: Current cache hit ratio

### Retrieval Metrics
- `rag_retrieval_score`: Distribution of retrieval scores
- `rag_retrieval_result_count`: Results per query
- `rag_rerank_score`: Distribution of reranker scores

### System Metrics
- `rag_active_queries`: Currently active queries
- `rag_total_errors_total`: Errors by type and endpoint
- `rag_chunk_count`: Chunks in index by source

### SLO Metrics
- `rag_slo_latency_breaches_total`: SLO latency breaches
- `rag_slo_availability_checks_total`: Availability checks
- `rag_slo_availability_failures_total`: Availability failures

## License

MIT