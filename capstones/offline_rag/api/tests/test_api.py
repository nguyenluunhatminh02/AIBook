"""Unit tests for the offline RAG FastAPI service.

Covers happy paths, response caching, request validation, error envelopes,
health degradation, metrics output and OpenAPI documentation.
"""

from __future__ import annotations

import pytest
from api.config import Settings
from api.main import create_app
from api.pipeline import PipelineResult, StubRAGPipeline
from api.schemas import QueryRequest, Source
from fastapi.testclient import TestClient


class ExplodingPipeline:
    """Pipeline double that always raises (exercises the 502 path)."""

    def query(self, question: str, top_k: int) -> PipelineResult:
        raise RuntimeError("vector index corrupt")


class TestHealth:
    """GET /health behaviour."""

    def test_health_reports_ok_when_pipeline_ready(self, client: TestClient):
        response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["pipeline"]["ready"] is True
        assert body["pipeline"]["name"] == "StubRAGPipeline"
        assert body["cache"]["enabled"] is True
        assert body["version"] == "1.0.0"
        assert body["docs_url"] == "/docs"

    def test_health_degraded_without_pipeline(self, settings: Settings):
        bad = Settings.from_env({"RAG_PIPELINE_TARGET": "no_such_module_xyz:Pipeline"})
        app = create_app(settings=bad)
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 503
            assert health.json()["status"] == "degraded"
            assert health.json()["pipeline"]["ready"] is False
            assert health.json()["pipeline"]["error"]


class TestQuery:
    """POST /query behaviour."""

    def test_query_returns_answer_and_sources(self, client: TestClient):
        response = client.post(
            "/query",
            json={"question": "What is an offline RAG assistant?"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["answer"]
        assert body["question"] == "What is an offline RAG assistant?"
        assert body["cached"] is False
        assert body["top_k"] == 4  # settings default
        assert body["latency_ms"] >= 0.0
        assert body["request_id"]
        assert body["sources"], "expected at least one retrieved source"
        assert body["sources"][0]["document_id"] == "doc-1"
        assert body["sources"][0]["rank"] == 1
        assert response.headers["X-Request-ID"] == body["request_id"]

    def test_query_is_served_from_cache_on_repeat(self, client: TestClient):
        payload = {"question": "How does chunking affect retrieval?"}
        first = client.post("/query", json=payload)
        second = client.post("/query", json=payload)
        assert first.status_code == second.status_code == 200
        assert first.json()["cached"] is False
        assert second.json()["cached"] is True
        assert second.json()["answer"] == first.json()["answer"]

    def test_query_cache_miss_for_different_top_k(self, client: TestClient):
        payload = {"question": "What is a vector store?", "top_k": 2}
        first = client.post("/query", json=payload)
        second = client.post("/query", json=payload)
        assert first.json()["cached"] is False
        assert second.json()["cached"] is True
        assert second.json()["top_k"] == 2

    def test_query_omits_sources_when_disabled(self, client: TestClient):
        response = client.post(
            "/query",
            json={"question": "What is a vector store?", "include_sources": False},
        )
        assert response.status_code == 200
        assert response.json()["sources"] == []

    def test_query_uses_custom_top_k(self, client: TestClient):
        response = client.post(
            "/query",
            json={"question": "How are embeddings evaluated?", "top_k": 2},
        )
        assert response.status_code == 200
        assert response.json()["top_k"] == 2
        assert len(response.json()["sources"]) <= 2

    def test_query_rejects_blank_question(self, client: TestClient):
        response = client.post("/query", json={"question": "   "})
        assert response.status_code == 422
        body = response.json()
        assert body["error"] == "validation_error"
        assert body["request_id"]

    def test_query_rejects_missing_question(self, client: TestClient):
        response = client.post("/query", json={})
        assert response.status_code == 422
        assert response.json()["error"] == "validation_error"

    def test_query_rejects_too_long_question(self, client: TestClient):
        response = client.post(
            "/query", json={"question": "x" * 2001}
        )  # default limit is 2000
        assert response.status_code == 422
        assert response.json()["error"] == "invalid_request"
        assert "maximum length" in response.json()["message"]

    def test_query_rejects_top_k_out_of_bounds(self, client: TestClient):
        too_small = client.post("/query", json={"question": "valid?", "top_k": 0})
        assert too_small.status_code == 422  # pydantic ge=1

        too_large = client.post("/query", json={"question": "valid?", "top_k": 999})
        assert too_large.status_code == 422  # pydantic le=50
        assert too_large.json()["error"] == "validation_error"

    def test_query_rejects_top_k_above_settings_max(self, client: TestClient):
        # Settings default max_top_k=20; schema allows up to 50, so 30 is a
        # settings-level rejection (422 invalid_request).
        response = client.post("/query", json={"question": "valid?", "top_k": 30})
        assert response.status_code == 422
        assert response.json()["error"] == "invalid_request"
        assert "top_k exceeds maximum" in response.json()["message"]

    def test_query_reuses_request_id_header(self, client: TestClient):
        response = client.post(
            "/query",
            json={"question": "What is grounding?"},
            headers={"X-Request-ID": "test-correlation-123"},
        )
        assert response.headers["X-Request-ID"] == "test-correlation-123"
        assert response.json()["request_id"] == "test-correlation-123"

    def test_pipeline_failure_returns_502(self, settings: Settings):
        app = create_app(settings=settings, pipeline=ExplodingPipeline())
        with TestClient(app) as client:
            response = client.post("/query", json={"question": "anything at all?"})
        assert response.status_code == 502
        body = response.json()
        assert body["error"] == "pipeline_execution_error"
        assert "vector index corrupt" in body["detail"]
        assert body["request_id"]

    def test_unavailable_pipeline_returns_503(self, settings: Settings):
        bad = Settings.from_env({"RAG_PIPELINE_TARGET": "no_such_module_xyz:Pipeline"})
        app = create_app(settings=bad)
        with TestClient(app) as client:
            response = client.post("/query", json={"question": "anything at all?"})
        assert response.status_code == 503
        assert response.json()["error"] == "pipeline_unavailable"


class TestMetrics:
    """GET /metrics behaviour."""

    def test_metrics_json_reflects_traffic(self, client: TestClient):
        client.get("/health")
        client.post("/query", json={"question": "What is offline RAG?"})
        client.post("/query", json={"question": "What is offline RAG?"})

        response = client.get("/metrics")
        assert response.status_code == 200
        body = response.json()
        assert body["requests_total"] >= 3
        assert body["query_total"] == 2
        assert body["query_cached"] == 1
        assert body["cache_hits"] == 1
        assert body["cache_misses"] == 1
        assert 0.0 < body["cache_hit_rate"] <= 1.0
        assert body["request_latency_ms"]["count"] >= 3
        assert body["pipeline_latency_ms"]["count"] >= 1
        assert body["pipeline"]["ready"] is True

    def test_metrics_prometheus_format(self, client: TestClient):
        client.post("/query", json={"question": "What is a chunk?"})
        response = client.get("/metrics", params={"format": "prometheus"})
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        text = response.text
        assert "rag_api_requests_total" in text
        assert "rag_api_query_total" in text
        assert "rag_api_pipeline_ready 1" in text

    def test_metrics_rejects_unknown_format(self, client: TestClient):
        response = client.get("/metrics", params={"format": "xml"})
        assert response.status_code == 422


class TestOpenAPIAndDocs:
    """Documentation endpoints."""

    def test_openapi_schema_exposes_endpoints(self, client: TestClient):
        response = client.get("/openapi.json")
        assert response.status_code == 200
        schema = response.json()
        assert schema["info"]["title"] == "Offline RAG Assistant"
        assert "/query" in schema["paths"]
        assert "/health" in schema["paths"]
        assert "/metrics" in schema["paths"]
        query_op = schema["paths"]["/query"]["post"]
        assert query_op["tags"] == ["rag"]
        assert "422" in query_op["responses"]
        assert "503" in query_op["responses"]

    def test_swagger_docs_available(self, client: TestClient):
        response = client.get("/docs")
        assert response.status_code == 200
        assert "swagger" in response.text.lower()

    def test_docs_can_be_disabled(self, settings: Settings):
        disabled = Settings.from_env({"RAG_DOCS_ENABLED": "false"})
        app = create_app(settings=disabled, pipeline=StubRAGPipeline())
        with TestClient(app) as client:
            assert client.get("/docs").status_code == 404
            assert client.get("/openapi.json").status_code == 404
            health = client.get("/health").json()
            assert health["docs_url"] is None


class TestMisc:
    """Cross-cutting behaviour."""

    def test_root_returns_service_info(self, client: TestClient):
        response = client.get("/")
        assert response.status_code == 200
        body = response.json()
        assert body["service"] == "Offline RAG Assistant"
        assert body["docs"] == "/docs"

    def test_unknown_route_returns_404_envelope(self, client: TestClient):
        response = client.get("/definitely-not-a-route")
        assert response.status_code == 404
        assert "X-Request-ID" in response.headers

    def test_invalid_env_port_raises(self):
        with pytest.raises(ValueError, match="RAG_PORT"):
            Settings.from_env({"RAG_PORT": "not-a-port"})

    def test_invalid_cache_ttl_raises(self):
        with pytest.raises(ValueError, match="RAG_CACHE_TTL_SECONDS"):
            Settings.from_env({"RAG_CACHE_TTL_SECONDS": "-1"})

    def test_cache_disabled_still_serves_queries(self):
        disabled = Settings.from_env({"RAG_CACHE_ENABLED": "false"})
        app = create_app(settings=disabled, pipeline=StubRAGPipeline())
        with TestClient(app) as client:
            payload = {"question": "What is offline RAG?"}
            first = client.post("/query", json=payload)
            second = client.post("/query", json=payload)
            assert first.status_code == second.status_code == 200
            assert first.json()["cached"] is False
            assert second.json()["cached"] is False
            health = client.get("/health").json()
            assert health["cache"]["enabled"] is False

    def test_strip_whitespace_in_question(self, client: TestClient):
        response = client.post(
            "/query", json={"question": "  What is a vector store?  "}
        )
        assert response.status_code == 200
        assert response.json()["question"] == "What is a vector store?"


class TestSchemas:
    """Pydantic model behaviour in isolation."""

    def test_query_request_strips_and_rejects_blank(self):
        model = QueryRequest(question="  hello  ")
        assert model.question == "hello"
        with pytest.raises(ValueError):
            QueryRequest(question="   ")

    def test_source_score_bounds(self):
        with pytest.raises(ValueError):
            Source(
                document_id="d",
                snippet="s",
                score=1.5,
                rank=1,
            )

    def test_stub_pipeline_deterministic(self):
        stub = StubRAGPipeline()
        first = stub.query("What is offline RAG?", top_k=3)
        second = stub.query("What is offline RAG?", top_k=3)
        assert first.answer == second.answer
        assert [s.document_id for s in first.sources] == [
            s.document_id for s in second.sources
        ]
        assert stub.query_count == 2

    def test_stub_pipeline_no_overlap(self):
        stub = StubRAGPipeline()
        result = stub.query("zzz qqq xxx", top_k=3)
        assert result.sources == []
        assert "No relevant information" in result.answer
