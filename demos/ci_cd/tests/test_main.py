from fastapi.testclient import TestClient

from app.main import APP_VERSION, app

client = TestClient(app)


def test_root() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["service"] == "cicd-demo"
    assert body["status"] == "ok"
    assert body["version"] == APP_VERSION


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "healthy"}


def test_version() -> None:
    resp = client.get("/version")
    assert resp.status_code == 200
    assert resp.json() == {"version": APP_VERSION}


def test_greet() -> None:
    resp = client.get("/api/greet/minh")
    assert resp.status_code == 200
    body = resp.json()
    assert body["message"] == "Hello, minh!"
    assert body["version"] == APP_VERSION


def test_greet_encodes_special_chars() -> None:
    resp = client.get("/api/greet/nguyen%20l%C3%BA%20minh")
    assert resp.status_code == 200
    assert "Hello," in resp.json()["message"]
