"""Demo application for the CI/CD pipeline."""

from fastapi import FastAPI

app = FastAPI(title="CI/CD Demo API", version="1.0.0")

APP_VERSION = "1.0.0"


@app.get("/")
def root() -> dict:
    return {"service": "cicd-demo", "status": "ok", "version": APP_VERSION}


@app.get("/health")
def health() -> dict:
    return {"status": "healthy"}


@app.get("/version")
def version() -> dict:
    return {"version": APP_VERSION}


@app.get("/api/greet/{name}")
def greet(name: str) -> dict:
    return {"message": f"Hello, {name}!", "version": APP_VERSION}
