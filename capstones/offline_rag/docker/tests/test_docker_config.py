"""Unit tests for Docker configuration validation.

These tests validate the Docker setup without requiring Docker to be running.
They check configuration files, environment variables, and resource definitions.
"""

import os
import yaml
import pytest
from pathlib import Path
from typing import Dict, Any


class TestDockerComposeConfig:
    """Test suite for docker-compose.yml validation."""

    @pytest.fixture
    def docker_compose_path(self) -> Path:
        """Return path to docker-compose.yml."""
        return Path(__file__).parent.parent / "docker-compose.yml"

    @pytest.fixture
    def docker_compose_config(self, docker_compose_path: Path) -> Dict[str, Any]:
        """Load and parse docker-compose.yml."""
        with open(docker_compose_path, 'r') as f:
            return yaml.safe_load(f)

    def test_docker_compose_exists(self, docker_compose_path: Path) -> None:
        """Verify docker-compose.yml exists."""
        assert docker_compose_path.exists(), "docker-compose.yml not found"

    def test_required_services_present(self, docker_compose_config: Dict[str, Any]) -> None:
        """Verify all required services are defined."""
        services = docker_compose_config.get('services', {})
        required_services = ['rag-api', 'chromadb', 'prometheus', 'grafana']

        for service in required_services:
            assert service in services, f"Required service '{service}' not found"

    def test_rag_api_configuration(self, docker_compose_config: Dict[str, Any]) -> None:
        """Validate RAG API service configuration."""
        rag_api = docker_compose_config['services']['rag-api']

        # Check build context
        assert 'build' in rag_api, "rag-api must have build configuration"
        assert rag_api['build']['dockerfile'] == 'Dockerfile'

        # Check ports
        assert '8000:8000' in rag_api['ports'], "rag-api must expose port 8000"

        # Check environment variables
        env_vars = rag_api.get('environment', [])
        assert any('HF_HUB_OFFLINE=1' in str(env) for env in env_vars), \
            "rag-api must set HF_HUB_OFFLINE=1 for offline mode"

        # Check health check
        assert 'healthcheck' in rag_api, "rag-api must have health check"

        # Check resource limits
        assert 'deploy' in rag_api, "rag-api must have resource limits"
        assert 'resources' in rag_api['deploy']

    def test_chromadb_configuration(self, docker_compose_config: Dict[str, Any]) -> None:
        """Validate ChromaDB service configuration."""
        chromadb = docker_compose_config['services']['chromadb']

        # Check image
        assert 'image' in chromadb, "chromadb must use pre-built image"

        # Check ports
        assert '8001:8000' in chromadb['ports'], "chromadb must expose port 8001"

        # Check volumes
        assert 'volumes' in chromadb, "chromadb must have persistent storage"

        # Check health check
        assert 'healthcheck' in chromadb, "chromadb must have health check"

    def test_network_defined(self, docker_compose_config: Dict[str, Any]) -> None:
        """Verify network is defined."""
        assert 'networks' in docker_compose_config, "Networks must be defined"
        assert 'rag-network' in docker_compose_config['networks']

    def test_volumes_defined(self, docker_compose_config: Dict[str, Any]) -> None:
        """Verify volumes are defined."""
        assert 'volumes' in docker_compose_config, "Volumes must be defined"
        required_volumes = ['chroma-data', 'prometheus-data', 'grafana-data']

        for volume in required_volumes:
            assert volume in docker_compose_config['volumes'], \
                f"Required volume '{volume}' not found"


class TestDockerfile:
    """Test suite for Dockerfile validation."""

    @pytest.fixture
    def dockerfile_path(self) -> Path:
        """Return path to Dockerfile."""
        return Path(__file__).parent.parent / "Dockerfile"

    @pytest.fixture
    def dockerfile_content(self, dockerfile_path: Path) -> str:
        """Load Dockerfile content."""
        with open(dockerfile_path, 'r') as f:
            return f.read()

    def test_dockerfile_exists(self, dockerfile_path: Path) -> None:
        """Verify Dockerfile exists."""
        assert dockerfile_path.exists(), "Dockerfile not found"

    def test_multistage_build(self, dockerfile_content: str) -> None:
        """Verify multi-stage build is used."""
        assert 'FROM' in dockerfile_content, "Dockerfile must have FROM instruction"
        assert dockerfile_content.count('FROM') >= 2, \
            "Dockerfile must use multi-stage build (at least 2 FROM instructions)"

    def test_non_root_user(self, dockerfile_content: str) -> None:
        """Verify non-root user is created and used."""
        assert 'useradd' in dockerfile_content or 'adduser' in dockerfile_content, \
            "Dockerfile must create non-root user"
        assert 'USER' in dockerfile_content, "Dockerfile must switch to non-root user"

    def test_health_check(self, dockerfile_content: str) -> None:
        """Verify health check is defined."""
        assert 'HEALTHCHECK' in dockerfile_content, \
            "Dockerfile must define HEALTHCHECK"

    def test_offline_mode(self, dockerfile_content: str) -> None:
        """Verify offline mode is enforced."""
        assert 'HF_HUB_OFFLINE=1' in dockerfile_content, \
            "Dockerfile must set HF_HUB_OFFLINE=1"
        assert 'TRANSFORMERS_OFFLINE=1' in dockerfile_content, \
            "Dockerfile must set TRANSFORMERS_OFFLINE=1"


class TestRequirements:
    """Test suite for requirements.txt validation."""

    @pytest.fixture
    def requirements_path(self) -> Path:
        """Return path to requirements.txt."""
        return Path(__file__).parent.parent / "requirements.txt"

    @pytest.fixture
    def requirements_content(self, requirements_path: Path) -> str:
        """Load requirements.txt content."""
        with open(requirements_path, 'r') as f:
            return f.read()

    def test_requirements_exists(self, requirements_path: Path) -> None:
        """Verify requirements.txt exists."""
        assert requirements_path.exists(), "requirements.txt not found"

    def test_core_dependencies(self, requirements_content: str) -> None:
        """Verify core dependencies are present."""
        core_deps = [
            'fastapi',
            'uvicorn',
            'langchain',
            'sentence-transformers',
            'chromadb',
            'tiktoken'
        ]

        for dep in core_deps:
            assert dep in requirements_content.lower(), \
                f"Core dependency '{dep}' not found in requirements.txt"

    def test_versions_pinned(self, requirements_content: str) -> None:
        """Verify versions are pinned (not using latest)."""
        lines = [line.strip() for line in requirements_content.split('\n')
                if line.strip() and not line.startswith('#')]

        for line in lines:
            if '==' in line or line.startswith('-'):
                continue
            # Allow comments and empty lines
            if not line or line.startswith('#'):
                continue
            # Check that version is pinned
            assert '==' in line or '>=' in line or '<=' in line, \
                f"Dependency '{line}' should have pinned version"


class TestEnvironmentConfig:
    """Test suite for environment configuration."""

    @pytest.fixture
    def env_example_path(self) -> Path:
        """Return path to .env.example."""
        return Path(__file__).parent.parent / ".env.example"

    def test_env_example_exists(self, env_example_path: Path) -> None:
        """Verify .env.example exists."""
        assert env_example_path.exists(), ".env.example not found"

    def test_required_env_vars_documented(self, env_example_path: Path) -> None:
        """Verify required environment variables are documented."""
        with open(env_example_path, 'r') as f:
            content = f.read()

        required_vars = [
            'HARDWARE_PROFILE',
            'GRAFANA_ADMIN_USER',
            'GRAFANA_ADMIN_PASSWORD'
        ]

        for var in required_vars:
            assert var in content, \
                f"Required environment variable '{var}' not documented in .env.example"


class TestDockerIgnore:
    """Test suite for .dockerignore validation."""

    @pytest.fixture
    def dockerignore_path(self) -> Path:
        """Return path to .dockerignore."""
        return Path(__file__).parent.parent / ".dockerignore"

    def test_dockerignore_exists(self, dockerignore_path: Path) -> None:
        """Verify .dockerignore exists."""
        assert dockerignore_path.exists(), ".dockerignore not found"

    def test_excludes_sensitive_files(self, dockerignore_path: Path) -> None:
        """Verify sensitive files are excluded."""
        with open(dockerignore_path, 'r') as f:
            content = f.read()

        sensitive_patterns = ['.git', '__pycache__', '.env', '*.pyc']

        for pattern in sensitive_patterns:
            assert pattern in content, \
                f"Sensitive pattern '{pattern}' should be in .dockerignore"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
