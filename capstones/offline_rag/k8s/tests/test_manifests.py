"""Unit tests for the offline-rag Kubernetes manifest linter.

Run from capstones/offline_rag/:
    pytest k8s/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

K8S_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(K8S_DIR))

import validate  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def manifests() -> dict[str, list[dict]]:
    """All production manifests loaded from k8s/."""
    loaded, findings = validate.load_all_manifests(K8S_DIR)
    parse_errors = [f for f in findings if f.level == "error"]
    assert not parse_errors, f"parse failures: {parse_errors}"
    return loaded


@pytest.fixture(scope="module")
def all_docs(manifests: dict[str, list[dict]]) -> list[dict]:
    """Flattened list of every document across all files."""
    return [doc for docs in manifests.values() for doc in docs]


def _by_kind(all_docs: list[dict], kind: str) -> list[dict]:
    return [d for d in all_docs if d.get("kind") == kind]


# ---------------------------------------------------------------------------
# YAML syntax & basic structure
# ---------------------------------------------------------------------------


def test_every_file_parses(manifests: dict[str, list[dict]]) -> None:
    assert manifests, "no manifest files found"
    assert len(manifests) >= 5, f"expected >=5 files, got {list(manifests)}"


def test_all_docs_have_identity(manifests: dict[str, list[dict]]) -> None:
    for fname, docs in manifests.items():
        for index, doc in enumerate(docs):
            assert doc.get("apiVersion"), f"{fname}[{index}] missing apiVersion"
            assert doc.get("kind"), f"{fname}[{index}] missing kind"
            assert (doc.get("metadata") or {}).get("name"), (
                f"{fname}[{index}] missing metadata.name"
            )


def test_required_kinds_present(all_docs: list[dict]) -> None:
    kinds = {d.get("kind") for d in all_docs}
    for required in validate.REQUIRED_KINDS:
        assert required in kinds, f"missing required kind {required}"


# ---------------------------------------------------------------------------
# Deployment: probes, resources, security
# ---------------------------------------------------------------------------


def test_deployment_has_three_probes(all_docs: list[dict]) -> None:
    deployments = _by_kind(all_docs, "Deployment")
    assert deployments, "no Deployment found"
    for deploy in deployments:
        containers = (
            (deploy.get("spec") or {})
            .get("template", {})
            .get("spec", {})
            .get("containers")
            or []
        )
        assert containers, "Deployment has no containers"
        for container in containers:
            for probe in ("livenessProbe", "readinessProbe", "startupProbe"):
                assert probe in container, (
                    f"{deploy['metadata']['name']}/{container.get('name')} "
                    f"missing {probe}"
                )
                assert container[probe].get("httpGet", {}).get("path"), (
                    f"{probe} missing httpGet.path"
                )


def test_probes_target_health_endpoint(all_docs: list[dict]) -> None:
    for deploy in _by_kind(all_docs, "Deployment"):
        for container in deploy["spec"]["template"]["spec"].get("containers") or []:
            for probe in ("livenessProbe", "readinessProbe", "startupProbe"):
                path = container[probe]["httpGet"]["path"]
                assert path == "/health", f"{probe} path is {path}, expected /health"


def test_deployment_resources_requests_and_limits(all_docs: list[dict]) -> None:
    for deploy in _by_kind(all_docs, "Deployment"):
        for container in deploy["spec"]["template"]["spec"]["containers"]:
            resources = container.get("resources") or {}
            assert "requests" in resources, "missing resources.requests"
            assert "limits" in resources, "missing resources.limits"
            assert "cpu" in resources["requests"]
            assert "memory" in resources["requests"]


def test_deployment_runs_as_non_root(all_docs: list[dict]) -> None:
    for deploy in _by_kind(all_docs, "Deployment"):
        pod_spec = deploy["spec"]["template"]["spec"]
        assert pod_spec.get("securityContext", {}).get("runAsNonRoot") is True
        for container in pod_spec.get("containers") or []:
            sc = container.get("securityContext") or {}
            assert sc.get("allowPrivilegeEscalation") is False
            assert "ALL" in (sc.get("capabilities") or {}).get("drop", []), (
                "capabilities.drop must include ALL"
            )


def test_deployment_env_from_configmap(all_docs: list[dict]) -> None:
    cm_names = {d["metadata"]["name"] for d in _by_kind(all_docs, "ConfigMap")}
    assert cm_names, "no ConfigMap defined"
    for deploy in _by_kind(all_docs, "Deployment"):
        for container in deploy["spec"]["template"]["spec"]["containers"]:
            refs = [
                r.get("configMapRef", {}).get("name")
                for r in (container.get("envFrom") or [])
            ]
            assert any(r in cm_names for r in refs), (
                f"container {container.get('name')} envFrom does not reference "
                "a known ConfigMap"
            )


def test_deployment_mounts_volume_claims(all_docs: list[dict]) -> None:
    pvc_names = {d["metadata"]["name"] for d in _by_kind(all_docs, "PersistentVolumeClaim")}
    for deploy in _by_kind(all_docs, "Deployment"):
        volumes = deploy["spec"]["template"]["spec"].get("volumes") or []
        claim_names = [
            v.get("persistentVolumeClaim", {}).get("claimName")
            for v in volumes
            if v.get("persistentVolumeClaim")
        ]
        assert claim_names, "Deployment should mount PVCs for models/data/embeddings"
        for claim in claim_names:
            assert claim in pvc_names, f"missing PVC {claim}"


# ---------------------------------------------------------------------------
# ConfigMap: offline + env contract
# ---------------------------------------------------------------------------


def test_configmap_has_offline_flags(all_docs: list[dict]) -> None:
    cms = _by_kind(all_docs, "ConfigMap")
    assert cms
    data = cms[0].get("data") or {}
    assert data.get("HF_HUB_OFFLINE") == "1"
    assert data.get("TRANSFORMERS_OFFLINE") == "1"


def test_configmap_binds_non_loopback_in_cluster(all_docs: list[dict]) -> None:
    """In-cluster the API must listen on 0.0.0.0, not 127.0.0.1."""
    cms = _by_kind(all_docs, "ConfigMap")
    data = cms[0].get("data") or {}
    assert data.get("RAG_HOST") == "0.0.0.0"
    assert data.get("RAG_PORT") == "8000"


def test_configmap_core_rag_knobs(all_docs: list[dict]) -> None:
    data = _by_kind(all_docs, "ConfigMap")[0].get("data") or {}
    for key in (
        "RAG_PROFILE",
        "RAG_DATA_DIR",
        "RAG_MODELS_DIR",
        "RAG_CHUNK_SIZE",
        "RAG_RRF_K",
        "RAG_RETRIEVER",
        "RAG_RERANK_TOP_K",
        "RAG_RERANK_THRESHOLD",
        "RAG_MAX_AGENT_ITERATIONS",
    ):
        assert key in data, f"ConfigMap missing {key}"


# ---------------------------------------------------------------------------
# Service / HPA / Ingress cross-references
# ---------------------------------------------------------------------------


def test_service_selector_matches_pod_labels(all_docs: list[dict]) -> None:
    pod_label_sets = [
        d["spec"]["template"]["metadata"].get("labels") or {}
        for d in _by_kind(all_docs, "Deployment")
    ]
    services = _by_kind(all_docs, "Service")
    assert services, "no Service defined"
    matched = 0
    for svc in services:
        selector = svc.get("spec", {}).get("selector") or {}
        if not selector:
            continue  # empty selector is a warning only
        ok = any(
            all(labels.get(k) == v for k, v in selector.items())
            for labels in pod_label_sets
        )
        assert ok, (
            f"Service {svc['metadata']['name']} selector {selector} matches nothing"
        )
        matched += 1
    assert matched >= 1, "at least one Service must select the API pods"


def test_hpa_targets_existing_deployment(all_docs: list[dict]) -> None:
    deploy_names = {d["metadata"]["name"] for d in _by_kind(all_docs, "Deployment")}
    hpas = _by_kind(all_docs, "HorizontalPodAutoscaler")
    assert hpas, "no HPA defined"
    for hpa in hpas:
        target = hpa["spec"]["scaleTargetRef"]
        assert target["kind"] == "Deployment"
        assert target["name"] in deploy_names


def test_hpa_has_cpu_metric(all_docs: list[dict]) -> None:
    for hpa in _by_kind(all_docs, "HorizontalPodAutoscaler"):
        metrics = hpa["spec"].get("metrics") or []
        cpu = [
            m
            for m in metrics
            if m.get("type") == "Resource"
            and m.get("resource", {}).get("name") == "cpu"
        ]
        assert cpu, "HPA must scale on CPU"
        target = cpu[0]["resource"]["target"]
        assert target["type"] == "Utilization"
        assert 1 <= target["averageUtilization"] <= 100


def test_hpa_bounds_are_sane(all_docs: list[dict]) -> None:
    for hpa in _by_kind(all_docs, "HorizontalPodAutoscaler"):
        spec = hpa["spec"]
        assert spec["minReplicas"] >= 1
        assert spec["maxReplicas"] >= spec["minReplicas"]
        assert spec["maxReplicas"] <= 50, "maxReplicas should stay bounded"


def test_ingress_references_service_port(all_docs: list[dict]) -> None:
    services = {}
    for svc in _by_kind(all_docs, "Service"):
        ports = {int(p["port"]) for p in svc["spec"].get("ports") or []}
        services[svc["metadata"]["name"]] = ports
    ingresses = _by_kind(all_docs, "Ingress")
    assert ingresses, "no Ingress defined"
    checked = 0
    for ing in ingresses:
        for rule in ing["spec"].get("rules") or []:
            for path in rule.get("http", {}).get("paths") or []:
                backend = path["backend"]["service"]
                assert backend["name"] in services, (
                    f"Ingress references unknown service {backend['name']}"
                )
                port = backend["port"]["number"]
                assert port in services[backend["name"]]
                checked += 1
    assert checked >= 1, "Ingress must declare at least one backend path"


def test_ingress_disables_proxy_buffering_for_sse(all_docs: list[dict]) -> None:
    """SSE token streaming breaks if the proxy buffers the response body."""
    for ing in _by_kind(all_docs, "Ingress"):
        annotations = ing["metadata"].get("annotations") or {}
        if "nginx.ingress.kubernetes.io/proxy-buffering" in annotations:
            assert annotations["nginx.ingress.kubernetes.io/proxy-buffering"] == "off"


# ---------------------------------------------------------------------------
# Linter self-tests (find real bugs it should catch)
# ---------------------------------------------------------------------------


def test_validator_catches_missing_probe(tmp_path: Path) -> None:
    bad = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "x"},
        "spec": {
            "selector": {"matchLabels": {"a": "b"}},
            "template": {
                "metadata": {"labels": {"a": "b"}},
                "spec": {
                    "containers": [
                        {
                            "name": "c",
                            "image": "img",
                            "resources": {
                                "requests": {"cpu": "1"},
                                "limits": {"cpu": "1"},
                            },
                        }
                    ]
                },
            },
        },
    }
    (tmp_path / "deploy.yaml").write_text(yaml.safe_dump(bad), encoding="utf-8")
    findings = validate.run_all_checks(tmp_path)
    messages = [f.message for f in findings if f.level == "error"]
    assert any("livenessProbe" in m for m in messages)
    assert any("readinessProbe" in m for m in messages)


def test_validator_catches_orphan_pvc_ref(tmp_path: Path) -> None:
    deploy = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {"name": "x"},
        "spec": {
            "selector": {"matchLabels": {"a": "b"}},
            "template": {
                "metadata": {"labels": {"a": "b"}},
                "spec": {
                    "containers": [
                        {
                            "name": "c",
                            "image": "img",
                            "livenessProbe": {
                                "httpGet": {"path": "/health", "port": 8000}
                            },
                            "readinessProbe": {
                                "httpGet": {"path": "/health", "port": 8000}
                            },
                            "resources": {
                                "requests": {"cpu": "1"},
                                "limits": {"cpu": "1"},
                            },
                        }
                    ],
                    "volumes": [
                        {
                            "name": "v",
                            "persistentVolumeClaim": {"claimName": "does-not-exist"},
                        }
                    ],
                },
            },
        },
    }
    (tmp_path / "deploy.yaml").write_text(yaml.safe_dump(deploy), encoding="utf-8")
    findings = validate.run_all_checks(tmp_path)
    messages = [f.message for f in findings if f.level == "error"]
    assert any("does-not-exist" in m for m in messages)


def test_validator_cli_exit_zero_on_real_manifests() -> None:
    assert validate.main(["--dir", str(K8S_DIR)]) == 0
