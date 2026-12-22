"""Lint the offline-rag Kubernetes manifests without a cluster.

Validates YAML syntax, required kinds/fields, probe presence, label
consistency, and cross-references (Service selector -> Deployment template,
HPA target -> Deployment, volumeClaimNames -> PVCs, envFrom -> ConfigMap).

Usage:
    python validate.py            # human-readable report, exit 0/1
    python validate.py --json     # machine-readable findings

Exit codes: 0 = clean, 1 = errors found, 2 = usage/IO failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator

import yaml

K8S_DIR = Path(__file__).resolve().parent

REQUIRED_KINDS = {
    "Deployment",
    "Service",
    "ConfigMap",
    "HorizontalPodAutoscaler",
    "Ingress",
}


@dataclass(frozen=True)
class Finding:
    """A single validation issue."""

    level: str  # "error" | "warning"
    file: str
    message: str


def load_documents(path: Path) -> list[dict[str, Any]]:
    """Parse a multi-document YAML file into a list of mappings.

    Raises:
        yaml.YAMLError: if the file is not valid YAML.
        ValueError: if a document is not a mapping (e.g. empty file).
    """
    with path.open("r", encoding="utf-8") as handle:
        docs = list(yaml.safe_load_all(handle))
    for index, doc in enumerate(docs):
        if doc is None:
            continue
        if not isinstance(doc, dict):
            raise ValueError(f"{path.name}: document {index} is not a mapping")
    return [d for d in docs if d is not None]


def iter_manifest_files(directory: Path) -> Iterator[Path]:
    """Yield *.yaml / *.yml files, skipping kustomization and overlays."""
    for pattern in ("*.yaml", "*.yml"):
        for path in sorted(directory.glob(pattern)):
            if path.name in {"kustomization.yaml", "kustomization.yml"}:
                continue
            if "overlays" in path.parts:
                continue
            yield path


def load_all_manifests(
    directory: Path,
) -> tuple[dict[str, list[dict[str, Any]]], list[Finding]]:
    """Load every manifest; return mapping file -> docs plus parse findings."""
    manifests: dict[str, list[dict[str, Any]]] = {}
    findings: list[Finding] = []
    for path in iter_manifest_files(directory):
        try:
            docs = load_documents(path)
        except (yaml.YAMLError, ValueError) as exc:
            findings.append(Finding("error", path.name, f"YAML parse failure: {exc}"))
            continue
        manifests[path.name] = docs
    return manifests, findings


def check_required_kinds(manifests: dict[str, list[dict[str, Any]]]) -> list[Finding]:
    """Ensure the five required kinds are present somewhere."""
    found: set[str] = set()
    for docs in manifests.values():
        for doc in docs:
            kind = doc.get("kind")
            if kind:
                found.add(kind)
    missing = sorted(REQUIRED_KINDS - found)
    return [
        Finding("error", "*", f"required kind {kind!r} not found in any manifest")
        for kind in missing
    ]


def check_metadata(docs: list[dict[str, Any]], file: str) -> list[Finding]:
    """Every document needs apiVersion, kind, and metadata.name."""
    findings: list[Finding] = []
    for index, doc in enumerate(docs):
        where = f"{file}[{index}]"
        if not doc.get("apiVersion"):
            findings.append(Finding("error", where, "missing apiVersion"))
        if not doc.get("kind"):
            findings.append(Finding("error", where, "missing kind"))
        name = (doc.get("metadata") or {}).get("name")
        if not name:
            findings.append(Finding("error", where, "missing metadata.name"))
    return findings


def check_deployment(docs: list[dict[str, Any]], file: str) -> list[Finding]:
    """Deployment must define probes, resources, selector, and securityContext."""
    findings: list[Finding] = []
    for doc in docs:
        if doc.get("kind") != "Deployment":
            continue
        spec = doc.get("spec") or {}
        template = spec.get("template") or {}
        pod_spec = template.get("spec") or {}
        containers = pod_spec.get("containers") or []
        if not spec.get("selector", {}).get("matchLabels"):
            findings.append(
                Finding("error", file, "Deployment missing spec.selector.matchLabels")
            )
        if not containers:
            findings.append(Finding("error", file, "Deployment has no containers"))
            continue
        for container in containers:
            cname = container.get("name", "?")
            probes = {
                key: container.get(key)
                for key in ("livenessProbe", "readinessProbe", "startupProbe")
            }
            for probe_name, probe in probes.items():
                if probe is None:
                    findings.append(
                        Finding("error", file, f"container {cname!r} missing {probe_name}")
                    )
                    continue
                if not (
                    probe.get("httpGet") or probe.get("tcpSocket") or probe.get("exec")
                ):
                    findings.append(
                        Finding(
                            "error",
                            file,
                            f"container {cname!r} {probe_name} has no handler "
                            "(httpGet/tcpSocket/exec)",
                        )
                    )
            resources = container.get("resources") or {}
            if not resources.get("requests") or not resources.get("limits"):
                findings.append(
                    Finding(
                        "error",
                        file,
                        f"container {cname!r} must set resources.requests and "
                        "resources.limits",
                    )
                )
            if not (container.get("envFrom") or container.get("env")):
                findings.append(
                    Finding(
                        "warning",
                        file,
                        f"container {cname!r} has no env/envFrom "
                        "(config expected via ConfigMap)",
                    )
                )
        if pod_spec.get("securityContext", {}).get("runAsNonRoot") is not True:
            findings.append(
                Finding(
                    "warning", file, "pod securityContext.runAsNonRoot should be true"
                )
            )
    return findings


def check_service_selector(
    manifests: dict[str, list[dict[str, Any]]],
) -> list[Finding]:
    """Service selectors must match some Deployment's pod template labels."""
    findings: list[Finding] = []
    pod_label_sets: list[dict[str, str]] = []
    for docs in manifests.values():
        for doc in docs:
            if doc.get("kind") == "Deployment":
                labels = (
                    (doc.get("spec") or {})
                    .get("template", {})
                    .get("metadata", {})
                    .get("labels")
                    or {}
                )
                if labels:
                    pod_label_sets.append(labels)
    for fname, docs in manifests.items():
        for doc in docs:
            if doc.get("kind") != "Service":
                continue
            selector = (doc.get("spec") or {}).get("selector") or {}
            if not selector:
                findings.append(Finding("warning", fname, "Service has empty selector"))
                continue
            if not any(
                all(labels.get(k) == v for k, v in selector.items())
                for labels in pod_label_sets
            ):
                findings.append(
                    Finding(
                        "error",
                        fname,
                        f"Service selector {selector} matches no Deployment pod template",
                    )
                )
    return findings


def check_hpa_target(manifests: dict[str, list[dict[str, Any]]]) -> list[Finding]:
    """HPA scaleTargetRef must point at an existing Deployment name."""
    findings: list[Finding] = []
    deploy_names: set[str] = set()
    for docs in manifests.values():
        for doc in docs:
            if doc.get("kind") == "Deployment":
                name = (doc.get("metadata") or {}).get("name")
                if name:
                    deploy_names.add(name)
    for fname, docs in manifests.items():
        for doc in docs:
            if doc.get("kind") != "HorizontalPodAutoscaler":
                continue
            target = (doc.get("spec") or {}).get("scaleTargetRef") or {}
            target_name = target.get("name")
            if target.get("kind") == "Deployment" and target_name not in deploy_names:
                findings.append(
                    Finding(
                        "error",
                        fname,
                        f"HPA scaleTargetRef.name {target_name!r} is not a known "
                        "Deployment",
                    )
                )
            metrics = (doc.get("spec") or {}).get("metrics") or []
            if not metrics:
                findings.append(Finding("error", fname, "HPA has no metrics"))
            else:
                has_cpu = any(
                    m.get("type") == "Resource"
                    and (m.get("resource") or {}).get("name") == "cpu"
                    for m in metrics
                )
                has_custom = any(
                    m.get("type") in {"Pods", "Object", "External"} for m in metrics
                )
                if not has_cpu and not has_custom:
                    findings.append(
                        Finding(
                            "error",
                            fname,
                            "HPA must define CPU and/or custom metrics",
                        )
                    )
    return findings


def check_configmap_env_from(
    manifests: dict[str, list[dict[str, Any]]],
) -> list[Finding]:
    """Every envFrom configMapRef must resolve to a declared ConfigMap."""
    findings: list[Finding] = []
    configmap_names: set[str] = set()
    for docs in manifests.values():
        for doc in docs:
            if doc.get("kind") == "ConfigMap":
                name = (doc.get("metadata") or {}).get("name")
                if name:
                    configmap_names.add(name)
    for fname, docs in manifests.items():
        for doc in docs:
            if doc.get("kind") != "Deployment":
                continue
            containers = (
                ((doc.get("spec") or {}).get("template") or {}).get("spec") or {}
            ).get("containers") or []
            for container in containers:
                for ref in container.get("envFrom") or []:
                    cm_ref = ref.get("configMapRef") or {}
                    if cm_ref.get("name") not in configmap_names:
                        findings.append(
                            Finding(
                                "error",
                                fname,
                                f"envFrom configMapRef {cm_ref.get('name')!r} not found",
                            )
                        )
    return findings


def check_pvc_references(manifests: dict[str, list[dict[str, Any]]]) -> list[Finding]:
    """Volumes claiming a PVC must reference an existing PersistentVolumeClaim."""
    findings: list[Finding] = []
    pvc_names: set[str] = set()
    for docs in manifests.values():
        for doc in docs:
            if doc.get("kind") == "PersistentVolumeClaim":
                name = (doc.get("metadata") or {}).get("name")
                if name:
                    pvc_names.add(name)
    for fname, docs in manifests.items():
        for doc in docs:
            if doc.get("kind") != "Deployment":
                continue
            volumes = (
                ((doc.get("spec") or {}).get("template") or {}).get("spec") or {}
            ).get("volumes") or []
            for volume in volumes:
                claim = (volume.get("persistentVolumeClaim") or {}).get("claimName")
                if claim and claim not in pvc_names:
                    findings.append(
                        Finding(
                            "error",
                            fname,
                            f"volume {volume.get('name')!r} references missing PVC "
                            f"{claim!r}",
                        )
                    )
    return findings


def check_ingress_backend(manifests: dict[str, list[dict[str, Any]]]) -> list[Finding]:
    """Ingress backends must reference a declared Service + port."""
    findings: list[Finding] = []
    services: dict[str, set[int]] = {}
    for docs in manifests.values():
        for doc in docs:
            if doc.get("kind") == "Service":
                name = (doc.get("metadata") or {}).get("name")
                ports = {
                    int(p.get("port"))
                    for p in (doc.get("spec") or {}).get("ports") or []
                    if p.get("port") is not None
                }
                if name:
                    services[name] = ports
    for fname, docs in manifests.items():
        for doc in docs:
            if doc.get("kind") != "Ingress":
                continue
            for rule in (doc.get("spec") or {}).get("rules") or []:
                for path in (rule.get("http") or {}).get("paths") or []:
                    backend = (path.get("backend") or {}).get("service") or {}
                    svc_name = backend.get("name")
                    port = (backend.get("port") or {}).get("number")
                    if svc_name not in services:
                        findings.append(
                            Finding(
                                "error",
                                fname,
                                f"Ingress backend service {svc_name!r} not found",
                            )
                        )
                    elif port is not None and port not in services[svc_name]:
                        findings.append(
                            Finding(
                                "error",
                                fname,
                                f"Ingress backend port {port} not exposed by service "
                                f"{svc_name!r}",
                            )
                        )
    return findings


def run_all_checks(directory: Path = K8S_DIR) -> list[Finding]:
    """Run every check against the manifests in *directory*."""
    manifests, findings = load_all_manifests(directory)
    findings.extend(check_required_kinds(manifests))
    for fname, docs in manifests.items():
        findings.extend(check_metadata(docs, fname))
        findings.extend(check_deployment(docs, fname))
    findings.extend(check_service_selector(manifests))
    findings.extend(check_hpa_target(manifests))
    findings.extend(check_configmap_env_from(manifests))
    findings.extend(check_pvc_references(manifests))
    findings.extend(check_ingress_backend(manifests))
    return findings


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit findings as JSON")
    parser.add_argument(
        "--dir",
        type=Path,
        default=K8S_DIR,
        help="manifest directory (default: alongside this script)",
    )
    args = parser.parse_args(argv)

    if not args.dir.is_dir():
        print(f"error: not a directory: {args.dir}", file=sys.stderr)
        return 2

    try:
        findings = run_all_checks(args.dir)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    errors = [f for f in findings if f.level == "error"]
    warnings = [f for f in findings if f.level == "warning"]

    if args.json:
        print(json.dumps([asdict(f) for f in findings], indent=2, ensure_ascii=False))
    else:
        for finding in findings:
            print(f"[{finding.level.upper():7}] {finding.file}: {finding.message}")
        print(
            f"\n{len(errors)} error(s), {len(warnings)} warning(s) " f"in {args.dir}"
        )

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
