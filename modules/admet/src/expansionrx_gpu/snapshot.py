"""Immutable, Pass1-only snapshot manifests for ExpansionRx development data."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .data_contract import (
    COMPUTE_MOLECULE_COUNT,
    MODEL_MOLECULE_COUNT,
    PASS1_INDEX,
    SOAP_DIMENSION,
    SOAP_SPECIES,
    Split,
    assert_training_records,
    validate_compute_to_model_bridge,
    validate_development_split_counts,
    validate_soap_contract,
)


SNAPSHOT_SCHEMA = "expansionrx_gpu.pass1_snapshot.v1"


@dataclass(frozen=True)
class Pass1Snapshot:
    """A content-addressed snapshot payload, immutable after construction."""

    manifest: Mapping[str, Any]
    sha256: str


def _json_safe(value: Any) -> Any:
    """Turn immutable mapping/tuple internals back into JSON primitives."""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")


def _snapshot_hash(manifest: Mapping[str, Any]) -> str:
    unsigned = dict(manifest)
    unsigned.pop("snapshot_sha256", None)
    return sha256(canonical_json(unsigned)).hexdigest()


def hash_file(path: str | Path) -> dict[str, Any]:
    """Hash an approved feature artifact without interpreting any labels."""
    artifact = Path(path)
    if not artifact.is_file():
        raise ValueError(f"Snapshot artifact is not a file: {artifact}")
    digest = sha256()
    with artifact.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(artifact), "size_bytes": artifact.stat().st_size, "sha256": digest.hexdigest()}


def _normalize_artifacts(artifacts: Iterable[str | Path | Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for item in artifacts:
        if isinstance(item, (str, Path)):
            normalized.append(hash_file(item))
            continue
        artifact = dict(item)
        required = {"path", "size_bytes", "sha256"}
        missing = required.difference(artifact)
        if missing:
            raise ValueError(f"Snapshot artifact lacks fields: {sorted(missing)}")
        if int(artifact["size_bytes"]) < 0 or len(str(artifact["sha256"])) != 64:
            raise ValueError("Snapshot artifact has invalid size or SHA-256")
        normalized.append({key: artifact[key] for key in sorted(required)})
    paths = [entry["path"] for entry in normalized]
    if len(set(paths)) != len(paths):
        raise ValueError("Snapshot artifact paths must be unique")
    return sorted(normalized, key=lambda entry: str(entry["path"]))


def build_pass1_snapshot(
    *,
    training_records: Iterable[Mapping[str, Any]],
    compute_rows: Iterable[Mapping[str, Any]],
    model_rows: Iterable[Mapping[str, Any]],
    artifacts: Iterable[str | Path | Mapping[str, Any]],
    soap_species: Iterable[str] = SOAP_SPECIES,
    soap_dimension: int = SOAP_DIMENSION,
    pass_index: int = PASS1_INDEX,
    strict_counts: bool = False,
) -> Pass1Snapshot:
    """Create an in-memory, content-addressed Pass1 manifest.

    ``training_records`` must contain only official train/validation rows.  No
    argument accepts a test-label path, and test rows are rejected before a
    manifest can be produced.
    """
    if pass_index != PASS1_INDEX:
        raise ValueError("Only Pass1 snapshots are permitted")
    training = assert_training_records(training_records)
    split_counts = {Split.EXPANSIONRX_TRAIN: 0, Split.EXPANSIONRX_VALIDATION: 0}
    for row in training:
        split_counts[Split(row["split"])] += 1
    if strict_counts:
        validate_development_split_counts(split_counts)
    validate_soap_contract(soap_species, soap_dimension)
    bridge = validate_compute_to_model_bridge(compute_rows, model_rows, strict_counts=strict_counts)
    if strict_counts and (bridge.compute_count != COMPUTE_MOLECULE_COUNT or bridge.model_count != MODEL_MOLECULE_COUNT):
        raise ValueError("Pass1 snapshot cardinality does not satisfy the locked bridge")
    manifest: dict[str, Any] = {
        "schema": SNAPSHOT_SCHEMA,
        "stage": "pass1",
        "pass_index": PASS1_INDEX,
        "training_record_count": len(training),
        "locked_cardinality": bool(strict_counts),
        "development_split_counts": {
            Split.EXPANSIONRX_TRAIN.value: split_counts[Split.EXPANSIONRX_TRAIN],
            Split.EXPANSIONRX_VALIDATION.value: split_counts[Split.EXPANSIONRX_VALIDATION],
        },
        "compute_to_model_bridge": {
            "compute_count": bridge.compute_count,
            "model_count": bridge.model_count,
            "compute_only_count": bridge.compute_only_count,
            "resolved_model_ids": list(bridge.resolved_model_ids),
        },
        "soap": {"species": list(SOAP_SPECIES), "dimension": SOAP_DIMENSION},
        "artifacts": _normalize_artifacts(artifacts),
    }
    digest = _snapshot_hash(manifest)
    manifest["snapshot_sha256"] = digest
    return Pass1Snapshot(manifest=_freeze(manifest), sha256=digest)


def write_pass1_snapshot(snapshot: Pass1Snapshot, path: str | Path) -> Path:
    """Write once, atomically; existing manifests are never overwritten."""
    destination = Path(path)
    if destination.exists():
        raise FileExistsError(f"Snapshot is immutable and already exists: {destination}")
    verify_pass1_snapshot(snapshot.manifest)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(canonical_json(snapshot.manifest))
    try:
        # A concurrent creator wins; this snapshot must not replace it.
        if destination.exists():
            raise FileExistsError(f"Snapshot is immutable and already exists: {destination}")
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def verify_pass1_snapshot(snapshot: Mapping[str, Any] | str | Path, *, verify_artifacts: bool = False) -> Pass1Snapshot:
    """Verify manifest digest, Pass1 contract, and optionally artifact bytes."""
    if isinstance(snapshot, (str, Path)):
        with Path(snapshot).open(encoding="ascii") as handle:
            manifest = json.load(handle)
    else:
        manifest = dict(snapshot)
    if manifest.get("schema") != SNAPSHOT_SCHEMA or manifest.get("stage") != "pass1":
        raise ValueError("Not an ExpansionRx Pass1 snapshot")
    if manifest.get("pass_index") != PASS1_INDEX:
        raise ValueError("Snapshot is not restricted to Pass1")
    split_counts = manifest.get("development_split_counts")
    if not isinstance(split_counts, Mapping):
        raise ValueError("Snapshot lacks development split counts")
    normalized_counts = {
        Split.EXPANSIONRX_TRAIN: split_counts.get(Split.EXPANSIONRX_TRAIN.value),
        Split.EXPANSIONRX_VALIDATION: split_counts.get(Split.EXPANSIONRX_VALIDATION.value),
    }
    if any(not isinstance(value, int) or value < 0 for value in normalized_counts.values()):
        raise ValueError("Snapshot development split counts are invalid")
    if sum(normalized_counts.values()) != manifest.get("training_record_count"):
        raise ValueError("Snapshot training count and development split counts differ")
    if manifest.get("locked_cardinality") is True:
        validate_development_split_counts(normalized_counts)
        bridge = manifest.get("compute_to_model_bridge", {})
        if bridge.get("compute_count") != COMPUTE_MOLECULE_COUNT or bridge.get("model_count") != MODEL_MOLECULE_COUNT:
            raise ValueError("Locked snapshot has an invalid compute-to-model cardinality")
    soap = manifest.get("soap", {})
    validate_soap_contract(soap.get("species", ()), soap.get("dimension", -1))
    expected = _snapshot_hash(manifest)
    if manifest.get("snapshot_sha256") != expected:
        raise ValueError("Snapshot manifest SHA-256 does not match its content")
    artifacts = _normalize_artifacts(manifest.get("artifacts", ()))
    if artifacts != list(manifest.get("artifacts", ())):
        raise ValueError("Snapshot artifacts are not canonically ordered")
    if verify_artifacts:
        for recorded in artifacts:
            actual = hash_file(recorded["path"])
            if actual != recorded:
                raise ValueError(f"Snapshot artifact changed: {recorded['path']}")
    return Pass1Snapshot(manifest=_freeze(manifest), sha256=expected)


# Intentionally explicit aliases for future CLI wiring.
create_pass1_snapshot = build_pass1_snapshot
freeze_pass1_snapshot = write_pass1_snapshot
