"""One-way, review-gated evaluation of the frozen four-model in-house test.

This module is deliberately separate from development training.  Formal
evaluation accepts one verified frozen-route output, never arbitrary
prediction CSVs.  It independently re-verifies the development freeze, the
feature-only in-house snapshot, the route success/complete payload ledger, and
the four canonical wide prediction files before a fixed-path review gate can
reserve the fixed-path one-time consumption marker.  Labels are parsed only
after that atomic reservation.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import frozen_route as _frozen_route
from . import inhouse_features as _inhouse_features
from .data_contract import INHOUSE_TEST_COUNT

VARIANTS = _frozen_route.VARIANTS
ENDPOINTS = ("LogD", "KSOL")
EXPECTED_LABEL_COUNTS = {"LogD": 62, "KSOL": 69}
LABEL_COLUMNS = {"LogD": "LogD", "KSOL": "KSOL_log10_uM"}
PREDICTION_COLUMNS = ("IHM_ID", "LogD_prediction", "KSOL_prediction")
LABEL_FILE_COLUMNS = ("IHM_ID", "LogD", "KSOL_log10_uM")
INHOUSE_TARGET_SCALE = {"LogD": "identity", "KSOL": "already_log10"}
RISK_MOLECULE_ID = "IHM0001917"
REVIEW_GATE_SCHEMA = "expansionrx_gpu.independent_review.v2"
DEVELOPMENT_FREEZE_SCHEMA = "expansionrx_gpu.development_freeze_manifest.v1"
TEST_CONSUMPTION_SCHEMA = "expansionrx_gpu.inhouse_test_consumption.v1"
REVIEW_GATE_BASENAME = _frozen_route.REVIEW_GATE_BASENAME
CONSUMPTION_MARKER_BASENAME = _frozen_route.CONSUMPTION_MARKER_BASENAME
LOCKED_INHOUSE_IDS_SHA256 = _frozen_route.LOCKED_INHOUSE_IDS_SHA256


class TestBoundaryError(RuntimeError):
    """Raised when the frozen, one-way test boundary is not satisfied."""

    __test__ = False


@dataclass(frozen=True)
class EvaluationResult:
    output_directory: Path
    metrics_path: Path
    predictions_path: Path
    consumption_marker: Path
    run_sha256: str


@dataclass(frozen=True)
class _EvaluationEvidence:
    frozen_route_output: Path
    frozen_route_content_hash: str
    frozen_route_success_sha256: str
    freeze_manifest_sha256: str
    freeze_manifest_file_sha256: str
    feature_snapshot_directory: Path
    feature_snapshot_sha256: str
    prediction_bytes: Mapping[str, bytes]
    prediction_sha256: Mapping[str, str]
    predictions: Mapping[str, pd.DataFrame]
    inhouse_ids_sha256: str


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return sha256(encoded).hexdigest()


def _read_json_record(path: str | Path, *, label: str) -> tuple[dict[str, Any], str]:
    source = Path(path)
    try:
        encoded = source.read_bytes()
        value = json.loads(encoded.decode("ascii"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TestBoundaryError(f"{label} is missing or invalid") from exc
    if not isinstance(value, dict):
        raise TestBoundaryError(f"{label} root must be a JSON object")
    return value, sha256(encoded).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _canonical_absolute_path(value: object, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise TestBoundaryError(f"{label} is absent")
    path = Path(value)
    if not path.is_absolute():
        raise TestBoundaryError(f"{label} must be an absolute path")
    canonical = path.resolve(strict=False)
    if path != canonical:
        raise TestBoundaryError(f"{label} must already be canonical")
    return canonical


def _strict_existing_directory(value: str | Path, *, label: str) -> Path:
    path = Path(value)
    if path.is_symlink() or not path.is_dir():
        raise TestBoundaryError(f"{label} is missing or is a symlink: {path}")
    canonical = path.resolve()
    current = path
    while True:
        if current.exists() and current.is_symlink():
            raise TestBoundaryError(f"{label} contains a symlink: {current}")
        if current.parent == current:
            break
        current = current.parent
    return canonical


def _canonical_new_output(value: str | Path) -> Path:
    path = Path(value)
    if path.name in {"", ".", ".."}:
        raise TestBoundaryError("Evaluation output path is too broad")
    if path.is_symlink():
        raise TestBoundaryError("Evaluation output must not be a symlink")
    parent = path.parent.resolve()
    _strict_existing_directory(parent, label="Evaluation output parent")
    return parent / path.name


def _fixed_sidecar(root: Path, basename: str) -> Path:
    path = root / basename
    if path.parent != root or path.name != basename:
        raise AssertionError("Invalid fixed frozen-route sidecar basename")
    return path


def _id_set_sha256(values: Sequence[object]) -> str:
    normalized = sorted(str(value) for value in values)
    if len(normalized) != len(set(normalized)):
        raise TestBoundaryError("Cannot hash a duplicate in-house ID set")
    try:
        encoded = "".join(f"{value}\n" for value in normalized).encode("ascii")
    except UnicodeEncodeError as exc:
        raise TestBoundaryError("In-house IDs must be ASCII") from exc
    return sha256(encoded).hexdigest()


def verify_freeze_manifest(path: str | Path) -> Mapping[str, Any]:
    """Compatibility wrapper around the full development-freeze verifier."""

    try:
        return _frozen_route.verify_development_freeze(path).manifest
    except (OSError, ValueError, _frozen_route.FrozenRouteError) as exc:
        raise TestBoundaryError("Development freeze verification failed") from exc


def verify_review_gate(
    path: str | Path, *, expected: Mapping[str, Any] | None = None
) -> Mapping[str, Any]:
    """Require one exact positive review of the already-verified evidence."""

    gate, _ = _read_json_record(path, label="Independent-review gate")
    if gate.get("schema") != REVIEW_GATE_SCHEMA:
        raise TestBoundaryError("Independent-review gate schema is invalid")
    if gate.get("decision") != "approved":
        raise TestBoundaryError("Independent review did not approve formal test access")
    if gate.get("fresh_nonforked_task") is not True:
        raise TestBoundaryError("Review must come from a fresh, non-forked task")
    if (
        not isinstance(gate.get("review_task_id"), str)
        or not gate["review_task_id"].strip()
    ):
        raise TestBoundaryError("Review gate lacks a task identifier")
    if gate["review_task_id"] != gate["review_task_id"].strip():
        raise TestBoundaryError("Review task identifier must be canonical")
    checks = gate.get("checks")
    required = {
        "code_tests",
        "server_smoke",
        "resource_contract",
        "data_boundary",
        "snapshot_integrity",
    }
    if not isinstance(checks, Mapping) or any(
        checks.get(item) is not True for item in required
    ):
        raise TestBoundaryError(
            "Independent review gate lacks one or more required checks"
        )
    if set(checks) != required:
        raise TestBoundaryError("Independent review gate check set is ambiguous")
    for field in (
        "freeze_manifest_sha256",
        "freeze_manifest_file_sha256",
        "frozen_route_content_hash",
        "frozen_route_success_sha256",
        "inhouse_ids_sha256",
        "feature_snapshot_sha256",
        "logd_missing_ids_sha256",
    ):
        if not _is_sha256(gate.get(field)):
            raise TestBoundaryError(f"Independent review gate lacks a valid {field}")
    if gate.get("target_scale") != INHOUSE_TARGET_SCALE:
        raise TestBoundaryError(
            f"Independent review gate must bind target_scale={INHOUSE_TARGET_SCALE}"
        )
    frozen_predictions = gate.get("prediction_sha256")
    if (
        not isinstance(frozen_predictions, Mapping)
        or set(frozen_predictions) != set(VARIANTS)
        or any(not _is_sha256(frozen_predictions[name]) for name in VARIANTS)
    ):
        raise TestBoundaryError(
            "Independent review gate must bind all four prediction SHA-256 values"
        )
    for field in (
        "frozen_route_output",
        "feature_snapshot_directory",
        "evaluation_output_directory",
        "canonical_consumption_marker",
    ):
        _canonical_absolute_path(gate.get(field), label=field)
    required_fields = {
        "schema",
        "decision",
        "fresh_nonforked_task",
        "review_task_id",
        "checks",
        "freeze_manifest_sha256",
        "freeze_manifest_file_sha256",
        "frozen_route_content_hash",
        "frozen_route_success_sha256",
        "frozen_route_output",
        "feature_snapshot_directory",
        "feature_snapshot_sha256",
        "prediction_sha256",
        "inhouse_ids_sha256",
        "target_scale",
        "logd_missing_ids_sha256",
        "evaluation_output_directory",
        "canonical_consumption_marker",
    }
    if set(gate) != required_fields:
        raise TestBoundaryError("Independent review gate fields are not exact")
    if expected is not None:
        mismatches = [
            field for field, value in expected.items() if gate.get(field) != value
        ]
        if mismatches:
            raise TestBoundaryError(
                "Independent review gate differs from verified evidence: "
                + ", ".join(sorted(mismatches))
            )
    return gate


def _reserve_consumption_marker(marker: Path, payload: Mapping[str, Any]) -> None:
    """Atomically reserve the canonical marker before any label content access."""

    marker.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(marker, flags, 0o600)
    except FileExistsError as exc:
        raise TestBoundaryError(
            f"In-house test was already consumed or reserved: {marker}"
        ) from exc
    try:
        with os.fdopen(descriptor, "w", encoding="ascii") as handle:
            json.dump(dict(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        # O_EXCL creation itself is the irreversible reservation.  A partial
        # marker is intentionally retained and still means "consumed".
        raise


def _load_prediction_bytes(encoded: bytes, variant: str) -> pd.DataFrame:
    try:
        frame = pd.read_csv(BytesIO(encoded), keep_default_na=False)
    except ValueError as exc:
        raise TestBoundaryError(f"{variant} prediction file is unreadable") from exc
    if tuple(frame.columns) != PREDICTION_COLUMNS:
        raise TestBoundaryError(
            f"{variant} prediction columns must be exactly: {list(PREDICTION_COLUMNS)}"
        )
    frame = frame.loc[:, list(PREDICTION_COLUMNS)].copy()
    frame["IHM_ID"] = frame["IHM_ID"].astype(str)
    if (
        len(frame) != INHOUSE_TEST_COUNT
        or frame["IHM_ID"].str.strip().eq("").any()
        or frame["IHM_ID"].duplicated().any()
    ):
        raise TestBoundaryError(
            f"{variant} must contain exactly {INHOUSE_TEST_COUNT} unique molecule IDs"
        )
    for column in ("LogD_prediction", "KSOL_prediction"):
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy()).all():
            raise TestBoundaryError(f"{variant} has non-finite {column} values")
        frame[column] = values
    return frame.set_index("IHM_ID").sort_index()


def _load_prediction_file(path: Path, variant: str) -> pd.DataFrame:
    """Compatibility helper for callers that do not need byte-level binding."""

    try:
        encoded = path.read_bytes()
    except OSError as exc:
        raise TestBoundaryError(f"{variant} prediction file is unreadable") from exc
    return _load_prediction_bytes(encoded, variant)


def _load_label_bytes(encoded: bytes, expected_ids: pd.Index) -> pd.DataFrame:
    try:
        frame = pd.read_csv(BytesIO(encoded), keep_default_na=False)
    except ValueError as exc:
        raise TestBoundaryError("In-house label file is unreadable") from exc
    if tuple(frame.columns) != LABEL_FILE_COLUMNS:
        raise TestBoundaryError(
            f"In-house label columns must be exactly: {list(LABEL_FILE_COLUMNS)}"
        )
    frame = frame.loc[:, list(LABEL_FILE_COLUMNS)].copy()
    frame["IHM_ID"] = frame["IHM_ID"].astype(str).str.strip()
    if (
        len(frame) != INHOUSE_TEST_COUNT
        or frame["IHM_ID"].eq("").any()
        or frame["IHM_ID"].duplicated().any()
    ):
        raise TestBoundaryError(
            "In-house labels must contain exactly 69 unique molecules"
        )
    frame = frame.set_index("IHM_ID").sort_index()
    if not frame.index.equals(expected_ids):
        raise TestBoundaryError("In-house label IDs differ from frozen prediction IDs")
    normalized = pd.DataFrame(index=frame.index)
    for endpoint, source_column in LABEL_COLUMNS.items():
        raw = frame[source_column]
        text = raw.astype(str).str.strip()
        present = text.ne("")
        numeric = pd.to_numeric(text.where(present), errors="coerce")
        if (present & numeric.isna()).any():
            raise TestBoundaryError(
                f"{source_column} contains a non-empty non-numeric label"
            )
        normalized[endpoint] = numeric.astype(float)
        labeled = int(normalized[endpoint].notna().sum())
        if labeled != EXPECTED_LABEL_COUNTS[endpoint]:
            raise TestBoundaryError(
                f"{endpoint} must have {EXPECTED_LABEL_COUNTS[endpoint]} labels, got {labeled}"
            )
        finite = normalized.loc[normalized[endpoint].notna(), endpoint].to_numpy(
            dtype=float
        )
        if not np.isfinite(finite).all():
            raise TestBoundaryError(f"{endpoint} labels contain non-finite values")
    return normalized


def _load_labels(path: Path, expected_ids: pd.Index) -> pd.DataFrame:
    """Compatibility helper; formal evaluation reads labels only after reserve."""

    try:
        encoded = path.read_bytes()
    except OSError as exc:
        raise TestBoundaryError("In-house label file is unreadable") from exc
    return _load_label_bytes(encoded, expected_ids)


def _point_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    spearman = stats.spearmanr(y_true, y_pred).statistic
    kendall = stats.kendalltau(y_true, y_pred).statistic
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "spearman": float(spearman),
        "kendall_tau": float(kendall),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _bootstrap_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    rng = np.random.default_rng(seed)
    names = tuple(_point_metrics(y_true, y_pred))
    draws = {name: [] for name in names}
    for _ in range(n_bootstrap):
        selected = rng.integers(0, len(y_true), size=len(y_true))
        values = _point_metrics(y_true[selected], y_pred[selected])
        for name, value in values.items():
            if math.isfinite(value):
                draws[name].append(value)
    intervals: dict[str, dict[str, float]] = {}
    for name, values in draws.items():
        if not values:
            intervals[name] = {"lower": math.nan, "upper": math.nan}
        else:
            lower, upper = np.quantile(values, [0.025, 0.975])
            intervals[name] = {"lower": float(lower), "upper": float(upper)}
    return intervals


def _metric_record(
    variant: str,
    endpoint: str,
    labels: pd.Series,
    predictions: pd.Series,
    *,
    sensitivity: str,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    mask = labels.notna()
    if sensitivity == f"exclude_{RISK_MOLECULE_ID}":
        mask &= labels.index != RISK_MOLECULE_ID
    y_true = labels.loc[mask].to_numpy(dtype=float)
    y_pred = predictions.loc[mask].to_numpy(dtype=float)
    point = _point_metrics(y_true, y_pred)
    return {
        "variant": variant,
        "endpoint": endpoint,
        "sensitivity": sensitivity,
        "n_labeled": int(len(y_true)),
        "point": point,
        "bootstrap_95pct": _bootstrap_metrics(
            y_true, y_pred, n_bootstrap=n_bootstrap, seed=seed
        ),
    }


def _verify_evaluation_evidence(
    *,
    frozen_route_output: str | Path,
    feature_snapshot_dir: str | Path,
    freeze_manifest_path: str | Path,
) -> _EvaluationEvidence:
    """Independently bind freeze, feature snapshot, route, IDs, and CSV bytes."""

    try:
        frozen = _frozen_route.verify_development_freeze(freeze_manifest_path)
        route = _frozen_route.verify_frozen_route_output(frozen_route_output)
    except (OSError, ValueError, _frozen_route.FrozenRouteError) as exc:
        raise TestBoundaryError(
            "Development freeze or frozen-route output verification failed"
        ) from exc

    route_root = _strict_existing_directory(
        route.output_dir, label="Frozen-route output"
    )
    if route_root != Path(frozen_route_output).resolve():
        raise TestBoundaryError("Frozen-route verifier returned a different output")
    try:
        snapshot = _inhouse_features.verify_inhouse_feature_snapshot(
            feature_snapshot_dir, verify_sources=False
        )
    except (OSError, ValueError) as exc:
        raise TestBoundaryError(
            "Feature-only in-house snapshot verification failed"
        ) from exc
    snapshot_root = _strict_existing_directory(
        snapshot.output_dir, label="Feature-only in-house snapshot"
    )

    plan, _ = _read_json_record(route_root / "plan.json", label="Frozen-route plan")
    success, success_file_sha256 = _read_json_record(
        route_root / "success.json", label="Frozen-route success marker"
    )
    try:
        freeze_file_sha256 = sha256(Path(frozen.path).read_bytes()).hexdigest()
    except OSError as exc:
        raise TestBoundaryError(
            "Development freeze manifest became unreadable"
        ) from exc
    if (
        plan.get("freeze_manifest_sha256") != frozen.manifest_sha256
        or plan.get("feature_snapshot_manifest_sha256") != snapshot.manifest_sha256
        or success.get("content_hash") != route.content_hash
    ):
        raise TestBoundaryError(
            "Frozen-route output does not bind the verified freeze and feature snapshot"
        )

    try:
        metadata = json.loads(
            (snapshot_root / "metadata.json").read_text(encoding="ascii")
        )
        snapshot_ids = _inhouse_features.validate_inhouse_ids(
            metadata.get("IHM_ID", ())
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise TestBoundaryError(
            "Feature-only snapshot lacks the locked canonical 69-ID metadata"
        ) from exc
    inhouse = plan.get("inhouse")
    route_ids = (
        tuple(inhouse.get("molecule_ids", ())) if isinstance(inhouse, Mapping) else ()
    )
    inhouse_ids_hash = _id_set_sha256(snapshot_ids)
    if (
        inhouse_ids_hash != LOCKED_INHOUSE_IDS_SHA256
        or not isinstance(inhouse, Mapping)
        or inhouse.get("molecule_ids_sha256") != LOCKED_INHOUSE_IDS_SHA256
        or route_ids != snapshot_ids
    ):
        raise TestBoundaryError(
            "Freeze route and feature snapshot differ from the locked 69-ID set"
        )

    frozen_prediction_hashes = success.get("prediction_sha256")
    if not isinstance(frozen_prediction_hashes, Mapping) or set(
        frozen_prediction_hashes
    ) != set(VARIANTS):
        raise TestBoundaryError(
            "Frozen-route success lacks the four canonical prediction hashes"
        )
    prediction_bytes: dict[str, bytes] = {}
    prediction_hashes: dict[str, str] = {}
    predictions: dict[str, pd.DataFrame] = {}
    for variant in VARIANTS:
        path = route_root / "predictions" / f"{variant}.csv"
        if path.is_symlink() or not path.is_file():
            raise TestBoundaryError(
                f"Canonical frozen-route prediction is missing: {variant}"
            )
        encoded = path.read_bytes()
        digest = sha256(encoded).hexdigest()
        if frozen_prediction_hashes.get(variant) != digest:
            raise TestBoundaryError(
                f"Canonical frozen-route prediction hash changed: {variant}"
            )
        prediction_bytes[variant] = encoded
        prediction_hashes[variant] = digest
        predictions[variant] = _load_prediction_bytes(encoded, variant)
    expected_ids = predictions[VARIANTS[0]].index
    if (
        any(not frame.index.equals(expected_ids) for frame in predictions.values())
        or _id_set_sha256(expected_ids) != LOCKED_INHOUSE_IDS_SHA256
    ):
        raise TestBoundaryError(
            "The four canonical predictions do not cover the locked common 69 IDs"
        )

    # Catch ordinary mutation races between the ledger check and byte capture.
    try:
        route_after = _frozen_route.verify_frozen_route_output(route_root)
        frozen_after = _frozen_route.verify_development_freeze(frozen.path)
    except (OSError, ValueError, _frozen_route.FrozenRouteError) as exc:
        raise TestBoundaryError(
            "Freeze or frozen-route output changed during evidence capture"
        ) from exc
    _, success_file_sha256_after = _read_json_record(
        route_root / "success.json", label="Frozen-route success marker"
    )
    if (
        route_after.content_hash != route.content_hash
        or frozen_after.manifest_sha256 != frozen.manifest_sha256
        or success_file_sha256_after != success_file_sha256
    ):
        raise TestBoundaryError(
            "Freeze or frozen-route output changed during evidence capture"
        )

    return _EvaluationEvidence(
        frozen_route_output=route_root,
        frozen_route_content_hash=route.content_hash,
        frozen_route_success_sha256=success_file_sha256,
        freeze_manifest_sha256=frozen.manifest_sha256,
        freeze_manifest_file_sha256=freeze_file_sha256,
        feature_snapshot_directory=snapshot_root,
        feature_snapshot_sha256=snapshot.manifest_sha256,
        prediction_bytes=prediction_bytes,
        prediction_sha256=prediction_hashes,
        predictions=predictions,
        inhouse_ids_sha256=inhouse_ids_hash,
    )


def evaluate_inhouse_once(
    *,
    frozen_route_output: str | Path,
    feature_snapshot_dir: str | Path,
    labels_path: str | Path,
    freeze_manifest_path: str | Path,
    output_directory: str | Path,
    review_gate_path: str | Path | None = None,
    consumption_marker: str | Path | None = None,
    prediction_paths: Mapping[str, str | Path] | None = None,
    n_bootstrap: int = 2_000,
    seed: int = 20_260_730,
) -> EvaluationResult:
    """Evaluate all 69×2×4 predictions once after independent approval.

    Existing output or consumption paths are never replaced.  This makes a
    second, test-driven development pass an explicit protocol violation rather
    than an easy command-line accident.
    """

    if n_bootstrap < 1:
        raise TestBoundaryError("n_bootstrap must be positive")
    if prediction_paths is not None:
        raise TestBoundaryError(
            "Arbitrary prediction_paths are forbidden; use frozen_route_output"
        )
    output = _canonical_new_output(output_directory)
    if output.exists():
        raise TestBoundaryError(f"Evaluation output already exists: {output}")
    evidence = _verify_evaluation_evidence(
        frozen_route_output=frozen_route_output,
        feature_snapshot_dir=feature_snapshot_dir,
        freeze_manifest_path=freeze_manifest_path,
    )

    canonical_gate = _fixed_sidecar(evidence.frozen_route_output, REVIEW_GATE_BASENAME)
    if canonical_gate.is_symlink():
        raise TestBoundaryError("Fixed frozen-route review gate must not be a symlink")
    if review_gate_path is not None:
        requested_gate = _canonical_absolute_path(
            str(review_gate_path), label="review_gate_path"
        )
        if requested_gate != canonical_gate:
            raise TestBoundaryError(
                "review_gate_path must be the fixed frozen-route review gate"
            )
    gate_record, review_gate_file_hash = _read_json_record(
        canonical_gate, label="Independent-review gate"
    )
    marker = _fixed_sidecar(evidence.frozen_route_output, CONSUMPTION_MARKER_BASENAME)
    if consumption_marker is not None:
        requested_marker = _canonical_absolute_path(
            str(consumption_marker), label="consumption_marker"
        )
        if requested_marker != marker:
            raise TestBoundaryError(
                "consumption_marker must be the fixed frozen-route marker"
            )
    expected_gate = {
        "freeze_manifest_sha256": evidence.freeze_manifest_sha256,
        "freeze_manifest_file_sha256": evidence.freeze_manifest_file_sha256,
        "frozen_route_content_hash": evidence.frozen_route_content_hash,
        "frozen_route_success_sha256": evidence.frozen_route_success_sha256,
        "frozen_route_output": str(evidence.frozen_route_output),
        "feature_snapshot_directory": str(evidence.feature_snapshot_directory),
        "feature_snapshot_sha256": evidence.feature_snapshot_sha256,
        "prediction_sha256": dict(evidence.prediction_sha256),
        "inhouse_ids_sha256": LOCKED_INHOUSE_IDS_SHA256,
        "target_scale": INHOUSE_TARGET_SCALE,
        "evaluation_output_directory": str(output),
        "canonical_consumption_marker": str(marker),
    }
    gate = verify_review_gate(canonical_gate, expected=expected_gate)
    gate_after, review_gate_file_hash_after = _read_json_record(
        canonical_gate, label="Independent-review gate"
    )
    if (
        gate_after != gate_record
        or gate_record != gate
        or review_gate_file_hash_after != review_gate_file_hash
    ):
        raise TestBoundaryError("Independent-review gate changed during verification")

    predictions = dict(evidence.predictions)
    expected_ids = predictions[VARIANTS[0]].index

    reservation = {
        "schema": TEST_CONSUMPTION_SCHEMA,
        "state": "reserved",
        "canonical_consumption_marker": str(marker),
        "evaluation_output_directory": str(output),
        "freeze_manifest_sha256": evidence.freeze_manifest_sha256,
        "freeze_manifest_file_sha256": evidence.freeze_manifest_file_sha256,
        "frozen_route_content_hash": evidence.frozen_route_content_hash,
        "frozen_route_success_sha256": evidence.frozen_route_success_sha256,
        "prediction_sha256": dict(evidence.prediction_sha256),
        "inhouse_ids_sha256": evidence.inhouse_ids_sha256,
        "feature_snapshot_sha256": evidence.feature_snapshot_sha256,
        "target_scale": INHOUSE_TARGET_SCALE,
        "logd_missing_ids_sha256": gate["logd_missing_ids_sha256"],
        "review_task_id": gate["review_task_id"],
        "review_gate_sha256": review_gate_file_hash,
    }
    _reserve_consumption_marker(marker, reservation)

    # The canonical O_EXCL marker now exists.  This is the sole point after
    # which the formal label file may be parsed or hashed.
    labels_file = Path(labels_path)
    try:
        label_bytes = labels_file.read_bytes()
    except OSError as exc:
        raise TestBoundaryError("In-house label file is unreadable") from exc
    labels = _load_label_bytes(label_bytes, expected_ids)
    label_hash = sha256(label_bytes).hexdigest()
    logd_missing_ids_hash = _id_set_sha256(labels.index[labels["LogD"].isna()])
    if gate.get("logd_missing_ids_sha256") != logd_missing_ids_hash:
        raise TestBoundaryError(
            "LogD missing-ID set differs from the independent review"
        )
    run_contract = {
        "schema": TEST_CONSUMPTION_SCHEMA,
        "state": "completed",
        "canonical_consumption_marker": str(marker),
        "evaluation_output_directory": str(output),
        "freeze_manifest_sha256": evidence.freeze_manifest_sha256,
        "freeze_manifest_file_sha256": evidence.freeze_manifest_file_sha256,
        "frozen_route_content_hash": evidence.frozen_route_content_hash,
        "frozen_route_success_sha256": evidence.frozen_route_success_sha256,
        "prediction_sha256": dict(evidence.prediction_sha256),
        "inhouse_ids_sha256": evidence.inhouse_ids_sha256,
        "feature_snapshot_sha256": evidence.feature_snapshot_sha256,
        "target_scale": INHOUSE_TARGET_SCALE,
        "logd_missing_ids_sha256": logd_missing_ids_hash,
        "labels_sha256": label_hash,
        "review_task_id": gate["review_task_id"],
        "review_gate_sha256": review_gate_file_hash,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }
    run_hash = _canonical_sha256(run_contract)

    long_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for variant_index, variant in enumerate(VARIANTS):
        frame = predictions[variant]
        for molecule_id in expected_ids:
            for endpoint in ENDPOINTS:
                label = labels.at[molecule_id, endpoint]
                long_rows.append(
                    {
                        "IHM_ID": molecule_id,
                        "variant": variant,
                        "endpoint": endpoint,
                        "prediction": float(
                            frame.at[molecule_id, f"{endpoint}_prediction"]
                        ),
                        "label": None if pd.isna(label) else float(label),
                        "is_labeled": bool(not pd.isna(label)),
                        "risk_flag": molecule_id == RISK_MOLECULE_ID,
                    }
                )
        for endpoint_index, endpoint in enumerate(ENDPOINTS):
            endpoint_seed = seed + 100 * variant_index + endpoint_index
            metric_rows.append(
                _metric_record(
                    variant,
                    endpoint,
                    labels[endpoint],
                    frame[f"{endpoint}_prediction"],
                    sensitivity="primary_all_69",
                    n_bootstrap=n_bootstrap,
                    seed=endpoint_seed,
                )
            )
            metric_rows.append(
                _metric_record(
                    variant,
                    endpoint,
                    labels[endpoint],
                    frame[f"{endpoint}_prediction"],
                    sensitivity=f"exclude_{RISK_MOLECULE_ID}",
                    n_bootstrap=n_bootstrap,
                    seed=endpoint_seed + 10_000,
                )
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.", dir=str(output.parent))
    )
    try:
        predictions_out = temporary / "inhouse_predictions_long.csv"
        metrics_out = temporary / "inhouse_metrics.json"
        completion_out = temporary / "consumption_completion.json"
        pd.DataFrame(long_rows).to_csv(predictions_out, index=False)
        metrics_out.write_text(
            json.dumps(
                {
                    "schema": "expansionrx_gpu.inhouse_metrics.v1",
                    "run_sha256": run_hash,
                    "prediction_rows": len(long_rows),
                    "expected_prediction_rows": 69 * 2 * 4,
                    "label_counts": EXPECTED_LABEL_COUNTS,
                    "metrics": metric_rows,
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n",
            encoding="ascii",
        )
        completion_out.write_text(
            json.dumps(
                {
                    **run_contract,
                    "run_sha256": run_hash,
                    "output_directory": str(output.resolve(strict=False)),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="ascii",
        )
        if len(long_rows) != 69 * 2 * 4:
            raise TestBoundaryError("Prediction coverage is not 69×2×4")
        os.replace(temporary, output)
    except BaseException:
        if temporary.exists():
            for child in temporary.iterdir():
                child.unlink()
            temporary.rmdir()
        raise

    return EvaluationResult(
        output_directory=output,
        metrics_path=output / "inhouse_metrics.json",
        predictions_path=output / "inhouse_predictions_long.csv",
        consumption_marker=marker,
        run_sha256=run_hash,
    )
