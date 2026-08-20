"""Read-only status aggregation and unsent notification payloads.

The functions here never launch or kill training, advance a stage, mutate a
remote system, or send mail.  They only read worker JSON records and produce a
plain payload that an explicitly authorized mail operation could consume.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

from .runtime import GPUWorker, STATIC_WORKERS, canonical_task_hash


def _parse_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _read_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, None
    except (OSError, json.JSONDecodeError) as exc:
        return None, f"invalid JSON: {exc.__class__.__name__}"
    return (parsed, None) if isinstance(parsed, dict) else (None, "JSON root is not an object")


def _worker_status(root: Path, worker: GPUWorker, expected_hash: str | None, now: datetime, heartbeat_timeout_seconds: int) -> dict[str, Any]:
    completion, completion_error = _read_json(root / f"worker_{worker.worker_id}.complete.json")
    heartbeat, heartbeat_error = _read_json(root / f"worker_{worker.worker_id}.heartbeat.json")
    error = completion_error or heartbeat_error
    base = {"worker_id": worker.worker_id, "gpu_id": worker.gpu_id, "cpu_cores": worker.cpu_cores}
    if error:
        return {**base, "state": "invalid", "detail": error}
    candidates = [record for record in (completion, heartbeat) if record is not None]
    if expected_hash is not None:
        matching = [
            record for record in candidates
            if record.get("task_hash") == expected_hash
        ]
        if matching:
            candidates = matching
    record = max(
        candidates,
        key=lambda item: _parse_timestamp(item.get("timestamp_utc"))
        or datetime.min.replace(tzinfo=timezone.utc),
        default=None,
    )
    if record is None:
        return {**base, "state": "missing"}
    if record.get("worker_id") != worker.worker_id or record.get("gpu_id") != worker.gpu_id:
        return {**base, "state": "invalid", "detail": "worker/GPU identity mismatch"}
    if expected_hash is not None and record.get("task_hash") != expected_hash:
        return {**base, "state": "hash_mismatch", "task_hash": record.get("task_hash")}
    status = record.get("status")
    if status in {"succeeded", "failed"}:
        return {**base, "state": status, "timestamp_utc": record.get("timestamp_utc")}
    if status != "running":
        return {**base, "state": "invalid", "detail": f"unknown status: {status!r}"}
    recorded_at = _parse_timestamp(record.get("timestamp_utc"))
    if recorded_at is None:
        return {**base, "state": "invalid", "detail": "invalid heartbeat timestamp"}
    if (now - recorded_at).total_seconds() > heartbeat_timeout_seconds:
        return {**base, "state": "stale", "timestamp_utc": record.get("timestamp_utc")}
    return {**base, "state": "running", "timestamp_utc": record.get("timestamp_utc")}


def aggregate_status(status_directory: str | Path, task: Mapping[str, Any] | None = None, *, now: datetime | None = None, heartbeat_timeout_seconds: int = 900) -> dict[str, Any]:
    """Read and summarize all static worker records without changing any file."""

    if heartbeat_timeout_seconds < 1:
        raise ValueError("heartbeat_timeout_seconds must be positive")
    observed_at = now or datetime.now(timezone.utc)
    if observed_at.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    expected_hash = canonical_task_hash(task) if task is not None else None
    workers = [_worker_status(Path(status_directory), worker, expected_hash, observed_at, heartbeat_timeout_seconds) for worker in STATIC_WORKERS]
    counts: dict[str, int] = {}
    for worker in workers:
        counts[worker["state"]] = counts.get(worker["state"], 0) + 1
    terminal = counts.get("succeeded", 0) + counts.get("failed", 0) == len(STATIC_WORKERS)
    if terminal:
        overall = "complete_with_failures" if counts.get("failed", 0) else "complete"
    elif any(state in counts for state in ("failed", "stale", "invalid", "hash_mismatch")):
        overall = "attention"
    elif counts.get("missing", 0) == len(STATIC_WORKERS):
        overall = "not_started"
    else:
        overall = "running"
    return {
        "schema_version": 1,
        "observed_at_utc": observed_at.isoformat().replace("+00:00", "Z"),
        "task_hash": expected_hash,
        "overall_state": overall,
        "counts": counts,
        "workers": workers,
    }


def pass2_read_only_status(status_directory: str | Path, task: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    """Return Pass2 status through the same strictly read-only aggregation path."""

    return aggregate_status(status_directory, task, **kwargs)


def build_mail_request_payload(
    summary: Mapping[str, Any],
    *,
    recipient: str,
    subject_prefix: str = "ExpansionRx GPU training",
) -> dict[str, Any]:
    """Build an unsent mail request; delivery remains an explicit separate action."""

    if not recipient or "@" not in recipient:
        raise ValueError("recipient must be a non-empty email address")
    state = str(summary.get("overall_state", "unknown"))
    counts = summary.get("counts", {})
    if not isinstance(counts, Mapping):
        raise ValueError("summary counts must be a mapping")
    compact_counts = ", ".join(f"{key}={value}" for key, value in sorted(counts.items())) or "no worker records"
    return {
        "send": False,
        "recipient": recipient,
        "subject": f"{subject_prefix}: {state}",
        "body": f"overall_state={state}\n{compact_counts}\nobserved_at_utc={summary.get('observed_at_utc', 'unknown')}",
        "summary": dict(summary),
    }
