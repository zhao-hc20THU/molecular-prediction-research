"""Static, auditable, manually invoked GPU runtime contracts.

Nothing in this module connects to a server.  ``manual_launch_worker`` can
start a *local* process only when an operator explicitly calls it (or invokes
``python -m expansionrx_gpu.runtime manual-launch``).  There is no queue, DDP,
automatic next stage, retry loop, cancellation, or mail transport.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4


GPU_IDS = (0, 1, 2, 3)
CPU_CORES_PER_WORKER = 2
TOTAL_CPU_CORES = len(GPU_IDS) * CPU_CORES_PER_WORKER
CHEMPROP_NUM_WORKERS = 0
THREAD_LIMIT_ENVIRONMENT = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
}

# ``--query-compute-apps`` reports GPU UUID rather than index on supported
# NVIDIA releases.  The manual launcher joins these two documented CSV queries
# into the strict ``index,pid`` records consumed by ``parse_busy_gpu_ids``.
NVIDIA_SMI_GPU_UUID_QUERY = (
    "nvidia-smi",
    "--query-gpu=index,uuid",
    "--format=csv,noheader,nounits",
)
NVIDIA_SMI_COMPUTE_APP_QUERY = (
    "nvidia-smi",
    "--query-compute-apps=gpu_uuid,pid",
    "--format=csv,noheader,nounits",
)
NVIDIA_SMI_INDEX_PID_FORMAT = "index,pid (CSV, no header, one compute process per line)"


class RuntimeContractError(ValueError):
    """Raised when a request would violate the fixed-worker safety contract."""


RESERVATION_SCHEMA_VERSION = 3


def _attempt_directory(status_directory: str | Path, worker: GPUWorker) -> Path:
    return Path(status_directory) / "attempts" / f"worker_{worker.worker_id}"


def _active_reservation_path(status_directory: str | Path, worker: GPUWorker) -> Path:
    """The one write-once lock that represents a currently reserved worker."""

    return Path(status_directory) / f"worker_{worker.worker_id}.reservation.json"


def _task_reservation_path(
    status_directory: str | Path, execution_resource_key: str
) -> Path:
    """The cross-worker O_EXCL lock for one canonical write resource."""

    return (
        Path(status_directory)
        / "task_reservations"
        / f"{execution_resource_key}.reservation.json"
    )


def _write_exclusive_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Create an immutable JSON record, failing if another writer won first."""

    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError as exc:
        raise RuntimeContractError(f"existing immutable runtime record: {path.name}") from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        # No half-written reservation may be treated as a valid lock.
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        raise
    return path


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return dict(value) if isinstance(value, Mapping) else None


def _launch_provenance(
    launch: WorkerLaunch,
    *,
    cwd: str | Path | None,
    resume: bool,
    attempt_id: str,
    execution_binding: Mapping[str, Any],
) -> dict[str, Any]:
    effective_cwd = Path(cwd if cwd is not None else os.getcwd()).resolve()
    return {
        "schema_version": RESERVATION_SCHEMA_VERSION,
        "record_type": "launch_reservation",
        "attempt_id": attempt_id,
        "worker_id": launch.worker.worker_id,
        "gpu_id": launch.worker.gpu_id,
        "cpu_cores": launch.worker.cpu_cores,
        "task_hash": launch.task_hash,
        "execution": dict(execution_binding["execution"]),
        "execution_resource": dict(execution_binding["execution_resource"]),
        "execution_resource_key": execution_binding["execution_resource_key"],
        "argv": list(launch.command),
        "cwd": str(effective_cwd),
        "model_kind": launch.model_kind,
        "resume": resume,
        "reserved_at_utc": _timestamp(),
    }


def _matching_launch_provenance(
    record: Mapping[str, Any],
    launch: WorkerLaunch,
    *,
    cwd: str | Path | None,
) -> bool:
    expected_cwd = str(Path(cwd if cwd is not None else os.getcwd()).resolve())
    return (
        record.get("task_hash") == launch.task_hash
        and record.get("worker_id") == launch.worker.worker_id
        and record.get("gpu_id") == launch.worker.gpu_id
        and record.get("argv") == list(launch.command)
        and record.get("cwd") == expected_cwd
        and record.get("model_kind") == launch.model_kind
    )


def _task_matches_reservation_binding(
    task: Mapping[str, Any], reservation: Mapping[str, Any]
) -> bool:
    """Verify a status writer cannot detach from the reserved execution."""

    return (
        task.get("execution") == reservation.get("execution")
        and task.get("execution_resource") == reservation.get("execution_resource")
        and task.get("execution_resource_key")
        == reservation.get("execution_resource_key")
    )


def _launch_execution_binding(
    launch: WorkerLaunch,
    task: Mapping[str, Any],
    status_directory: str | Path,
    *,
    cwd: str | Path | None,
) -> dict[str, Any]:
    """Bind a manual wrapper launch to the exact task file and inner command."""

    command = launch.command
    expected_prefix = ("taskset", "--cpu-list", ",".join(map(str, launch.cpu_set)))
    if command[:3] != expected_prefix:
        raise RuntimeContractError("manual launch command lacks the fixed taskset wrapper")
    inner = command[3:]
    if len(inner) < 11 or Path(inner[0]).resolve() != Path(sys.executable).resolve():
        raise RuntimeContractError("manual launch must use the audited worker wrapper")
    expected_prefix = (
        "-m",
        "expansionrx_gpu.worker",
        "--worker",
        str(launch.worker.worker_id),
        "--task-file",
    )
    if tuple(inner[1:6]) != expected_prefix:
        raise RuntimeContractError("manual launch must use the audited worker wrapper")
    task_file = inner[6]
    expected_middle = ("--status-directory", str(status_directory), "--")
    if tuple(inner[7:10]) != expected_middle:
        raise RuntimeContractError("manual launch status directory differs from worker wrapper")
    try:
        file_task = _read_task_file(task_file)
    except RuntimeContractError as exc:
        raise RuntimeContractError("manual launch cannot verify worker task JSON") from exc
    if canonical_task_hash(file_task) != canonical_task_hash(task):
        raise RuntimeContractError("manual launch task differs from worker task JSON")
    from .worker import validate_task_execution

    try:
        return validate_task_execution(task, inner[10:], cwd=cwd)
    except ValueError as exc:
        raise RuntimeContractError(
            f"manual launch task JSON is not bound to worker command: {exc}"
        ) from exc


@dataclass(frozen=True)
class GPUWorker:
    worker_id: int
    gpu_id: int
    cpu_cores: int = CPU_CORES_PER_WORKER


@dataclass(frozen=True)
class WorkerLaunch:
    """A process description; creating it never starts the process."""

    worker: GPUWorker
    model_kind: str
    command: tuple[str, ...]
    environment: Mapping[str, str]
    cpu_set: tuple[int, int]
    task_hash: str


STATIC_WORKERS = tuple(GPUWorker(worker_id=gpu_id, gpu_id=gpu_id) for gpu_id in GPU_IDS)


def static_workers() -> tuple[GPUWorker, ...]:
    return STATIC_WORKERS


def validate_static_workers(workers: Sequence[GPUWorker] = STATIC_WORKERS) -> None:
    if len(workers) != 4:
        raise RuntimeContractError("exactly four static GPU workers are required")
    if tuple(worker.worker_id for worker in workers) != GPU_IDS:
        raise RuntimeContractError("worker IDs must be ordered 0, 1, 2, 3")
    if tuple(worker.gpu_id for worker in workers) != GPU_IDS:
        raise RuntimeContractError("CUDA devices must be statically bound to 0, 1, 2, 3")
    if any(worker.cpu_cores != CPU_CORES_PER_WORKER for worker in workers):
        raise RuntimeContractError("each worker must be assigned exactly two CPU cores")
    if sum(worker.cpu_cores for worker in workers) != TOTAL_CPU_CORES:
        raise RuntimeContractError("the worker contract must consume exactly eight CPU cores")


def worker_cpu_set(worker: GPUWorker) -> tuple[int, int]:
    """Return a non-overlapping two-core CPU set: 0-1, 2-3, 4-5, or 6-7."""

    if worker not in STATIC_WORKERS:
        raise RuntimeContractError("worker is not part of the static GPU contract")
    start = worker.worker_id * CPU_CORES_PER_WORKER
    return (start, start + 1)


def taskset_command(worker: GPUWorker, command: Sequence[str]) -> tuple[str, ...]:
    """Prefix a command with the worker's exact two-core Linux affinity."""

    if not command:
        raise RuntimeContractError("an executable command is required")
    cpu_list = ",".join(str(core) for core in worker_cpu_set(worker))
    return ("taskset", "--cpu-list", cpu_list, *(str(part) for part in command))


def worker_environment(worker: GPUWorker) -> dict[str, str]:
    validate_static_workers()
    if worker not in STATIC_WORKERS:
        raise RuntimeContractError("worker is not part of the static GPU contract")
    return {"CUDA_VISIBLE_DEVICES": str(worker.gpu_id), **THREAD_LIMIT_ENVIRONMENT}


def canonical_task_hash(task: Mapping[str, Any]) -> str:
    try:
        canonical = json.dumps(task, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except (TypeError, ValueError) as exc:
        raise RuntimeContractError("task must be JSON serializable") from exc
    return sha256(canonical.encode("utf-8")).hexdigest()


task_hash = canonical_task_hash


def _base_launch(worker: GPUWorker, command: Sequence[str], task: Mapping[str, Any], model_kind: str) -> WorkerLaunch:
    if not command:
        raise RuntimeContractError("an executable command is required")
    return WorkerLaunch(
        worker=worker,
        model_kind=model_kind,
        command=taskset_command(worker, command),
        environment=worker_environment(worker),
        cpu_set=worker_cpu_set(worker),
        task_hash=canonical_task_hash(task),
    )


def build_xgboost_worker_launch(worker: GPUWorker, command: Sequence[str], task: Mapping[str, Any]) -> WorkerLaunch:
    """Build a generic XGBoost process without altering its worker arguments."""

    return _base_launch(worker, command, task, "xgboost")


def build_chemprop_worker_launch(worker: GPUWorker, command: Sequence[str], task: Mapping[str, Any]) -> WorkerLaunch:
    """Build a Chemprop process and require its DataLoader worker count to be zero."""

    command_tuple = tuple(str(part) for part in command)
    for index, part in enumerate(command_tuple):
        if part == "--num-workers":
            if index + 1 >= len(command_tuple) or command_tuple[index + 1] != "0":
                raise RuntimeContractError("Chemprop num_workers must be 0")
        elif part.startswith("--num-workers=") and part != "--num-workers=0":
            raise RuntimeContractError("Chemprop num_workers must be 0")
    if "--num-workers" not in command_tuple and "--num-workers=0" not in command_tuple:
        command_tuple += ("--num-workers", "0")
    launch = _base_launch(worker, command_tuple, task, "chemprop")
    return WorkerLaunch(
        worker=launch.worker,
        model_kind=launch.model_kind,
        command=launch.command,
        environment={**launch.environment, "CHEMPROP_NUM_WORKERS": str(CHEMPROP_NUM_WORKERS)},
        cpu_set=launch.cpu_set,
        task_hash=launch.task_hash,
    )


# Compatibility alias for the first implementation.  New callers must choose
# an explicit model family so XGBoost never receives a Chemprop-only argument.
build_worker_launch = build_chemprop_worker_launch


def parse_busy_gpu_ids(index_pid_output: str) -> set[int]:
    """Parse strict ``index,pid`` CSV from a documented NVIDIA-SMI join.

    Empty output is the sole idle representation.  Any non-empty malformed
    output is rejected rather than interpreted as idle, so a changed NVIDIA-SMI
    format cannot accidentally launch onto an occupied GPU.
    """

    if not index_pid_output.strip():
        return set()
    busy: set[int] = set()
    for line_number, raw_line in enumerate(index_pid_output.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            raise RuntimeContractError(f"unparseable nvidia-smi index,pid output at line {line_number}")
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 2 or not fields[0].isdigit() or not fields[1].isdigit() or int(fields[1]) <= 0:
            raise RuntimeContractError(f"unparseable nvidia-smi index,pid output at line {line_number}: {raw_line!r}")
        busy.add(int(fields[0]))
    return busy


def parse_gpu_process_records(index_pid_output: str) -> tuple[tuple[int, int], ...]:
    """Return strict ``(gpu_index, pid)`` records without discarding identity."""

    if not index_pid_output.strip():
        return ()
    records: list[tuple[int, int]] = []
    for line_number, raw_line in enumerate(index_pid_output.splitlines(), start=1):
        fields = [field.strip() for field in raw_line.split(",")]
        if (
            len(fields) != 2
            or not fields[0].isdigit()
            or not fields[1].isdigit()
            or int(fields[1]) <= 0
        ):
            raise RuntimeContractError(
                f"unparseable nvidia-smi index,pid output at line {line_number}: "
                f"{raw_line!r}"
            )
        records.append((int(fields[0]), int(fields[1])))
    return tuple(records)


def reject_busy_gpus(busy_gpu_ids: Iterable[int], workers: Sequence[GPUWorker] = STATIC_WORKERS) -> None:
    validate_static_workers(workers)
    busy = set(busy_gpu_ids).intersection(worker.gpu_id for worker in workers)
    if busy:
        listed = ", ".join(str(gpu_id) for gpu_id in sorted(busy))
        raise RuntimeContractError(f"GPU busy; refusing launch on device(s): {listed}")


def known_running_worker_pids(status_directory: str | Path) -> dict[int, frozenset[int]]:
    """Read wrapper and GPU-child PIDs for each already-started static sibling.

    ``manual_launch_worker`` first records the PID of the worker wrapper.  Once
    that wrapper has spawned the actual training command, ``worker.py`` also
    records ``child_pid``.  NVIDIA-SMI normally reports the child, so later
    static workers must recognize either identity while still rejecting every
    unrecorded process.
    """

    root = Path(status_directory)
    known: dict[int, frozenset[int]] = {}
    for worker in STATIC_WORKERS:
        path = root / f"worker_{worker.worker_id}.heartbeat.json"
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            continue
        if (
            isinstance(record, Mapping)
            and record.get("status") == "running"
            and record.get("worker_id") == worker.worker_id
            and record.get("gpu_id") == worker.gpu_id
            and isinstance(record.get("pid"), int)
            and record["pid"] > 0
        ):
            pids = {int(record["pid"])}
            child_pid = record.get("child_pid")
            if isinstance(child_pid, int) and child_pid > 0:
                pids.add(child_pid)
            known[worker.gpu_id] = frozenset(pids)
    return known


def reject_unmanaged_gpu_processes(
    index_pid_output: str,
    *,
    target_worker: GPUWorker,
    status_directory: str | Path,
) -> None:
    """Allow known static siblings but reject a busy target or foreign PID.

    The first launch therefore still requires all four GPUs to be idle.  Later
    launches in the same manually initiated batch may coexist only with PIDs
    that are already recorded as running static workers in the same status
    directory.
    """

    records = parse_gpu_process_records(index_pid_output)
    if any(gpu_id == target_worker.gpu_id for gpu_id, _ in records):
        raise RuntimeContractError(
            f"GPU busy; refusing launch on device: {target_worker.gpu_id}"
        )
    known = known_running_worker_pids(status_directory)
    unmanaged = [
        (gpu_id, pid)
        for gpu_id, pid in records
        if gpu_id not in known or pid not in known[gpu_id]
    ]
    if unmanaged:
        raise RuntimeContractError(
            f"unmanaged GPU process detected; refusing launch: {unmanaged}"
        )


def assert_four_gpus_available(index_output: str) -> None:
    """Require a strict NVIDIA-SMI GPU-index query containing devices 0--3."""

    if not index_output.strip():
        raise RuntimeContractError("nvidia-smi returned no GPU indices")
    try:
        indices = {int(line.strip()) for line in index_output.splitlines() if line.strip()}
    except ValueError as exc:
        raise RuntimeContractError("unparseable nvidia-smi GPU index output") from exc
    if not set(GPU_IDS).issubset(indices):
        raise RuntimeContractError("four required GPUs 0, 1, 2, 3 are not all available")


def normalize_nvidia_smi_index_pid(gpu_index_uuid_output: str, compute_app_uuid_pid_output: str) -> str:
    """Join NVIDIA's UUID CSV queries into strict ``index,pid`` CSV records."""

    uuid_to_index: dict[str, int] = {}
    for line_number, raw_line in enumerate(gpu_index_uuid_output.splitlines(), start=1):
        fields = [field.strip() for field in raw_line.split(",")]
        if len(fields) != 2 or not fields[0].isdigit() or not fields[1]:
            raise RuntimeContractError(f"unparseable nvidia-smi index,uuid output at line {line_number}")
        uuid_to_index[fields[1]] = int(fields[0])
    if not uuid_to_index:
        raise RuntimeContractError("nvidia-smi returned no index,uuid records")
    if not compute_app_uuid_pid_output.strip():
        return ""
    records: list[str] = []
    for line_number, raw_line in enumerate(compute_app_uuid_pid_output.splitlines(), start=1):
        fields = [field.strip() for field in raw_line.split(",")]
        if len(fields) != 2 or not fields[1].isdigit() or int(fields[1]) <= 0 or fields[0] not in uuid_to_index:
            raise RuntimeContractError(f"unparseable nvidia-smi gpu_uuid,pid output at line {line_number}")
        records.append(f"{uuid_to_index[fields[0]]},{int(fields[1])}")
    return "\n".join(records)


def atomic_write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8")
    with NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def _timestamp(timestamp: str | None = None) -> str:
    return timestamp or datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _status_payload(worker: GPUWorker, task: Mapping[str, Any], status: str, timestamp: str | None, **extra: Any) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "worker_id": worker.worker_id,
        "gpu_id": worker.gpu_id,
        "cpu_cores": worker.cpu_cores,
        "task_hash": canonical_task_hash(task),
        "status": status,
        "timestamp_utc": _timestamp(timestamp),
        **extra,
    }


def _active_reservation(status_directory: str | Path, worker: GPUWorker) -> dict[str, Any] | None:
    return _read_json_object(_active_reservation_path(status_directory, worker))


def _attempt_is_terminal(status_directory: str | Path, worker: GPUWorker, attempt_id: object) -> bool:
    if not isinstance(attempt_id, str) or not attempt_id:
        return False
    return (_attempt_directory(status_directory, worker) / f"{attempt_id}.complete.json").is_file()


def write_heartbeat(status_directory: str | Path, worker: GPUWorker, task: Mapping[str, Any], *, timestamp: str | None = None, **extra: Any) -> Path:
    if worker not in STATIC_WORKERS:
        raise RuntimeContractError("heartbeat worker is outside the static contract")
    reservation = _active_reservation(status_directory, worker)
    if reservation is not None:
        if (
            reservation.get("task_hash") != canonical_task_hash(task)
            or reservation.get("worker_id") != worker.worker_id
            or reservation.get("gpu_id") != worker.gpu_id
            or not _task_matches_reservation_binding(task, reservation)
        ):
            raise RuntimeContractError("active reservation belongs to another task, execution, or worker")
        # The wrapper rewrites its heartbeat once it has a child PID.  Carry the
        # immutable identity forward so it cannot become detached from the
        # launch reservation while preserving its wrapper/child distinction.
        extra = {
            **extra,
            "attempt_id": reservation["attempt_id"],
            "reservation_path": str(_active_reservation_path(status_directory, worker)),
            "execution_resource_key": reservation["execution_resource_key"],
        }
    return atomic_write_json(
        Path(status_directory) / f"worker_{worker.worker_id}.heartbeat.json",
        _status_payload(worker, task, "running", timestamp, **extra),
    )


def write_completion(status_directory: str | Path, worker: GPUWorker, task: Mapping[str, Any], outcome: str, *, timestamp: str | None = None, **extra: Any) -> Path:
    if outcome not in {"succeeded", "failed"}:
        raise RuntimeContractError("completion outcome must be 'succeeded' or 'failed'")
    if worker not in STATIC_WORKERS:
        raise RuntimeContractError("completion worker is outside the static contract")
    root = Path(status_directory)
    reservation = _active_reservation(root, worker)
    if reservation is not None and (
        reservation.get("task_hash") != canonical_task_hash(task)
        or reservation.get("worker_id") != worker.worker_id
        or reservation.get("gpu_id") != worker.gpu_id
        or not _task_matches_reservation_binding(task, reservation)
    ):
        raise RuntimeContractError("active reservation belongs to another task, execution, or worker")
    attempt_id = (
        reservation.get("attempt_id")
        if reservation is not None
        else extra.get("attempt_id", f"legacy-{uuid4().hex}")
    )
    if not isinstance(attempt_id, str) or not attempt_id:
        raise RuntimeContractError("completion attempt ID is invalid")
    protected_completion_keys = {
        "attempt_id",
        "execution",
        "execution_resource",
        "execution_resource_key",
    }
    completion_extra = {
        key: value for key, value in extra.items() if key not in protected_completion_keys
    }
    if reservation is not None:
        completion_extra["execution_resource_key"] = reservation[
            "execution_resource_key"
        ]
    payload = _status_payload(worker, task, outcome, timestamp, attempt_id=attempt_id, **completion_extra)
    if reservation is not None:
        payload = {**reservation, **payload, "record_type": "attempt_completion"}
        task_lock = _task_reservation_path(
            root, str(reservation["execution_resource_key"])
        )
        task_reservation = _read_json_object(task_lock)
        if (
            task_reservation is None
            or task_reservation.get("attempt_id") != attempt_id
            or task_reservation.get("worker_id") != worker.worker_id
            or task_reservation.get("execution_resource_key")
            != reservation.get("execution_resource_key")
        ):
            raise RuntimeContractError(
                "cross-worker task reservation is missing or belongs to another attempt"
            )
    else:
        payload["record_type"] = "attempt_completion"
    history_path = _attempt_directory(root, worker) / f"{attempt_id}.complete.json"
    _write_exclusive_json(history_path, payload)
    completion = atomic_write_json(root / f"worker_{worker.worker_id}.complete.json", payload)
    if reservation is not None:
        # The immutable reservation is retained under attempts/.  Removing this
        # active lock only after its immutable terminal record is durable makes
        # the next launch safe without losing provenance.
        _active_reservation_path(root, worker).unlink(missing_ok=True)
        task_lock.unlink()
    return completion


def _matching_completion(status_directory: str | Path, worker: GPUWorker, task: Mapping[str, Any]) -> Mapping[str, Any] | None:
    try:
        payload = json.loads((Path(status_directory) / f"worker_{worker.worker_id}.complete.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, Mapping):
        raise RuntimeContractError("existing completion record is not a JSON object")
    return payload


def _heartbeat_blocks_launch(status_directory: str | Path, worker: GPUWorker) -> bool:
    heartbeat = _read_json_object(Path(status_directory) / f"worker_{worker.worker_id}.heartbeat.json")
    if not isinstance(heartbeat, Mapping) or heartbeat.get("status") != "running":
        return False
    # A terminal immutable record for this exact attempt means this is an old
    # heartbeat, not a live wrapper.  Legacy heartbeat records deliberately
    # remain blocking: their terminal identity cannot be established safely.
    return not _attempt_is_terminal(status_directory, worker, heartbeat.get("attempt_id"))


def guard_manual_launch(
    status_directory: str | Path,
    worker: GPUWorker,
    task: Mapping[str, Any],
    *,
    resume: bool,
    launch: WorkerLaunch | None = None,
    cwd: str | Path | None = None,
    execution_resource_key: str | None = None,
) -> None:
    """Prevent overwrites; resume is permitted only for matching failures."""

    if _active_reservation(status_directory, worker) is not None:
        raise RuntimeContractError("worker has an active launch reservation; refusing concurrent launch")
    if _heartbeat_blocks_launch(status_directory, worker):
        raise RuntimeContractError("active worker heartbeat exists; refusing launch or resume")
    expected_hash = canonical_task_hash(task)
    resource_key = execution_resource_key or expected_hash
    if _task_reservation_path(status_directory, resource_key).exists():
        raise RuntimeContractError(
            "task has an active cross-worker reservation; refusing duplicate launch"
        )
    for sibling in STATIC_WORKERS:
        if sibling == worker:
            continue
        sibling_completion = _matching_completion(
            status_directory, sibling, task
        )
        if (
            sibling_completion is not None
            and sibling_completion.get("execution_resource_key", sibling_completion.get("task_hash"))
            == resource_key
        ):
            raise RuntimeContractError(
                "task already has a terminal record on another worker"
            )
        sibling_heartbeat = _read_json_object(
            Path(status_directory)
            / f"worker_{sibling.worker_id}.heartbeat.json"
        )
        if (
            sibling_heartbeat is not None
            and sibling_heartbeat.get("status") == "running"
            and sibling_heartbeat.get("execution_resource_key", sibling_heartbeat.get("task_hash"))
            == resource_key
            and not _attempt_is_terminal(
                status_directory,
                sibling,
                sibling_heartbeat.get("attempt_id"),
            )
        ):
            raise RuntimeContractError(
                "task is already running on another worker"
            )
    record = _matching_completion(status_directory, worker, task)
    if record is None:
        if resume:
            raise RuntimeContractError("resume requires an explicit matching failed completion record")
        return
    if record.get("task_hash") != expected_hash or record.get("worker_id") != worker.worker_id or record.get("gpu_id") != worker.gpu_id:
        raise RuntimeContractError("existing completion belongs to another task or worker; refusing overwrite")
    if record.get("status") == "succeeded":
        raise RuntimeContractError("matching successful output already exists; refusing overwrite")
    if record.get("status") == "failed" and resume:
        if launch is not None and not _matching_launch_provenance(record, launch, cwd=cwd):
            raise RuntimeContractError("resume launch argv, cwd, model kind, task, or worker differs from failed attempt")
        return
    if record.get("status") == "failed":
        raise RuntimeContractError("matching failed output exists; use explicit resume")
    raise RuntimeContractError("existing completion has an invalid terminal state; refusing overwrite")


def failed_worker_ids_for_resume(status_directory: str | Path, task: Mapping[str, Any]) -> tuple[int, ...]:
    expected_hash = canonical_task_hash(task)
    failed: list[int] = []
    for worker in STATIC_WORKERS:
        record = _matching_completion(status_directory, worker, task)
        if record and record.get("status") == "failed" and record.get("task_hash") == expected_hash and record.get("worker_id") == worker.worker_id and record.get("gpu_id") == worker.gpu_id:
            failed.append(worker.worker_id)
    return tuple(failed)


def record_supervision_event(log_path: str | Path, phase: str, event: str, *, timestamp: str | None = None, **details: Any) -> Path:
    if phase not in {"pre_run", "runtime"}:
        raise RuntimeContractError("supervision phase must be 'pre_run' or 'runtime'")
    target = Path(log_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, "phase": phase, "event": event, "timestamp_utc": _timestamp(timestamp), **details}
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return target


def _completed_stdout(command: Sequence[str]) -> str:
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    return result.stdout


def worker_log_paths(
    status_directory: str | Path,
    worker: GPUWorker,
    *,
    stdout_log: str | Path | None = None,
    stderr_log: str | Path | None = None,
) -> tuple[Path, Path]:
    """Resolve append-only worker logs beneath status storage by default."""

    root = Path(status_directory)
    default_stdout = root / f"worker_{worker.worker_id}.stdout.log"
    default_stderr = root / f"worker_{worker.worker_id}.stderr.log"
    return (
        Path(stdout_log) if stdout_log is not None else default_stdout,
        Path(stderr_log) if stderr_log is not None else default_stderr,
    )


def _reserve_manual_launch(
    launch: WorkerLaunch,
    task: Mapping[str, Any],
    status_directory: str | Path,
    *,
    resume: bool,
    cwd: str | Path | None,
) -> dict[str, Any]:
    """Atomically reserve one static worker before any preflight or ``Popen``.

    The active reservation is an O_EXCL lock.  A second immutable copy lives
    in the worker's attempt history, therefore release of the active lock at
    terminal completion never erases the provenance that justified a resume.
    """

    worker = launch.worker
    execution_binding = _launch_execution_binding(
        launch, task, status_directory, cwd=cwd
    )
    guard_manual_launch(
        status_directory,
        worker,
        task,
        resume=resume,
        launch=launch,
        cwd=cwd,
        execution_resource_key=str(execution_binding["execution_resource_key"]),
    )
    attempt_id = uuid4().hex
    reservation = _launch_provenance(
        launch,
        cwd=cwd,
        resume=resume,
        attempt_id=attempt_id,
        execution_binding=execution_binding,
    )
    active_path = _active_reservation_path(status_directory, worker)
    task_path = _task_reservation_path(
        status_directory, str(reservation["execution_resource_key"])
    )
    _write_exclusive_json(task_path, reservation)
    try:
        _write_exclusive_json(active_path, reservation)
        _write_exclusive_json(
            _attempt_directory(status_directory, worker) / f"{attempt_id}.reservation.json",
            reservation,
        )
    except BaseException:
        active_path.unlink(missing_ok=True)
        observed_task = _read_json_object(task_path)
        if (
            observed_task is not None
            and observed_task.get("attempt_id") == attempt_id
        ):
            task_path.unlink(missing_ok=True)
        raise
    return reservation


def _record_prelaunch_failure(
    status_directory: str | Path,
    worker: GPUWorker,
    task: Mapping[str, Any],
    reservation: Mapping[str, Any],
    error: BaseException,
) -> None:
    """Finalize a reservation whose preflight failed before a child existed."""

    try:
        write_completion(
            status_directory,
            worker,
            task,
            "failed",
            error=f"{error.__class__.__name__}: {error}",
            failure_phase="prelaunch",
            attempt_id=reservation["attempt_id"],
        )
    except BaseException:
        # Preserve the reservation lock if finalization itself fails; another
        # invocation must not start a competing child after an uncertain error.
        raise RuntimeContractError("could not durably finalize failed launch reservation") from error


def manual_launch_worker(
    launch: WorkerLaunch,
    task: Mapping[str, Any],
    status_directory: str | Path,
    *,
    resume: bool = False,
    supervision_log: str | Path | None = None,
    stdout_log: str | Path | None = None,
    stderr_log: str | Path | None = None,
    query_runner: Callable[[Sequence[str]], str] = _completed_stdout,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    cwd: str | Path | None = None,
) -> int:
    """Start exactly one process after fail-closed all-GPU preflight.

    This is intentionally a direct, human-initiated API.  It runs no scheduling
    loop and returns immediately with a PID after atomically recording a
    heartbeat containing that PID and the task hash.  It starts a new session
    and redirects both streams to append-only log files, so a remote SSH shell
    can disconnect without retaining the worker's standard streams.
    """

    if launch.task_hash != canonical_task_hash(task):
        raise RuntimeContractError("launch task hash does not match supplied task")
    reservation = _reserve_manual_launch(
        launch, task, status_directory, resume=resume, cwd=cwd
    )
    try:
        index_uuid = query_runner(NVIDIA_SMI_GPU_UUID_QUERY)
        # Strictly verify all four devices before looking at compute applications.
        assert_four_gpus_available("\n".join(line.split(",", 1)[0].strip() for line in index_uuid.splitlines() if line.strip()))
        index_pid = normalize_nvidia_smi_index_pid(index_uuid, query_runner(NVIDIA_SMI_COMPUTE_APP_QUERY))
        reject_unmanaged_gpu_processes(
            index_pid,
            target_worker=launch.worker,
            status_directory=status_directory,
        )
        log_path = Path(supervision_log) if supervision_log is not None else Path(status_directory) / "supervision.jsonl"
        record_supervision_event(
            log_path,
            "pre_run",
            "gpu_static_contract_verified",
            task_hash=launch.task_hash,
            execution_resource_key=reservation["execution_resource_key"],
            attempt_id=reservation["attempt_id"],
            gpu_ids=list(GPU_IDS),
            target_gpu_id=launch.worker.gpu_id,
            index_pid_format=NVIDIA_SMI_INDEX_PID_FORMAT,
        )
        environment = {**os.environ, **launch.environment, "EXPANSIONRX_ATTEMPT_ID": reservation["attempt_id"]}
        stdout_path, stderr_path = worker_log_paths(
            status_directory,
            launch.worker,
            stdout_log=stdout_log,
            stderr_log=stderr_log,
        )
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stderr_path.parent.mkdir(parents=True, exist_ok=True)
        # File objects are deliberately closed in the parent immediately after
        # Popen returns.  The child keeps its duplicated file descriptors.
        stdout_handle = stdout_path.open("ab")
        try:
            stderr_handle = stderr_path.open("ab")
        except BaseException:
            stdout_handle.close()
            raise
        try:
            process = popen_factory(
                launch.command,
                env=environment,
                cwd=str(cwd) if cwd is not None else None,
                stdout=stdout_handle,
                stderr=stderr_handle,
                start_new_session=True,
            )
        finally:
            stdout_handle.close()
            stderr_handle.close()
    except BaseException as exc:
        _record_prelaunch_failure(status_directory, launch.worker, task, reservation, exc)
        raise
    pid = getattr(process, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        # A child may have been started despite an invalid factory result. Keep
        # its reservation active rather than risking a second concurrent Popen.
        raise RuntimeContractError("manual launcher did not return a valid PID")
    write_heartbeat(status_directory, launch.worker, task, pid=pid, model_kind=launch.model_kind, command=list(launch.command), cpu_set=list(launch.cpu_set), stdout_log=str(stdout_path), stderr_log=str(stderr_path))
    record_supervision_event(log_path, "runtime", "worker_started", worker_id=launch.worker.worker_id, gpu_id=launch.worker.gpu_id, pid=pid, task_hash=launch.task_hash, execution_resource_key=reservation["execution_resource_key"], attempt_id=reservation["attempt_id"], stdout_log=str(stdout_path), stderr_log=str(stderr_path))
    return pid


def _read_task_file(path: str) -> Mapping[str, Any]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeContractError(f"cannot read task JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise RuntimeContractError("task JSON root must be an object")
    return payload


def _validate_runtime_cli_command(
    command: Sequence[str],
    *,
    worker: GPUWorker,
    task_file: str,
    status_directory: str,
) -> tuple[str, ...]:
    """Allow the direct CLI to launch only the audited worker wrapper.

    The high-level development CLI already builds this command.  Requiring the
    same wrapper here prevents ``python -m expansionrx_gpu.runtime`` from
    bypassing the public-development command checks and terminal provenance.
    """

    expected = (
        "-m",
        "expansionrx_gpu.worker",
        "--worker",
        str(worker.worker_id),
        "--task-file",
        str(task_file),
        "--status-directory",
        str(status_directory),
        "--",
    )
    if (
        not command
        or Path(command[0]).resolve() != Path(sys.executable).resolve()
        or tuple(command[1:10]) != expected
    ):
        raise RuntimeContractError(
            "runtime manual-launch allows only the audited expansionrx_gpu.worker development wrapper"
        )
    from .worker import validate_development_command

    try:
        validate_development_command(command[10:])
    except ValueError as exc:
        raise RuntimeContractError(
            f"runtime worker command violates the development allowlist: {exc}"
        ) from exc
    return tuple(str(part) for part in command)


def main(argv: Sequence[str] | None = None) -> int:
    """Minimal explicit CLI; users must type this command themselves on the host."""

    parser = argparse.ArgumentParser(prog="python -m expansionrx_gpu.runtime")
    subparsers = parser.add_subparsers(dest="command", required=True)
    launch_parser = subparsers.add_parser("manual-launch", help="manually launch one checked static worker")
    launch_parser.add_argument("--worker", type=int, choices=GPU_IDS, required=True)
    launch_parser.add_argument("--model-kind", choices=("xgboost", "chemprop"), required=True)
    launch_parser.add_argument("--task-file", required=True)
    launch_parser.add_argument("--status-directory", required=True)
    launch_parser.add_argument("--supervision-log")
    launch_parser.add_argument("--stdout-log", help="append stdout here; default: status-directory/worker_N.stdout.log")
    launch_parser.add_argument("--stderr-log", help="append stderr here; default: status-directory/worker_N.stderr.log")
    launch_parser.add_argument("--cwd")
    launch_parser.add_argument("--resume", action="store_true")
    launch_parser.add_argument("worker_command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = tuple(args.worker_command)
    if command[:1] == ("--",):
        command = command[1:]
    if not command:
        parser.error("manual-launch requires a worker command after --")
    task = _read_task_file(args.task_file)
    worker = STATIC_WORKERS[args.worker]
    command = _validate_runtime_cli_command(
        command,
        worker=worker,
        task_file=args.task_file,
        status_directory=args.status_directory,
    )
    launch = build_xgboost_worker_launch(worker, command, task)
    if args.model_kind == "chemprop":
        launch = WorkerLaunch(
            worker=launch.worker,
            model_kind="chemprop",
            command=launch.command,
            environment={
                **launch.environment,
                "CHEMPROP_NUM_WORKERS": str(CHEMPROP_NUM_WORKERS),
            },
            cpu_set=launch.cpu_set,
            task_hash=launch.task_hash,
        )
    manual_launch_worker(
        launch,
        task,
        args.status_directory,
        resume=args.resume,
        supervision_log=args.supervision_log,
        stdout_log=args.stdout_log,
        stderr_log=args.stderr_log,
        cwd=args.cwd,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
