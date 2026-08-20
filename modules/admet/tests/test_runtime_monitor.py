from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading

import pytest


PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(PACKAGE_ROOT))

from expansionrx_gpu.monitor import (  # noqa: E402
    aggregate_status,
    build_mail_request_payload,
    pass2_read_only_status,
)
from expansionrx_gpu.runtime import (  # noqa: E402
    NVIDIA_SMI_COMPUTE_APP_QUERY,
    NVIDIA_SMI_GPU_UUID_QUERY,
    RuntimeContractError,
    WorkerLaunch,
    assert_four_gpus_available,
    atomic_write_json,
    build_chemprop_worker_launch,
    build_xgboost_worker_launch,
    canonical_task_hash,
    failed_worker_ids_for_resume,
    guard_manual_launch,
    manual_launch_worker,
    main as runtime_main,
    normalize_nvidia_smi_index_pid,
    parse_busy_gpu_ids,
    reject_unmanaged_gpu_processes,
    record_supervision_event,
    reject_busy_gpus,
    static_workers,
    write_completion,
    write_heartbeat,
)
from expansionrx_gpu.worker import (  # noqa: E402
    canonical_execution_contract,
    canonical_execution_resource,
    canonical_execution_resource_key,
)


TASK = {"stage": "pass1", "endpoint": "logd", "fold": 0}
NOW = datetime(2026, 7, 30, 12, 0, tzinfo=timezone.utc)
GPU_UUIDS = "0, GPU-000\n1, GPU-111\n2, GPU-222\n3, GPU-333\n"


def _bound_manual_launch(
    tmp_path: Path, worker, *, status_directory: Path | None = None, note: str = "a"
):
    status = status_directory or tmp_path
    command = (
        sys.executable,
        "-m",
        "expansionrx_gpu.training_tasks",
        "make-folds",
        "--assembly-dir",
        str(tmp_path / "assembly"),
        "--output-dir",
        str(tmp_path / "output"),
    )
    execution = canonical_execution_contract(command)
    task = {
        **TASK,
        "note": note,
        "execution": execution,
        "execution_resource": canonical_execution_resource(execution),
        "execution_resource_key": canonical_execution_resource_key(execution),
    }
    task_file = tmp_path / f"manual_task_{worker.worker_id}.json"
    task_file.write_text(json.dumps(task), encoding="utf-8")
    wrapper = (
        sys.executable,
        "-m",
        "expansionrx_gpu.worker",
        "--worker",
        str(worker.worker_id),
        "--task-file",
        str(task_file),
        "--status-directory",
        str(status),
        "--",
        *command,
    )
    return build_xgboost_worker_launch(worker, wrapper, task), task


def test_static_contract_cpu_affinity_and_model_specific_commands() -> None:
    workers = static_workers()
    assert [(worker.worker_id, worker.gpu_id, worker.cpu_cores) for worker in workers] == [(0, 0, 2), (1, 1, 2), (2, 2, 2), (3, 3, 2)]
    xgb = build_xgboost_worker_launch(workers[2], ["python", "train_xgb.py", "--nthread", "2"], TASK)
    chemprop = build_chemprop_worker_launch(workers[3], ["chemprop_train", "--epochs", "1"], TASK)
    assert xgb.cpu_set == (4, 5)
    assert xgb.command[:3] == ("taskset", "--cpu-list", "4,5")
    assert "--num-workers" not in xgb.command
    assert chemprop.command[-2:] == ("--num-workers", "0")
    assert chemprop.environment["CHEMPROP_NUM_WORKERS"] == "0"
    assert chemprop.environment["CUDA_VISIBLE_DEVICES"] == "3"
    assert [build_xgboost_worker_launch(worker, ["xgb"], TASK).cpu_set for worker in workers] == [(0, 1), (2, 3), (4, 5), (6, 7)]
    with pytest.raises(RuntimeContractError, match="num_workers"):
        build_chemprop_worker_launch(workers[0], ["chemprop_train", "--num-workers", "2"], TASK)


def test_nvidia_smi_parser_is_strict_and_fail_closed() -> None:
    assert normalize_nvidia_smi_index_pid(GPU_UUIDS, "GPU-000, 123\nGPU-333, 456\n") == "0,123\n3,456"
    assert parse_busy_gpu_ids("0,123\n3,456") == {0, 3}
    assert parse_busy_gpu_ids("") == set()
    with pytest.raises(RuntimeContractError, match="unparseable"):
        parse_busy_gpu_ids("No running processes found")
    with pytest.raises(RuntimeContractError, match="unparseable"):
        parse_busy_gpu_ids("0, not-a-pid")
    with pytest.raises(RuntimeContractError, match="0, 3"):
        reject_busy_gpus({0, 3})
    with pytest.raises(RuntimeContractError, match="four required"):
        assert_four_gpus_available("0\n1\n2\n")


def test_atomic_records_resume_only_and_manual_overwrite_guard(tmp_path: Path) -> None:
    workers = static_workers()
    write_completion(tmp_path, workers[0], TASK, "failed", timestamp="2026-07-30T11:00:00Z", reason="fixture")
    write_completion(tmp_path, workers[1], {**TASK, "fold": 1}, "succeeded", timestamp="2026-07-30T11:00:00Z")
    write_completion(tmp_path, workers[2], {**TASK, "fold": 2}, "failed", timestamp="2026-07-30T11:00:00Z")
    write_heartbeat(tmp_path, workers[3], {**TASK, "fold": 3}, timestamp="2026-07-30T11:59:00Z")
    assert failed_worker_ids_for_resume(tmp_path, TASK) == (0,)
    guard_manual_launch(tmp_path, workers[0], TASK, resume=True)
    with pytest.raises(RuntimeContractError, match="explicit resume"):
        guard_manual_launch(tmp_path, workers[0], TASK, resume=False)
    with pytest.raises(RuntimeContractError, match="successful output"):
        guard_manual_launch(tmp_path, workers[1], {**TASK, "fold": 1}, resume=True)
    with pytest.raises(RuntimeContractError, match="active worker heartbeat"):
        guard_manual_launch(tmp_path, workers[3], {**TASK, "fold": 3}, resume=True)
    assert not list(tmp_path.glob("*.tmp"))
    assert json.loads((tmp_path / "worker_0.complete.json").read_text())["task_hash"] == canonical_task_hash(TASK)


def test_manual_launcher_preflights_four_idle_gpus_and_writes_pid(tmp_path: Path) -> None:
    launch, task = _bound_manual_launch(tmp_path, static_workers()[0])
    calls: list[tuple[str, ...]] = []

    def query(command: tuple[str, ...]) -> str:
        calls.append(command)
        if tuple(command) == NVIDIA_SMI_GPU_UUID_QUERY:
            return GPU_UUIDS
        if tuple(command) == NVIDIA_SMI_COMPUTE_APP_QUERY:
            return ""
        raise AssertionError(command)

    class FakeProcess:
        pid = 4321

    launched: list[dict[str, object]] = []

    def popen(command: tuple[str, ...], **kwargs: object) -> FakeProcess:
        launched.append({"command": command, **kwargs})
        return FakeProcess()

    pid = manual_launch_worker(launch, task, tmp_path, query_runner=query, popen_factory=popen)
    heartbeat = json.loads((tmp_path / "worker_0.heartbeat.json").read_text())
    assert pid == 4321
    assert calls == [NVIDIA_SMI_GPU_UUID_QUERY, NVIDIA_SMI_COMPUTE_APP_QUERY]
    assert launched[0]["command"] == launch.command
    assert isinstance(launched[0]["env"], dict)
    assert launched[0]["env"]["CUDA_VISIBLE_DEVICES"] == "0"
    assert launched[0]["start_new_session"] is True
    assert Path(launched[0]["stdout"].name) == tmp_path / "worker_0.stdout.log"
    assert Path(launched[0]["stderr"].name) == tmp_path / "worker_0.stderr.log"
    assert launched[0]["stdout"].mode == "ab"
    assert launched[0]["stderr"].mode == "ab"
    assert launched[0]["stdout"].closed
    assert launched[0]["stderr"].closed
    assert (tmp_path / "worker_0.stdout.log").is_file()
    assert (tmp_path / "worker_0.stderr.log").is_file()
    assert heartbeat["pid"] == 4321
    assert heartbeat["task_hash"] == canonical_task_hash(task)
    assert heartbeat["execution_resource_key"] == task["execution_resource_key"]
    assert heartbeat["stdout_log"] == str(tmp_path / "worker_0.stdout.log")
    assert heartbeat["stderr_log"] == str(tmp_path / "worker_0.stderr.log")
    assert [json.loads(line)["event"] for line in (tmp_path / "supervision.jsonl").read_text().splitlines()] == ["gpu_static_contract_verified", "worker_started"]


def test_manual_launcher_accepts_explicit_append_log_paths(tmp_path: Path) -> None:
    status = tmp_path / "status"
    launch, task = _bound_manual_launch(tmp_path, static_workers()[0], status_directory=status)
    stdout_log = tmp_path / "logs" / "custom.out"
    stderr_log = tmp_path / "logs" / "custom.err"

    def query(command: tuple[str, ...]) -> str:
        return GPU_UUIDS if tuple(command) == NVIDIA_SMI_GPU_UUID_QUERY else ""

    class FakeProcess:
        pid = 9876

    captured: dict[str, object] = {}

    def popen(command: tuple[str, ...], **kwargs: object) -> FakeProcess:
        captured.update(kwargs)
        return FakeProcess()

    manual_launch_worker(
        launch,
        task,
        status,
        stdout_log=stdout_log,
        stderr_log=stderr_log,
        query_runner=query,
        popen_factory=popen,
    )
    assert Path(captured["stdout"].name) == stdout_log
    assert Path(captured["stderr"].name) == stderr_log
    assert captured["stdout"].closed and captured["stderr"].closed
    assert stdout_log.is_file() and stderr_log.is_file()


def test_manual_launcher_rejects_busy_before_process_creation(tmp_path: Path) -> None:
    launch, task = _bound_manual_launch(tmp_path, static_workers()[1])

    def query(command: tuple[str, ...]) -> str:
        return GPU_UUIDS if tuple(command) == NVIDIA_SMI_GPU_UUID_QUERY else "GPU-111, 5432\n"

    def never_popen(*args: object, **kwargs: object) -> object:
        raise AssertionError("process creation must not occur")

    with pytest.raises(RuntimeContractError, match="GPU busy"):
        manual_launch_worker(launch, task, tmp_path, query_runner=query, popen_factory=never_popen)


def _idle_gpu_query(command: tuple[str, ...]) -> str:
    return GPU_UUIDS if tuple(command) == NVIDIA_SMI_GPU_UUID_QUERY else ""


def test_concurrent_manual_launches_reserve_one_worker_before_popen(tmp_path: Path) -> None:
    """Two callers may race, but only the O_EXCL reservation winner reaches Popen."""

    launch, task = _bound_manual_launch(tmp_path, static_workers()[0])
    start = threading.Barrier(3)
    popen_calls: list[tuple[str, ...]] = []
    popen_lock = threading.Lock()

    class FakeProcess:
        pid = 3001

    def popen(command: tuple[str, ...], **_: object) -> FakeProcess:
        with popen_lock:
            popen_calls.append(command)
        return FakeProcess()

    results: list[object] = []

    def invoke() -> None:
        start.wait()
        try:
            results.append(
                manual_launch_worker(
                    launch, task, tmp_path, query_runner=_idle_gpu_query, popen_factory=popen
                )
            )
        except RuntimeContractError as exc:
            results.append(exc)

    threads = [threading.Thread(target=invoke), threading.Thread(target=invoke)]
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join()

    assert popen_calls == [launch.command]
    assert sorted(type(result).__name__ for result in results) == ["RuntimeContractError", "int"]
    reservations = list((tmp_path / "attempts" / "worker_0").glob("*.reservation.json"))
    assert len(reservations) == 1
    reservation = json.loads(reservations[0].read_text())
    assert reservation["task_hash"] == canonical_task_hash(task)
    assert reservation["execution_resource_key"] == task["execution_resource_key"]
    assert reservation["argv"] == list(launch.command)
    assert reservation["cwd"] == str(Path.cwd().resolve())
    assert reservation["model_kind"] == "xgboost"
    assert (reservation["worker_id"], reservation["gpu_id"]) == (0, 0)
    task_reservations = list((tmp_path / "task_reservations").glob("*.reservation.json"))
    assert len(task_reservations) == 1
    assert json.loads(task_reservations[0].read_text())["attempt_id"] == reservation["attempt_id"]


def test_same_output_cannot_race_when_only_an_unrelated_task_field_changes(tmp_path: Path) -> None:
    """The write-resource key, not arbitrary task JSON, is reserved with O_EXCL."""

    first, task = _bound_manual_launch(tmp_path, static_workers()[0], note="first")
    second, changed_task = _bound_manual_launch(tmp_path, static_workers()[1], note="unrelated-task-field")
    assert task["execution_resource_key"] == changed_task["execution_resource_key"]
    launches = [(first, task), (second, changed_task)]
    start = threading.Barrier(3)
    popen_calls: list[tuple[str, ...]] = []
    popen_lock = threading.Lock()

    class FakeProcess:
        pid = 3010

    def popen(command: tuple[str, ...], **_: object) -> FakeProcess:
        with popen_lock:
            popen_calls.append(command)
        return FakeProcess()

    results: list[object] = []

    def invoke(launch, bound_task) -> None:
        start.wait()
        try:
            results.append(
                manual_launch_worker(
                    launch,
                    bound_task,
                    tmp_path,
                    query_runner=_idle_gpu_query,
                    popen_factory=popen,
                )
            )
        except RuntimeContractError as exc:
            results.append(exc)

    threads = [
        threading.Thread(target=invoke, args=launch)
        for launch in launches
    ]
    for thread in threads:
        thread.start()
    start.wait()
    for thread in threads:
        thread.join()

    assert len(popen_calls) == 1
    assert sorted(type(result).__name__ for result in results) == [
        "RuntimeContractError",
        "int",
    ]
    assert len(list((tmp_path / "task_reservations").glob("*.reservation.json"))) == 1


def test_resume_requires_identical_failed_launch_provenance(tmp_path: Path) -> None:
    worker = static_workers()[0]
    original, task = _bound_manual_launch(tmp_path, worker)

    class FakeProcess:
        pid = 3002

    manual_launch_worker(
        original, task, tmp_path, cwd=tmp_path, query_runner=_idle_gpu_query, popen_factory=lambda *_args, **_kwargs: FakeProcess()
    )
    write_completion(tmp_path, worker, task, "failed", exit_code=1)
    changed = WorkerLaunch(
        worker=original.worker,
        model_kind=original.model_kind,
        command=(*original.command[:-1], str(tmp_path / "different_output")),
        environment=original.environment,
        cpu_set=original.cpu_set,
        task_hash=original.task_hash,
    )
    with pytest.raises(RuntimeContractError, match="not bound"):
        manual_launch_worker(
            changed,
            task,
            tmp_path,
            resume=True,
            cwd=tmp_path,
            query_runner=_idle_gpu_query,
            popen_factory=lambda *_args, **_kwargs: pytest.fail("Popen must not run"),
        )
    manual_launch_worker(
        original, task, tmp_path, resume=True, cwd=tmp_path, query_runner=_idle_gpu_query, popen_factory=lambda *_args, **_kwargs: FakeProcess()
    )
    write_completion(tmp_path, worker, task, "succeeded", exit_code=0)
    terminal_records = sorted((tmp_path / "attempts" / "worker_0").glob("*.complete.json"))
    assert sorted(json.loads(path.read_text())["status"] for path in terminal_records) == ["failed", "succeeded"]
    assert json.loads((tmp_path / "worker_0.complete.json").read_text())["status"] == "succeeded"


def test_resume_rejects_any_active_heartbeat_even_after_matching_failure(tmp_path: Path) -> None:
    worker = static_workers()[0]
    launch, task = _bound_manual_launch(tmp_path, worker)
    write_completion(tmp_path, worker, task, "failed", exit_code=1)
    write_heartbeat(tmp_path, worker, task, pid=3003)
    with pytest.raises(RuntimeContractError, match="active worker heartbeat"):
        manual_launch_worker(
            launch,
            task,
            tmp_path,
            resume=True,
            query_runner=_idle_gpu_query,
            popen_factory=lambda *_args, **_kwargs: pytest.fail("Popen must not run"),
        )


def test_direct_runtime_cli_rejects_unwrapped_development_command(tmp_path: Path) -> None:
    task_path = tmp_path / "task.json"
    task_path.write_text(json.dumps(TASK))
    with pytest.raises(RuntimeContractError, match="audited expansionrx_gpu.worker"):
        runtime_main(
            [
                "manual-launch",
                "--worker",
                "0",
                "--model-kind",
                "xgboost",
                "--task-file",
                str(task_path),
                "--status-directory",
                str(tmp_path / "status"),
                "--",
                "xgb-train",
            ]
        )


def test_later_worker_allows_only_recorded_static_sibling(tmp_path: Path) -> None:
    workers = static_workers()
    write_heartbeat(tmp_path, workers[0], TASK, pid=123, child_pid=456)
    reject_unmanaged_gpu_processes(
        "0,123",
        target_worker=workers[1],
        status_directory=tmp_path,
    )
    reject_unmanaged_gpu_processes(
        "0,456",
        target_worker=workers[1],
        status_directory=tmp_path,
    )
    with pytest.raises(RuntimeContractError, match="unmanaged"):
        reject_unmanaged_gpu_processes(
            "0,999",
            target_worker=workers[1],
            status_directory=tmp_path,
        )
    with pytest.raises(RuntimeContractError, match="GPU busy"):
        reject_unmanaged_gpu_processes(
            "1,777",
            target_worker=workers[1],
            status_directory=tmp_path,
        )


def test_status_aggregation_and_pass2_is_read_only(tmp_path: Path) -> None:
    workers = static_workers()
    write_completion(tmp_path, workers[0], TASK, "succeeded", timestamp="2026-07-30T11:00:00Z")
    write_completion(tmp_path, workers[1], TASK, "failed", timestamp="2026-07-30T11:00:00Z")
    write_heartbeat(tmp_path, workers[2], TASK, timestamp="2026-07-30T11:59:00Z", pid=99)
    write_heartbeat(tmp_path, workers[3], TASK, timestamp="2026-07-30T10:00:00Z", pid=100)
    before = {path.name: path.stat().st_mtime_ns for path in tmp_path.iterdir()}
    summary = pass2_read_only_status(tmp_path, TASK, now=NOW, heartbeat_timeout_seconds=120)
    after = {path.name: path.stat().st_mtime_ns for path in tmp_path.iterdir()}
    assert before == after
    assert summary["overall_state"] == "attention"
    assert summary["counts"] == {"succeeded": 1, "failed": 1, "running": 1, "stale": 1}
    assert aggregate_status(tmp_path, TASK, now=NOW)["task_hash"] == canonical_task_hash(TASK)


def test_status_prefers_new_resume_heartbeat_over_old_failed_completion(
    tmp_path: Path,
) -> None:
    worker = static_workers()[0]
    write_completion(
        tmp_path,
        worker,
        TASK,
        "failed",
        timestamp="2026-07-30T11:00:00Z",
    )
    write_heartbeat(
        tmp_path,
        worker,
        TASK,
        timestamp="2026-07-30T11:59:00Z",
        pid=1234,
    )
    summary = aggregate_status(
        tmp_path,
        TASK,
        now=NOW,
        heartbeat_timeout_seconds=120,
    )
    assert summary["workers"][0]["state"] == "running"


def test_mail_payload_supervision_jsonl_and_atomic_replace(tmp_path: Path) -> None:
    summary = {"overall_state": "attention", "counts": {"failed": 1}, "observed_at_utc": "2026-07-30T12:00:00Z"}
    request = build_mail_request_payload(summary, recipient="researcher@example.org")
    assert request["send"] is False
    assert request["recipient"] == "researcher@example.org"
    log = tmp_path / "runtime.jsonl"
    record_supervision_event(log, "pre_run", "gpu_idle_verified", timestamp="2026-07-30T11:00:00Z", gpu_ids=[0, 1, 2, 3])
    record_supervision_event(log, "runtime", "heartbeat_observed", timestamp="2026-07-30T11:05:00Z", worker_id=0)
    assert [json.loads(line)["phase"] for line in log.read_text().splitlines()] == ["pre_run", "runtime"]
    destination = tmp_path / "nested" / "record.json"
    atomic_write_json(destination, {"value": 1})
    atomic_write_json(destination, {"value": 2})
    assert json.loads(destination.read_text()) == {"value": 2}
