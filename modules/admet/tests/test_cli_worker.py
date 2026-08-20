from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from expansionrx_gpu.cli import (
    build_parser,
    main as cli_main,
)
from expansionrx_gpu import runtime
from expansionrx_gpu.runtime import (
    RuntimeContractError,
    canonical_task_hash,
    static_workers,
    write_completion,
)
from expansionrx_gpu.worker import (
    canonical_execution_contract,
    canonical_execution_resource,
    canonical_execution_resource_key,
    run_worker_command,
    validate_development_command,
)

def _allowed_command(stage: str = "make-folds") -> tuple[str, ...]:
    common = (
        sys.executable,
        "-m",
        "expansionrx_gpu.training_tasks",
        stage,
    )
    if stage == "make-folds":
        return (*common, "--assembly-dir", "/neutral/a", "--output-dir", "/neutral/b")
    if stage == "xgb-development":
        return (
            *common,
            "--assembly-dir",
            "/neutral/a",
            "--output-dir",
            "/neutral/b",
            "--endpoint",
            "LogD",
            "--feature-set",
            "full",
            "--accepted-groups",
            "/neutral/accepted.json",
        )
    raise AssertionError(stage)


def _bound_task(command: tuple[str, ...]) -> dict[str, object]:
    execution = canonical_execution_contract(command)
    return {
        "stage": "development",
        "endpoint": "LogD",
        "fold": 0,
        "execution": execution,
        "execution_resource": canonical_execution_resource(execution),
        "execution_resource_key": canonical_execution_resource_key(execution),
    }


TASK = _bound_task(_allowed_command("xgb-development"))


def test_only_evaluation_parser_exposes_test_inputs_and_no_public_bypass() -> None:
    parser = build_parser()
    for command in (
        "status-pass1",
        "build-pass1-snapshot",
        "launch-gpu-development",
        "status-training",
        "resume-failed",
        "freeze-development",
    ):
        with pytest.raises(SystemExit):
            parser.parse_args([command, "--labels-path", "forbidden.csv"])
    parsed = parser.parse_args(
        [
            "evaluate-inhouse",
            "--labels-path",
            "labels.csv",
            "--freeze-manifest",
            "freeze.json",
        ]
    )
    assert parsed.labels_path == "labels.csv"
    assert hasattr(parsed, "freeze_manifest")
    with pytest.raises(SystemExit):
        parser.parse_args(["build-pass1-snapshot", "--no-strict-counts"])


def test_public_snapshot_builder_always_uses_strict_counts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from expansionrx_gpu import assembly

    observed: list[bool] = []

    def assemble(*args, strict_counts: bool):
        observed.append(strict_counts)
        return SimpleNamespace(
            output_dir=tmp_path / "snapshot",
            manifest_sha256="a" * 64,
            compute_count=5_371,
            model_count=5_326,
            compute_only_count=45,
        )

    monkeypatch.setattr(assembly, "assemble_pass1_development_snapshot", assemble)
    assert (
        cli_main(
            [
                "build-pass1-snapshot",
                "--unique-compute-manifest",
                "neutral_compute.csv",
                "--fast-descriptor-csv",
                "neutral_features.csv",
                "--pass1-run-root",
                "neutral_run",
                "--output-dir",
                "neutral_snapshot",
            ]
        )
        == 0
    )
    assert observed == [True]
    assert json.loads(capsys.readouterr().out)["compute_count"] == 5_371


def test_structural_command_allowlist_blocks_neutral_name_bypasses() -> None:
    assert validate_development_command(_allowed_command()) == _allowed_command()
    future_chemprop = (
        sys.executable,
        "-m",
        "expansionrx_gpu.chemprop_runner",
        "train-development",
        "--prepared-dir",
        "/neutral/prepared",
    )
    assert validate_development_command(future_chemprop) == future_chemprop
    with pytest.raises(ValueError, match="Python -m"):
        validate_development_command(
            (sys.executable, "/neutral/train.py", "--data", "/neutral/input.csv")
        )
    with pytest.raises(ValueError, match="module is not allowlisted"):
        validate_development_command(
            (sys.executable, "-m", "neutral_trainer", "make-folds")
        )
    with pytest.raises(ValueError, match="stage is not allowlisted"):
        validate_development_command(
            (
                sys.executable,
                "-m",
                "expansionrx_gpu.training_tasks",
                "arbitrary-stage",
            )
        )
    with pytest.raises(ValueError, match="not allowlisted"):
        validate_development_command((*_allowed_command(), "--no-strict-counts", "1"))
    with pytest.raises(ValueError, match="not allowlisted"):
        validate_development_command(
            (*_allowed_command(), "--labels-path", "/neutral/input.csv")
        )
    with pytest.raises(ValueError, match="lacks required"):
        validate_development_command(_allowed_command("xgb-development")[:-2])


def test_runtime_cli_uses_the_same_inner_command_allowlist() -> None:
    wrapper = (
        sys.executable,
        "-m",
        "expansionrx_gpu.worker",
        "--worker",
        "0",
        "--task-file",
        "task.json",
        "--status-directory",
        "status",
        "--",
        *_allowed_command(),
    )
    assert runtime._validate_runtime_cli_command(
        wrapper,
        worker=static_workers()[0],
        task_file="task.json",
        status_directory="status",
    ) == wrapper
    with pytest.raises(RuntimeContractError, match="allowlist"):
        runtime._validate_runtime_cli_command(
            (*wrapper, "--no-strict-counts", "1"),
            worker=static_workers()[0],
            task_file="task.json",
            status_directory="status",
        )
    with pytest.raises(RuntimeContractError, match="allowlist"):
        runtime._validate_runtime_cli_command(
            (*wrapper[:10], sys.executable, "/neutral/train.py"),
            worker=static_workers()[0],
            task_file="task.json",
            status_directory="status",
        )


def test_worker_preserves_command_heartbeats_and_propagates_exit(tmp_path: Path) -> None:
    command = _allowed_command("xgb-development")
    observed: list[tuple[str, ...]] = []

    class FakeProcess:
        pid = 4321

        def wait(self) -> int:
            time.sleep(0.03)
            return 7

    def popen(argv: tuple[str, ...]) -> FakeProcess:
        observed.append(argv)
        return FakeProcess()

    code = run_worker_command(
        static_workers()[2],
        TASK,
        tmp_path,
        command,
        heartbeat_interval_seconds=0.005,
        popen_factory=popen,
    )
    completion = json.loads((tmp_path / "worker_2.complete.json").read_text())
    heartbeat = json.loads((tmp_path / "worker_2.heartbeat.json").read_text())
    assert observed == [command]
    assert code == 7
    assert completion["status"] == "failed"
    assert completion["exit_code"] == 7
    assert completion["command"] == list(command)
    assert completion["task_hash"] == canonical_task_hash(TASK)
    assert heartbeat["status"] == "running"
    assert heartbeat["child_pid"] == 4321


def test_worker_rejects_task_json_not_bound_to_allowlisted_execution(tmp_path: Path) -> None:
    command = _allowed_command("xgb-development")
    changed = {**_bound_task(command), "execution": {"module": "wrong"}}
    with pytest.raises(ValueError, match="not bound"):
        run_worker_command(
            static_workers()[0],
            changed,
            tmp_path,
            command,
            popen_factory=lambda *_args, **_kwargs: pytest.fail("Popen must not run"),
        )


def test_launch_is_one_explicit_wrapped_runtime_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    task_path = tmp_path / "task.json"
    task_path.write_text(json.dumps(TASK))
    launched: list[tuple[object, dict[str, object], Path, bool]] = []

    def manual_launch(launch, task, status_directory, **kwargs):
        launched.append((launch, task, Path(status_directory), kwargs["resume"]))
        return 2468

    monkeypatch.setattr(runtime, "manual_launch_worker", manual_launch)
    assert (
        cli_main(
            [
                "launch-gpu-development",
                "--worker",
                "1",
                "--model-kind",
                "xgboost",
                "--task-file",
                str(task_path),
                "--status-directory",
                str(tmp_path / "status"),
                "--",
                *_allowed_command(),
            ]
        )
        == 0
    )
    assert len(launched) == 1
    launch, task, status_directory, resume = launched[0]
    assert task == TASK
    assert status_directory == tmp_path / "status"
    assert resume is False
    assert launch.worker.worker_id == 1
    assert launch.command[:3] == ("taskset", "--cpu-list", "2,3")
    assert launch.command[-len(_allowed_command()) :] == _allowed_command()
    assert json.loads(capsys.readouterr().out)["pid"] == 2468


def test_resume_lists_or_restarts_only_matching_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    task_path = tmp_path / "task.json"
    task_path.write_text(json.dumps(TASK))
    status = tmp_path / "status"
    write_completion(status, static_workers()[2], TASK, "failed")
    assert (
        cli_main(
            [
                "resume-failed",
                "--task-file",
                str(task_path),
                "--status-dir",
                str(status),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == {"failed_worker_ids": [2]}

    calls = []

    def manual_launch(launch, task, status_directory, **kwargs):
        calls.append((launch.worker.worker_id, kwargs["resume"]))
        return 99

    monkeypatch.setattr(runtime, "manual_launch_worker", manual_launch)
    assert (
        cli_main(
            [
                "resume-failed",
                "--worker",
                "2",
                "--model-kind",
                "xgboost",
                "--task-file",
                str(task_path),
                "--status-dir",
                str(status),
                "--",
                *_allowed_command(),
            ]
        )
        == 0
    )
    assert calls == [(2, True)]

    with pytest.raises(ValueError, match="not a matching failed"):
        cli_main(
            [
                "resume-failed",
                "--worker",
                "1",
                "--model-kind",
                "xgboost",
                "--task-file",
                str(task_path),
                "--status-dir",
                str(status),
                "--",
                *_allowed_command(),
            ]
        )


def test_worker_success_and_spawn_failure_are_terminal(tmp_path: Path) -> None:
    class Successful:
        pid = 111

        def wait(self) -> int:
            return 0

    assert (
        run_worker_command(
            static_workers()[0],
            _bound_task(_allowed_command()),
            tmp_path / "ok",
            _allowed_command(),
            popen_factory=lambda command: Successful(),
        )
        == 0
    )
    succeeded = json.loads(
        (tmp_path / "ok" / "worker_0.complete.json").read_text()
    )
    assert succeeded["status"] == "succeeded"

    def missing(command: tuple[str, ...]) -> object:
        raise FileNotFoundError(command[0])

    assert (
        run_worker_command(
            static_workers()[1],
            _bound_task(_allowed_command()),
            tmp_path / "missing",
            _allowed_command(),
            popen_factory=missing,
        )
        == 127
    )
    failed = json.loads(
        (tmp_path / "missing" / "worker_1.complete.json").read_text()
    )
    assert failed["status"] == "failed"
    assert failed["exit_code"] == 127
