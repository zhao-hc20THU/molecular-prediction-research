"""Run one worker command once and maintain atomic runtime status records."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any, Callable

from .runtime import STATIC_WORKERS, GPUWorker, write_completion, write_heartbeat


HEARTBEAT_INTERVAL_SECONDS = 5 * 60

_COMMON_STAGE_OPTIONS = frozenset({"--assembly-dir", "--output-dir"})
_TRAINING_TASK_STAGE_OPTIONS = {
    "make-folds": _COMMON_STAGE_OPTIONS,
    "screen-endpoint": _COMMON_STAGE_OPTIONS
    | frozenset({"--folds-csv", "--endpoint"}),
    "morgan-endpoint": _COMMON_STAGE_OPTIONS | frozenset({"--endpoint"}),
    "validate-drop": _COMMON_STAGE_OPTIONS
    | frozenset({"--screen-dir", "--n-bootstrap", "--confidence"}),
    "xgb-development": _COMMON_STAGE_OPTIONS
    | frozenset({"--endpoint", "--feature-set", "--accepted-groups"}),
    "chemprop-prepare": _COMMON_STAGE_OPTIONS
    | frozenset({"--feature-set", "--seed", "--accepted-groups"}),
    "freeze-development": frozenset(
        {"--variant-dir", "--accepted-groups", "--output-manifest"}
    ),
}
_TRAINING_TASK_REQUIRED_OPTIONS = {
    "make-folds": _COMMON_STAGE_OPTIONS,
    "screen-endpoint": _COMMON_STAGE_OPTIONS
    | frozenset({"--folds-csv", "--endpoint"}),
    "morgan-endpoint": _COMMON_STAGE_OPTIONS | frozenset({"--endpoint"}),
    "validate-drop": _COMMON_STAGE_OPTIONS | frozenset({"--screen-dir"}),
    "xgb-development": _COMMON_STAGE_OPTIONS
    | frozenset({"--endpoint", "--feature-set", "--accepted-groups"}),
    "chemprop-prepare": _COMMON_STAGE_OPTIONS
    | frozenset({"--feature-set", "--seed", "--accepted-groups"}),
    "freeze-development": frozenset(
        {"--variant-dir", "--accepted-groups", "--output-manifest"}
    ),
}
_CHEMPROP_RUNNER_STAGE_OPTIONS = {
    "train-development": frozenset({"--prepared-dir"}),
}
_CHEMPROP_RUNNER_REQUIRED_OPTIONS = {
    "train-development": frozenset({"--prepared-dir"}),
}
_REPEATABLE_OPTIONS = frozenset({"--screen-dir", "--variant-dir"})
_PATH_OPTIONS = frozenset(
    {
        "--assembly-dir",
        "--output-dir",
        "--folds-csv",
        "--screen-dir",
        "--accepted-groups",
        "--prepared-dir",
        "--variant-dir",
        "--output-manifest",
    }
)
_WRITE_PATH_OPTIONS = frozenset({"--output-dir", "--prepared-dir", "--output-manifest"})


def _parse_allowlisted_options(
    argv: Sequence[str],
    *,
    allowed: frozenset[str],
    required: frozenset[str],
) -> dict[str, tuple[str, ...]]:
    observed: dict[str, list[str]] = {}
    index = 0
    while index < len(argv):
        token = str(argv[index])
        if not token.startswith("--"):
            raise ValueError("development command accepts only named allowlisted options")
        name, separator, attached = token.partition("=")
        if name not in allowed:
            raise ValueError(f"development command option is not allowlisted: {name}")
        if separator:
            value = attached
        else:
            index += 1
            if index >= len(argv) or str(argv[index]).startswith("--"):
                raise ValueError(f"development command option requires a value: {name}")
            value = str(argv[index])
        if not value:
            raise ValueError(f"development command option requires a value: {name}")
        observed.setdefault(name, []).append(value)
        index += 1
    duplicated = sorted(
        name
        for name, values in observed.items()
        if len(values) > 1 and name not in _REPEATABLE_OPTIONS
    )
    if duplicated:
        raise ValueError(f"development command repeats non-repeatable options: {duplicated}")
    missing = sorted(required - set(observed))
    if missing:
        raise ValueError(f"development command lacks required options: {missing}")
    return {name: tuple(values) for name, values in observed.items()}


def validate_development_command(command: Sequence[str]) -> tuple[str, ...]:
    """Allow only one controlled package module and one explicit stage."""

    command_tuple = tuple(str(part) for part in command)
    if len(command_tuple) < 4:
        raise ValueError(
            "development command must be current Python -m controlled_module stage"
        )
    if Path(command_tuple[0]).resolve() != Path(sys.executable).resolve():
        raise ValueError("development command must use the current Python executable")
    if command_tuple[1] != "-m":
        raise ValueError("development command must use Python -m")
    module = command_tuple[2]
    stage = command_tuple[3]
    if module == "expansionrx_gpu.training_tasks":
        stage_options = _TRAINING_TASK_STAGE_OPTIONS
        required_options = _TRAINING_TASK_REQUIRED_OPTIONS
    elif module == "expansionrx_gpu.chemprop_runner":
        stage_options = _CHEMPROP_RUNNER_STAGE_OPTIONS
        required_options = _CHEMPROP_RUNNER_REQUIRED_OPTIONS
    else:
        raise ValueError("development command module is not allowlisted")
    if stage not in stage_options:
        raise ValueError(f"development command stage is not allowlisted: {stage}")
    _parse_allowlisted_options(
        command_tuple[4:],
        allowed=stage_options[stage],
        required=required_options[stage],
    )
    return command_tuple


def _canonical_path(value: str, *, cwd: str | Path | None) -> str:
    base = Path(cwd) if cwd is not None else Path.cwd()
    path = Path(value)
    if not path.is_absolute():
        path = base / path
    return str(path.resolve(strict=False))


def _canonical_option_value(name: str, value: str, *, cwd: str | Path | None) -> str:
    if name not in _PATH_OPTIONS:
        return value
    if name == "--variant-dir":
        variant, separator, path = value.partition("=")
        if not separator or not variant or not path:
            raise ValueError("--variant-dir must use NAME=PATH")
        return f"{variant}={_canonical_path(path, cwd=cwd)}"
    return _canonical_path(value, cwd=cwd)


def canonical_execution_contract(
    command: Sequence[str], *, cwd: str | Path | None = None
) -> dict[str, Any]:
    """Return the canonical allowlisted execution semantics for ``command``.

    Paths are made absolute against the worker's actual working directory.  The
    resulting mapping is deliberately independent of option spelling/order, so
    ``--output-dir=x`` and ``--output-dir x`` identify the same execution.
    """

    command_tuple = validate_development_command(command)
    module, stage = command_tuple[2], command_tuple[3]
    if module == "expansionrx_gpu.training_tasks":
        options = _parse_allowlisted_options(
            command_tuple[4:],
            allowed=_TRAINING_TASK_STAGE_OPTIONS[stage],
            required=_TRAINING_TASK_REQUIRED_OPTIONS[stage],
        )
    else:
        options = _parse_allowlisted_options(
            command_tuple[4:],
            allowed=_CHEMPROP_RUNNER_STAGE_OPTIONS[stage],
            required=_CHEMPROP_RUNNER_REQUIRED_OPTIONS[stage],
        )
    canonical_options = {
        name: [_canonical_option_value(name, value, cwd=cwd) for value in values]
        for name, values in sorted(options.items())
    }
    return {"module": module, "stage": stage, "options": canonical_options}


def canonical_execution_resource(
    execution: Mapping[str, Any],
) -> dict[str, list[str]]:
    """Reduce an execution contract to the paths it is allowed to write."""

    options = execution.get("options")
    if not isinstance(options, Mapping):
        raise ValueError("execution contract options must be an object")
    paths: list[str] = []
    for name in _WRITE_PATH_OPTIONS:
        values = options.get(name, ())
        if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
            continue
        paths.extend(values)
    if not paths:
        raise ValueError("allowlisted execution has no canonical write resource")
    return {"write_paths": sorted(set(paths))}


def canonical_execution_resource_key(execution: Mapping[str, Any]) -> str:
    resource = canonical_execution_resource(execution)
    canonical = json.dumps(
        resource, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return sha256(canonical.encode("ascii")).hexdigest()


def validate_task_execution(
    task: Mapping[str, Any],
    command: Sequence[str],
    *,
    cwd: str | Path | None = None,
) -> dict[str, Any]:
    """Require task JSON to exactly bind the command and its write resource.

    ``execution`` carries all allowlisted module/stage/options semantics,
    including accepted-group and prepared-directory inputs.  The separate
    resource mapping/key is what cross-worker exclusion uses, so unrelated task
    fields cannot create a second reservation for the same output location.
    """

    execution = canonical_execution_contract(command, cwd=cwd)
    resource = canonical_execution_resource(execution)
    resource_key = canonical_execution_resource_key(execution)
    if task.get("execution") != execution:
        raise ValueError("task JSON execution contract does not match allowlisted command")
    if task.get("execution_resource") != resource:
        raise ValueError("task JSON execution resource does not match command outputs")
    if task.get("execution_resource_key") != resource_key:
        raise ValueError("task JSON execution resource key does not match command outputs")
    return {
        "execution": execution,
        "execution_resource": resource,
        "execution_resource_key": resource_key,
    }


def _read_development_task(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read task JSON: {source}") from exc
    if not isinstance(value, dict):
        raise ValueError("task JSON root must be an object")
    return value


def run_worker_command(
    worker: GPUWorker,
    task: Mapping[str, Any],
    status_directory: str | Path,
    command: Sequence[str],
    *,
    heartbeat_interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
    popen_factory: Callable[..., Any] = subprocess.Popen,
) -> int:
    """Run ``command`` unchanged exactly once and return its exit status."""

    command_tuple = validate_development_command(command)
    if worker not in STATIC_WORKERS:
        raise ValueError("worker is outside the static runtime contract")
    if heartbeat_interval_seconds <= 0:
        raise ValueError("heartbeat interval must be positive")
    try:
        validate_task_execution(task, command_tuple, cwd=Path.cwd())
    except ValueError as exc:
        raise ValueError(f"task JSON is not bound to worker command: {exc}") from exc

    try:
        process = popen_factory(command_tuple)
    except OSError as exc:
        write_completion(
            status_directory,
            worker,
            task,
            "failed",
            exit_code=127,
            error=f"{exc.__class__.__name__}: {exc}",
            command=list(command_tuple),
        )
        return 127

    child_pid = getattr(process, "pid", None)
    write_heartbeat(
        status_directory,
        worker,
        task,
        pid=os.getpid(),
        child_pid=child_pid,
        command=list(command_tuple),
    )
    stop = threading.Event()
    heartbeat_error: list[BaseException] = []

    def heartbeat_loop() -> None:
        while not stop.wait(heartbeat_interval_seconds):
            try:
                write_heartbeat(
                    status_directory,
                    worker,
                    task,
                    pid=os.getpid(),
                    child_pid=child_pid,
                    command=list(command_tuple),
                )
            except BaseException as exc:  # preserve the child exit, report below
                heartbeat_error.append(exc)
                return

    thread = threading.Thread(
        target=heartbeat_loop,
        name=f"expansionrx-heartbeat-{worker.worker_id}",
        daemon=True,
    )
    thread.start()
    try:
        exit_code = int(process.wait())
    finally:
        stop.set()
        thread.join()
    outcome = "succeeded" if exit_code == 0 and not heartbeat_error else "failed"
    extra: dict[str, Any] = {
        "exit_code": exit_code,
        "pid": os.getpid(),
        "child_pid": child_pid,
        "command": list(command_tuple),
    }
    if heartbeat_error:
        extra["heartbeat_error"] = (
            f"{heartbeat_error[0].__class__.__name__}: {heartbeat_error[0]}"
        )
    write_completion(status_directory, worker, task, outcome, **extra)
    # Status can report a heartbeat failure, but the wrapper always propagates
    # the child process's own exit code unchanged.
    return exit_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expansionrx_gpu.worker")
    parser.add_argument("--worker", type=int, choices=range(4), required=True)
    parser.add_argument("--task-file", required=True)
    parser.add_argument("--status-directory", required=True)
    parser.add_argument("worker_command", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = tuple(args.worker_command)
    if command[:1] == ("--",):
        command = command[1:]
    if not command:
        raise ValueError("worker command is required after --")
    task = _read_development_task(args.task_file)
    return run_worker_command(
        STATIC_WORKERS[args.worker], task, args.status_directory, command
    )


if __name__ == "__main__":
    raise SystemExit(main())
