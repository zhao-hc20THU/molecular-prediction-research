"""Small, explicit command-line orchestration for the development workflow.

The CLI deliberately has no scheduler or automatic stage transitions.  A
launch command starts exactly one existing JSON task and one supplied worker
command.  In-house labels are accepted only by ``evaluate-inhouse``, which
consumes a verified frozen-route output and never starts training.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

COMMANDS = (
    "status-pass1",
    "build-pass1-snapshot",
    "launch-gpu-development",
    "status-training",
    "resume-failed",
    "freeze-development",
    "evaluate-inhouse",
)


def _add_launch_arguments(parser: argparse.ArgumentParser) -> None:
    # These are intentionally not argparse-required so the public command
    # names remain introspectable in isolation.  Handlers fail before doing
    # work when an operational argument is absent.
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--model-kind", choices=("xgboost", "chemprop"))
    parser.add_argument("--task-file")
    parser.add_argument("--status-directory", "--status-dir", dest="status_directory")
    parser.add_argument("--cwd")
    parser.add_argument("--supervision-log")
    parser.add_argument("--stdout-log")
    parser.add_argument("--stderr-log")
    parser.add_argument("worker_command", nargs=argparse.REMAINDER)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="expansionrx-gpu")
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_pass1 = subparsers.add_parser(
        "status-pass1", help="verify an assembled Pass1 development snapshot"
    )
    status_pass1.add_argument(
        "--snapshot-dir", "--snapshot", "--assembly-dir", dest="snapshot_dir"
    )
    status_pass1.add_argument("--verify-sources", action="store_true")

    build = subparsers.add_parser(
        "build-pass1-snapshot", help="assemble one write-once Pass1 snapshot"
    )
    build.add_argument(
        "--unique-compute-manifest",
        "--unique-compute-manifest-csv",
        dest="unique_compute_manifest",
    )
    build.add_argument("--fast-descriptor-csv")
    build.add_argument("--pass1-run-root")
    build.add_argument("--output-dir")

    launch = subparsers.add_parser(
        "launch-gpu-development", help="manually launch exactly one development task"
    )
    _add_launch_arguments(launch)

    status = subparsers.add_parser(
        "status-training", help="read worker status without changing it"
    )
    status.add_argument("--status-directory", "--status-dir", dest="status_directory")
    status.add_argument("--task-file")
    status.add_argument("--heartbeat-timeout-seconds", type=int, default=900)

    resume = subparsers.add_parser(
        "resume-failed",
        help="list matching failures, or explicitly restart one matching failure",
    )
    _add_launch_arguments(resume)

    freeze = subparsers.add_parser(
        "freeze-development",
        help="freeze the complete four-variant, shadow-free development grid",
    )
    freeze.add_argument(
        "--variant-dir",
        action="append",
        dest="variant_dirs",
        default=[],
        metavar="NAME=PATH",
    )
    freeze.add_argument("--accepted-groups")
    freeze.add_argument("--output-manifest", "--manifest", dest="output_manifest")

    evaluate = subparsers.add_parser(
        "evaluate-inhouse", help="perform the review-gated one-time evaluation"
    )
    evaluate.add_argument("--xgboost-full-predictions")
    evaluate.add_argument("--xgboost-reduced-predictions")
    evaluate.add_argument("--chemprop-full-predictions")
    evaluate.add_argument("--chemprop-reduced-predictions")
    evaluate.add_argument("--frozen-route-output")
    evaluate.add_argument("--feature-snapshot", dest="feature_snapshot")
    evaluate.add_argument("--labels-path")
    evaluate.add_argument("--review-gate-path")
    evaluate.add_argument("--freeze-manifest", required=True)
    evaluate.add_argument("--output-directory")
    evaluate.add_argument("--consumption-marker")
    evaluate.add_argument("--n-bootstrap", type=int, default=2_000)
    evaluate.add_argument("--seed", type=int, default=20_260_730)
    return parser


def _required(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *names: str
) -> None:
    missing = [
        name.replace("_", "-")
        for name in names
        if getattr(args, name, None) in (None, "", [])
    ]
    if missing:
        parser.error(
            "missing required argument(s): "
            + ", ".join(f"--{name}" for name in missing)
        )


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def _read_json_object(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON object {source}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {source}")
    return value


def _task(path: str | Path) -> dict[str, Any]:
    return _read_json_object(path)


def _worker_command(args: argparse.Namespace) -> tuple[str, ...]:
    from .worker import validate_development_command

    command = tuple(str(part) for part in args.worker_command)
    if command[:1] == ("--",):
        command = command[1:]
    if not command:
        raise ValueError("an explicit worker command is required after --")
    return validate_development_command(command)


def _wrapper_command(
    args: argparse.Namespace, command: Sequence[str]
) -> tuple[str, ...]:
    return (
        sys.executable,
        "-m",
        "expansionrx_gpu.worker",
        "--worker",
        str(args.worker),
        "--task-file",
        str(args.task_file),
        "--status-directory",
        str(args.status_directory),
        "--",
        *(str(part) for part in command),
    )


def _launch_one(args: argparse.Namespace, *, resume: bool) -> int:
    from .runtime import (
        CHEMPROP_NUM_WORKERS,
        STATIC_WORKERS,
        WorkerLaunch,
        build_xgboost_worker_launch,
        failed_worker_ids_for_resume,
        manual_launch_worker,
    )

    task = _task(args.task_file)
    worker = STATIC_WORKERS[args.worker]
    if resume and worker.worker_id not in failed_worker_ids_for_resume(
        args.status_directory, task
    ):
        raise ValueError("explicit resume target is not a matching failed task")
    wrapped = _wrapper_command(args, _worker_command(args))
    launch = build_xgboost_worker_launch(worker, wrapped, task)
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
    pid = manual_launch_worker(
        launch,
        task,
        args.status_directory,
        resume=resume,
        supervision_log=args.supervision_log,
        stdout_log=args.stdout_log,
        stderr_log=args.stderr_log,
        cwd=args.cwd,
    )
    _print_json(
        {
            "action": "resumed" if resume else "launched",
            "worker_id": worker.worker_id,
            "task_hash": launch.task_hash,
            "pid": pid,
        }
    )
    return 0


def _variant_mapping(values: Sequence[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        name, separator, path = str(value).partition("=")
        if not separator or not name or not path:
            raise ValueError("--variant-dir must use NAME=PATH")
        if name in result:
            raise ValueError(f"duplicate --variant-dir name: {name}")
        result[name] = path
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "status-pass1":
        _required(parser, args, "snapshot_dir")
        from .assembly import verify_pass1_development_snapshot

        result = verify_pass1_development_snapshot(
            args.snapshot_dir, verify_sources=args.verify_sources
        )
        _print_json(
            {
                "valid": True,
                "output_dir": result.output_dir,
                "manifest_sha256": result.manifest_sha256,
                "compute_count": result.compute_count,
                "model_count": result.model_count,
                "compute_only_count": result.compute_only_count,
            }
        )
        return 0

    if args.command == "build-pass1-snapshot":
        _required(
            parser,
            args,
            "unique_compute_manifest",
            "fast_descriptor_csv",
            "pass1_run_root",
            "output_dir",
        )
        from .assembly import assemble_pass1_development_snapshot

        result = assemble_pass1_development_snapshot(
            args.unique_compute_manifest,
            args.fast_descriptor_csv,
            args.pass1_run_root,
            args.output_dir,
            strict_counts=True,
        )
        _print_json(
            {
                "output_dir": result.output_dir,
                "manifest_sha256": result.manifest_sha256,
                "compute_count": result.compute_count,
                "model_count": result.model_count,
                "compute_only_count": result.compute_only_count,
            }
        )
        return 0

    if args.command == "launch-gpu-development":
        _required(parser, args, "worker", "model_kind", "task_file", "status_directory")
        return _launch_one(args, resume=False)

    if args.command == "status-training":
        _required(parser, args, "status_directory")
        from .monitor import aggregate_status

        task = _task(args.task_file) if args.task_file else None
        _print_json(
            aggregate_status(
                args.status_directory,
                task,
                heartbeat_timeout_seconds=args.heartbeat_timeout_seconds,
            )
        )
        return 0

    if args.command == "resume-failed":
        _required(parser, args, "task_file", "status_directory")
        from .runtime import failed_worker_ids_for_resume

        task = _task(args.task_file)
        failed = failed_worker_ids_for_resume(args.status_directory, task)
        if args.worker is None:
            _print_json({"failed_worker_ids": list(failed)})
            return 0
        _required(parser, args, "model_kind")
        if args.worker not in failed:
            raise ValueError("explicit resume target is not a matching failed task")
        return _launch_one(args, resume=True)

    if args.command == "freeze-development":
        _required(
            parser,
            args,
            "variant_dirs",
            "accepted_groups",
            "output_manifest",
        )
        from .training_tasks import freeze_development_task

        frozen = freeze_development_task(
            _variant_mapping(args.variant_dirs),
            args.accepted_groups,
            args.output_manifest,
        )
        _print_json(
            {
                "output_manifest": str(Path(args.output_manifest)),
                "manifest_sha256": frozen.manifest_sha256,
                "variant_count": 4,
                "reused": frozen.reused,
            }
        )
        return 0

    if args.command == "evaluate-inhouse":
        _required(
            parser,
            args,
            "frozen_route_output",
            "feature_snapshot",
            "labels_path",
            "freeze_manifest",
            "output_directory",
        )
        legacy_predictions = {
            "xgboost_full": args.xgboost_full_predictions,
            "xgboost_reduced": args.xgboost_reduced_predictions,
            "chemprop_full": args.chemprop_full_predictions,
            "chemprop_reduced": args.chemprop_reduced_predictions,
        }
        if any(value not in (None, "") for value in legacy_predictions.values()):
            parser.error(
                "individual prediction CSV arguments are forbidden; "
                "use --frozen-route-output"
            )
        from .evaluation import evaluate_inhouse_once

        result = evaluate_inhouse_once(
            frozen_route_output=args.frozen_route_output,
            feature_snapshot_dir=args.feature_snapshot,
            labels_path=args.labels_path,
            review_gate_path=args.review_gate_path,
            freeze_manifest_path=args.freeze_manifest,
            output_directory=args.output_directory,
            consumption_marker=args.consumption_marker,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
        _print_json(
            {
                "output_directory": result.output_directory,
                "metrics_path": result.metrics_path,
                "predictions_path": result.predictions_path,
                "consumption_marker": result.consumption_marker,
                "run_sha256": result.run_sha256,
            }
        )
        return 0

    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
