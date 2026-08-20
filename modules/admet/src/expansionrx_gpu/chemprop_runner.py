"""Write-once execution of one prepared Chemprop development member.

The public entry point accepts only a directory produced by
``chemprop_prepare_task``.  It does not accept arbitrary data, descriptor,
label, checkpoint, or output paths.  The preparation task and both success
ledgers are fully revalidated before Chemprop is allowed to run.

Chemprop CLI assumptions are isolated in :class:`Chemprop224CLI`.  This keeps
the small surface that may need adjustment after inspecting ``chemprop
train --help`` and ``chemprop predict --help`` on the GPU host in one place.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from . import development as development_module
from . import training_tasks as training_tasks_module
from .models import (
    CHEMPROP_REQUIRED_VERSION,
    ENDPOINTS,
    FINAL_ENSEMBLE_SEEDS,
)


DEVELOPMENT_SCHEMA = "expansionrx_gpu.development_task.v1"
RUNNER_SCHEMA = "expansionrx_gpu.training_task_runner.v1"
TRAINING_KIND = "chemprop_development_member"
TRAIN_ROWS = 5_326
PUBLIC_VALIDATION_ROWS = 2_282
PUBLIC_VALIDATION_OBSERVED = {"LogD": 2_270, "KSOL": 2_170}
SOURCE_FILES = {
    "chemprop_command.json",
    "chemprop_data.csv",
    "descriptor_features.csv",
    "descriptors.npz",
    "preprocessor.joblib",
    "public_validation_data.csv",
    "public_validation_descriptors.npz",
    "runner_task.json",
    "success.json",
    "task.json",
}
ROOT_TRAINING_FILES = {
    "training_success.json",
    "training_task.json",
    "validation_predictions.csv",
}
CLI_ASSUMPTIONS = {
    "chemprop_version": CHEMPROP_REQUIRED_VERSION,
    "train_subcommand": "chemprop train",
    "predict_subcommand": "chemprop predict",
    "train_output_model": "model_0/best.pt",
    "train_split_flag": "--splits-column",
    "predict_input_flag": "--test-path",
    "predict_model_flag": "--model-paths",
    "predict_output_flag": "--preds-path",
    "descriptor_flag": "--descriptors-path",
    "smiles_flag": "--smiles-columns",
    "single_task_policy": {
        "ensemble_size": 1,
        "num_replicates": 1,
    },
}
PUBLIC_VALIDATION_REPLAY_CONTRACT = "deferred_to_formal_route"


CommandRunner = Callable[..., Any]
VersionResolver = Callable[[str], str]
PredictionParser = Callable[[Path], pd.DataFrame]
CheckpointEpochReader = Callable[[Path], int]


@dataclass(frozen=True)
class ChempropCommands:
    """The two commands for one isolated execution attempt."""

    train: tuple[str, ...]
    predict: tuple[str, ...]


@dataclass(frozen=True)
class PreparedChemprop:
    """Validated, ledger-backed inputs for one development member."""

    root: Path
    task: Mapping[str, Any]
    runner_task: Mapping[str, Any]
    command_contract: Mapping[str, Any]
    full_data: pd.DataFrame
    public_validation_data: pd.DataFrame
    full_descriptors: np.ndarray
    public_validation_descriptors: np.ndarray
    training_content_hash: str
    training_task: Mapping[str, Any]


@dataclass(frozen=True)
class ChempropExecutionResult:
    """A newly completed or exactly reused development member."""

    root: Path
    training_content_hash: str
    checkpoint: Path
    predictions: Path
    reused: bool


@dataclass(frozen=True)
class ActiveReservation:
    """An inode- and content-bound exclusive execution reservation."""

    path: Path
    inode: int
    payload: bytes


class Chemprop224CLI:
    """Render the only version-sensitive CLI calls made by this module.

    The renderer starts from the preparation command, replaces only its
    ledger-backed paths, and pins a single model and a single replicate.
    ``best.pt`` is the Chemprop 2.2.4 serialized best-validation model used
    for the separate prediction call.
    """

    @staticmethod
    def render_train(
        prepared_argv: Sequence[object],
        *,
        data_path: Path,
        descriptors_path: Path,
        output_dir: Path,
    ) -> tuple[str, ...]:
        argv = tuple(str(value) for value in prepared_argv)
        if argv[:2] != ("chemprop", "train"):
            raise ValueError("prepared argv must begin with 'chemprop train'")
        _require_option_values(argv, "--target-columns", ENDPOINTS)
        _require_option_values(argv, "--splits-column", ("split",))
        if argv.count("--no-descriptor-scaling") != 1:
            raise ValueError(
                "prepared train command must disable Chemprop descriptor "
                "scaling exactly once"
            )
        for forbidden in (
            "--checkpoint",
            "--model-frzn",
            "--from-foundation",
            "--splits-file",
            "--config-path",
            "--atom-features-path",
            "--atom-descriptors-path",
            "--bond-features-path",
            "--bond-descriptors-path",
            "--constraints-path",
        ):
            if forbidden in argv:
                raise ValueError(f"prepared train command contains {forbidden}")
        rendered = list(argv)
        _replace_single_option(rendered, "--data-path", data_path)
        _replace_single_option(rendered, "--descriptors-path", descriptors_path)
        _replace_single_option(rendered, "--output-dir", output_dir)
        _pin_single_option(rendered, "--smiles-columns", "SMILES")
        _pin_single_option(rendered, "--ensemble-size", "1")
        _pin_single_option(rendered, "--num-replicates", "1")
        return tuple(rendered)

    @staticmethod
    def render_predict(
        *,
        test_path: Path,
        descriptors_path: Path,
        checkpoint: Path,
        predictions_path: Path,
    ) -> tuple[str, ...]:
        return (
            "chemprop",
            "predict",
            "--test-path",
            str(test_path),
            "--descriptors-path",
            str(descriptors_path),
            "--no-descriptor-scaling",
            "--model-paths",
            str(checkpoint),
            "--preds-path",
            str(predictions_path),
            "--smiles-columns",
            "SMILES",
            "--accelerator",
            "gpu",
            "--devices",
            "1",
            "--num-workers",
            "0",
        )


def parse_chemprop_224_predictions(path: Path) -> pd.DataFrame:
    """Read the CSV format emitted by ``chemprop predict`` in v2.2.4."""

    try:
        return pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError(f"cannot parse Chemprop predictions {path}: {exc}") from exc


def read_lightning_checkpoint_epoch(path: Path) -> int:
    """Read the trusted 0-based epoch stored in one Lightning checkpoint."""

    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "reading the selected Chemprop checkpoint requires torch"
        ) from exc
    value = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )
    if not isinstance(value, Mapping):
        raise ValueError("Lightning checkpoint root must be a mapping")
    epoch = value.get("epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise ValueError("Lightning checkpoint epoch must be a strict integer")
    return epoch


def run_chemprop_development(
    prepared_dir: str | Path,
    *,
    command_runner: CommandRunner | None = None,
    version_resolver: VersionResolver | None = None,
    prediction_parser: PredictionParser | None = None,
    checkpoint_epoch_reader: CheckpointEpochReader | None = None,
) -> ChempropExecutionResult:
    """Run exactly one prepared Chemprop train-then-predict development member.

    No campaign stage is started after prediction.  A failed call creates one
    immutable ``model/attempts/*.json`` record and never creates
    ``training_success.json``.  A valid existing training success is reused
    only after its complete file ledger is revalidated.
    """

    root = _development_path(prepared_dir)
    prepared = _validate_prepared_directory(root)
    if (root / "training_success.json").is_file():
        if (root / "model" / "active_reservation.json").is_file():
            raise FileExistsError(
                "Chemprop success is still being committed by an active attempt"
            )
        checkpoint = _validate_existing_training_success(prepared)
        return ChempropExecutionResult(
            root=root,
            training_content_hash=prepared.training_content_hash,
            checkpoint=checkpoint,
            predictions=root / "validation_predictions.csv",
            reused=True,
        )
    _reject_incomplete_root_outputs(root)

    runner = command_runner or subprocess.run
    resolve_version = version_resolver or importlib.metadata.version
    parse_predictions = prediction_parser or parse_chemprop_224_predictions
    read_checkpoint_epoch = (
        checkpoint_epoch_reader or read_lightning_checkpoint_epoch
    )
    attempt_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        + "-"
        + uuid4().hex
    )
    started = datetime.now(timezone.utc).isoformat()
    observed_version: str | None = None
    commands: ChempropCommands | None = None
    train_result: Any = None
    predict_result: Any = None
    owned_paths: list[Path] = []
    reservation = _acquire_reservation(
        root,
        attempt_id=attempt_id,
        training_content_hash=prepared.training_content_hash,
        started_utc=started,
    )
    # Another worker can finish between this call's initial checks and its
    # O_EXCL acquisition.  Re-check under the reservation before doing work.
    if (root / "training_success.json").is_file():
        _release_reservation(reservation)
        checkpoint = _validate_existing_training_success(prepared)
        return ChempropExecutionResult(
            root=root,
            training_content_hash=prepared.training_content_hash,
            checkpoint=checkpoint,
            predictions=root / "validation_predictions.csv",
            reused=True,
        )
    work_root: Path | None = None
    try:
        work_root = Path(
            tempfile.mkdtemp(
                prefix=f".{root.name}.chemprop-attempt-",
                dir=root.parent,
            )
        )
        observed_version = str(resolve_version("chemprop"))
        if observed_version != CHEMPROP_REQUIRED_VERSION:
            raise RuntimeError(
                f"Expected chemprop=={CHEMPROP_REQUIRED_VERSION}, "
                f"found {observed_version}"
            )
        _create_or_validate_training_task(
            root,
            prepared.training_task,
            prepared.training_content_hash,
        )
        work_model = work_root / "model"
        work_raw_predictions = work_root / "chemprop_raw_predictions.csv"
        train_argv = Chemprop224CLI.render_train(
            prepared.command_contract["argv"],
            data_path=root / "chemprop_data.csv",
            descriptors_path=root / "descriptors.npz",
            output_dir=work_model,
        )
        expected_checkpoint = work_model / "model_0" / "best.pt"
        predict_argv = Chemprop224CLI.render_predict(
            test_path=root / "public_validation_data.csv",
            descriptors_path=root / "public_validation_descriptors.npz",
            checkpoint=expected_checkpoint,
            predictions_path=work_raw_predictions,
        )
        commands = ChempropCommands(train=train_argv, predict=predict_argv)
        train_result = _run_command(runner, train_argv, cwd=root)
        checkpoint = _find_frozen_checkpoint(work_model)
        checkpoint_sha256 = _sha256_file(checkpoint)
        lightning_checkpoint = _find_selected_lightning_checkpoint(work_model)
        lightning_checkpoint_sha256 = _sha256_file(lightning_checkpoint)
        selected_epoch_count = _selected_epoch_count(
            lightning_checkpoint,
            train_argv=train_argv,
            epoch_reader=read_checkpoint_epoch,
        )
        predict_result = _run_command(runner, predict_argv, cwd=root)
        if (
            _sha256_file(checkpoint) != checkpoint_sha256
            or _sha256_file(lightning_checkpoint)
            != lightning_checkpoint_sha256
        ):
            raise RuntimeError("frozen checkpoint changed during prediction")
        parsed = parse_predictions(work_raw_predictions)
        validation_predictions = _standardize_predictions(prepared, parsed)

        model_destination = root / "model"
        raw_destination = model_destination / "chemprop_raw_predictions.csv"
        prediction_destination = root / "validation_predictions.csv"
        if raw_destination.exists() or prediction_destination.exists():
            raise FileExistsError("write-once Chemprop output appeared during execution")
        _commit_model_output(work_model, model_destination, owned_paths=owned_paths)
        os.rename(work_raw_predictions, raw_destination)
        owned_paths.append(raw_destination)
        _atomic_create_bytes(
            prediction_destination,
            validation_predictions.to_csv(
                index=False, lineterminator="\n"
            ).encode("utf-8"),
        )
        owned_paths.append(prediction_destination)
        final_checkpoint = model_destination / checkpoint.relative_to(work_model)
        checkpoint_files = _checkpoint_ledger(model_destination)
        if (
            _sha256_file(final_checkpoint) != checkpoint_sha256
            or not checkpoint_files
        ):
            raise RuntimeError("committed checkpoint ledger is invalid")
        _write_attempt(
            root,
            attempt_id,
            {
                "schema": RUNNER_SCHEMA,
                "kind": "chemprop_execution_attempt",
                "attempt_id": attempt_id,
                "status": "success",
                "started_utc": started,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "chemprop_version": observed_version,
                "train_argv": list(train_argv),
                "predict_argv": list(predict_argv),
                "train_returncode": _returncode(train_result),
                "predict_returncode": _returncode(predict_result),
                "frozen_checkpoint_sha256": checkpoint_sha256,
                "selected_lightning_checkpoint_sha256": (
                    lightning_checkpoint_sha256
                ),
                "selected_epoch_count": selected_epoch_count,
                "public_validation_replay": PUBLIC_VALIDATION_REPLAY_CONTRACT,
            },
        )
        success = {
            "status": "success",
            "execution": "complete",
            "content_hash": prepared.training_content_hash,
            "chemprop_version": observed_version,
            "python_version": platform.python_version(),
            "train_argv": list(train_argv),
            "predict_argv": list(predict_argv),
            "selected_epoch_count": selected_epoch_count,
            "public_validation_replay": PUBLIC_VALIDATION_REPLAY_CONTRACT,
            "selected_epoch_source": (
                lightning_checkpoint.relative_to(work_model).as_posix()
            ),
            "checkpoint_files": checkpoint_files,
            "prediction_rows": int(len(validation_predictions)),
            "prediction_rows_by_endpoint": {
                endpoint: int(
                    validation_predictions["endpoint"].astype(str).eq(endpoint).sum()
                )
                for endpoint in ENDPOINTS
            },
            "target_observed_by_endpoint": {
                endpoint: int(
                    validation_predictions.loc[
                        validation_predictions["endpoint"].astype(str).eq(endpoint),
                        "target_observed",
                    ].sum()
                )
                for endpoint in ENDPOINTS
            },
            "files": _payload_ledger(
                root,
                excluded={
                    "training_success.json",
                    "model/active_reservation.json",
                },
            ),
        }
        _atomic_create_json(root / "training_success.json", success)
        _release_reservation(reservation)
        _validate_existing_training_success(prepared)
        return ChempropExecutionResult(
            root=root,
            training_content_hash=prepared.training_content_hash,
            checkpoint=final_checkpoint,
            predictions=prediction_destination,
            reused=False,
        )
    except BaseException as exc:
        if (root / "training_success.json").is_file():
            raise
        _rollback_owned_training_outputs(owned_paths)
        failure: dict[str, Any] = {
            "schema": RUNNER_SCHEMA,
            "kind": "chemprop_execution_attempt",
            "attempt_id": attempt_id,
            "status": "failed",
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "chemprop_version": observed_version,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if commands is not None:
            failure["train_argv"] = list(commands.train)
            failure["predict_argv"] = list(commands.predict)
        if train_result is not None:
            failure["train_returncode"] = _returncode(train_result)
        if predict_result is not None:
            failure["predict_returncode"] = _returncode(predict_result)
        if isinstance(exc, subprocess.CalledProcessError):
            failed_argv = [str(value) for value in (exc.cmd or ())]
            failure["failed_argv"] = failed_argv
            failure["failed_returncode"] = int(exc.returncode)
            if commands is not None and failed_argv == list(commands.train):
                failure["train_returncode"] = int(exc.returncode)
            if commands is not None and failed_argv == list(commands.predict):
                failure["predict_returncode"] = int(exc.returncode)
        _write_attempt(root, attempt_id, failure)
        _release_reservation(reservation)
        raise
    finally:
        if work_root is not None:
            shutil.rmtree(work_root, ignore_errors=True)


def _validate_prepared_directory(root: Path) -> PreparedChemprop:
    if not root.is_dir():
        raise ValueError(f"prepared Chemprop directory does not exist: {root}")
    required = SOURCE_FILES | {"runner_success.json"}
    missing = sorted(name for name in required if not (root / name).is_file())
    if missing:
        raise ValueError(
            "Chemprop execution requires a complete chemprop_prepare_task "
            f"directory; missing={missing}"
        )

    task, scientific_hash = _validate_task(
        root / "task.json",
        schema=DEVELOPMENT_SCHEMA,
        kind="chemprop_artifacts",
    )
    if task.get("implementation_sha256") != _sha256_file(
        Path(development_module.__file__)
    ):
        raise ValueError("prepared artifacts were not made by current development.py")
    scientific_success = _read_json(root / "success.json")
    if (
        scientific_success.get("status") != "success"
        or scientific_success.get("execution") != "not_started"
        or scientific_success.get("content_hash") != scientific_hash
    ):
        raise ValueError("scientific Chemprop preparation is not complete")

    runner_task, runner_hash = _validate_task(
        root / "runner_task.json",
        schema=RUNNER_SCHEMA,
        kind="chemprop_prepare",
    )
    if runner_task.get("runner_implementation_sha256") != _sha256_file(
        Path(training_tasks_module.__file__)
    ):
        raise ValueError("prepared artifacts were not made by current training_tasks.py")
    runner_success = _read_json(root / "runner_success.json")
    if (
        runner_success.get("status") != "success"
        or runner_success.get("execution") != "not_started"
        or runner_success.get("content_hash") != runner_hash
        or runner_success.get("prepared_content_hash") != scientific_hash
    ):
        raise ValueError("runner Chemprop preparation is not complete")
    _assert_no_private_labels(
        (task, scientific_success, runner_task, runner_success),
        context=root,
    )
    _validate_prepare_ledger(root, runner_success)

    if (
        task.get("required_chemprop_version") != CHEMPROP_REQUIRED_VERSION
        or task.get("variant") not in {"full", "reduced"}
        or int(task.get("seed", -1)) not in FINAL_ENSEMBLE_SEEDS
        or task.get("assembly_manifest_sha256")
        != runner_task.get("assembly_manifest_sha256")
        or task.get("variant") != runner_task.get("feature_set")
        or int(task.get("seed", -1)) != int(runner_task.get("seed", -2))
        or tuple(task.get("drop_groups", ()))
        != tuple(runner_task.get("drop_groups", ()))
        or runner_task.get("execution") != "not_started"
    ):
        raise ValueError("scientific and runner preparation contracts disagree")

    command = _read_json(root / "chemprop_command.json")
    if (
        command.get("required_chemprop_version") != CHEMPROP_REQUIRED_VERSION
        or command.get("execution") != "not_started"
        or command.get("post_challenge_role")
        != "test_only_not_early_stopping"
        or command.get("public_validation_data_filename")
        != "public_validation_data.csv"
        or command.get("public_validation_descriptors_filename")
        != "public_validation_descriptors.npz"
        or command.get("descriptor_scaling")
        != "disabled_preprocessed_by_official_train_fitted_artifact"
        or int(command.get("public_validation_count", -1))
        != PUBLIC_VALIDATION_ROWS
        or not isinstance(command.get("argv"), list)
    ):
        raise ValueError("Chemprop command preparation contract is invalid")

    full_data = pd.read_csv(root / "chemprop_data.csv")
    public_data = pd.read_csv(root / "public_validation_data.csv")
    full_descriptors = _load_descriptor_matrix(root / "descriptors.npz")
    public_descriptors = _load_descriptor_matrix(
        root / "public_validation_descriptors.npz"
    )
    _validate_prepared_rows(
        full_data,
        public_data,
        full_descriptors,
        public_descriptors,
        command,
        root,
    )
    if (root / "preprocessor.joblib").stat().st_size == 0:
        raise ValueError("prepared Chemprop preprocessor artifact is empty")
    features = pd.read_csv(root / "descriptor_features.csv")
    if (
        list(features.columns) != ["feature_name", "family"]
        or len(features) != full_descriptors.shape[1]
        or features["feature_name"].astype(str).duplicated().any()
        or any(_is_shadow_name(value) for value in features["feature_name"])
    ):
        raise ValueError("prepared descriptor feature ledger is invalid")

    training_task = {
        "schema": RUNNER_SCHEMA,
        "kind": TRAINING_KIND,
        "runner_implementation_sha256": _sha256_file(Path(__file__)),
        "assembly_manifest_sha256": runner_task["assembly_manifest_sha256"],
        "feature_set": runner_task["feature_set"],
        "seed": int(runner_task["seed"]),
        "accepted_group_gate": runner_task.get("accepted_group_gate"),
        "drop_groups": list(runner_task.get("drop_groups", ())),
        "endpoints": list(ENDPOINTS),
        "required_chemprop_version": CHEMPROP_REQUIRED_VERSION,
        "prepared_scientific_content_hash": scientific_hash,
        "prepared_runner_content_hash": runner_hash,
        "prepared_runner_success_sha256": _sha256_file(
            root / "runner_success.json"
        ),
        "cli_assumptions": CLI_ASSUMPTIONS,
        "early_stopping_source": "official_train_internal_val_only",
        "official_train_rows": TRAIN_ROWS,
        "post_challenge_role": "test_only_not_early_stopping",
        "post_challenge_rows": PUBLIC_VALIDATION_ROWS,
    }
    training_hash = _content_hash(training_task)
    return PreparedChemprop(
        root=root,
        task=task,
        runner_task=runner_task,
        command_contract=command,
        full_data=full_data,
        public_validation_data=public_data,
        full_descriptors=full_descriptors,
        public_validation_descriptors=public_descriptors,
        training_content_hash=training_hash,
        training_task={**training_task, "content_hash": training_hash},
    )


def _validate_prepared_rows(
    full: pd.DataFrame,
    public: pd.DataFrame,
    full_descriptors: np.ndarray,
    public_descriptors: np.ndarray,
    command: Mapping[str, Any],
    root: Path,
) -> None:
    required = {"Molecule Name", "SMILES", "LogD", "KSOL", "split"}
    if not required.issubset(full):
        raise ValueError(f"prepared Chemprop data columns are incomplete: {root}")
    if list(public.columns) != ["Molecule Name", "SMILES"]:
        raise ValueError("public-validation prediction input must be label-free")
    ids = full["Molecule Name"].astype(str)
    if ids.str.len().eq(0).any() or ids.duplicated().any():
        raise ValueError("prepared Chemprop molecule IDs must be unique and nonempty")
    split = full["split"].astype(str)
    if set(split) != {"train", "val", "test"}:
        raise ValueError("prepared Chemprop split roles are invalid")
    split_counts = {
        str(key): int(value)
        for key, value in split.value_counts().sort_index().items()
    }
    if (
        split_counts.get("train", 0) + split_counts.get("val", 0) != TRAIN_ROWS
        or split_counts.get("train", 0) == 0
        or split_counts.get("val", 0) == 0
        or split_counts.get("test", 0) != PUBLIC_VALIDATION_ROWS
        or command.get("split_counts") != split_counts
    ):
        raise ValueError(
            "Chemprop splits must contain 5,326 internal train/val rows and "
            "2,282 post-challenge test-only rows"
        )
    test = full.loc[split.eq("test")].reset_index(drop=True)
    public_ids = public["Molecule Name"].astype(str)
    if (
        len(public) != PUBLIC_VALIDATION_ROWS
        or public_ids.duplicated().any()
        or tuple(public_ids) != tuple(test["Molecule Name"].astype(str))
        or tuple(public["SMILES"].astype(str)) != tuple(test["SMILES"].astype(str))
    ):
        raise ValueError("public-validation CSV is not aligned to test-only rows")
    if (
        full_descriptors.ndim != 2
        or full_descriptors.shape[0] != len(full)
        or public_descriptors.shape
        != (PUBLIC_VALIDATION_ROWS, full_descriptors.shape[1])
        or not np.isfinite(full_descriptors).all()
        or not np.isfinite(public_descriptors).all()
        or not np.array_equal(
            public_descriptors,
            full_descriptors[split.eq("test").to_numpy()],
        )
        or int(command.get("descriptor_feature_count", -1))
        != full_descriptors.shape[1]
    ):
        raise ValueError("public-validation descriptors are not a finite aligned subset")
    for endpoint, expected in PUBLIC_VALIDATION_OBSERVED.items():
        values = pd.to_numeric(test[endpoint], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(values)
        if int(finite.sum()) != expected:
            raise ValueError(
                f"{endpoint} test targets must have exactly {expected} observed values"
            )


def _standardize_predictions(
    prepared: PreparedChemprop, parsed: pd.DataFrame
) -> pd.DataFrame:
    required = {"Molecule Name", *ENDPOINTS}
    if not required.issubset(parsed):
        raise ValueError(
            "Chemprop prediction parser must return Molecule Name, LogD, and KSOL"
        )
    ids = parsed["Molecule Name"].astype(str)
    expected_ids = prepared.public_validation_data["Molecule Name"].astype(str)
    if (
        len(parsed) != PUBLIC_VALIDATION_ROWS
        or ids.duplicated().any()
        or tuple(ids) != tuple(expected_ids)
    ):
        raise ValueError("Chemprop predictions do not cover test-only IDs in order")
    test = prepared.full_data.loc[
        prepared.full_data["split"].astype(str).eq("test")
    ].reset_index(drop=True)
    blocks: list[pd.DataFrame] = []
    for endpoint in ENDPOINTS:
        predictions = pd.to_numeric(parsed[endpoint], errors="coerce").to_numpy(
            dtype=float
        )
        targets = pd.to_numeric(test[endpoint], errors="coerce").to_numpy(dtype=float)
        observed = np.isfinite(targets)
        if not np.isfinite(predictions).all():
            raise ValueError(f"{endpoint} predictions must all be finite")
        if int(observed.sum()) != PUBLIC_VALIDATION_OBSERVED[endpoint]:
            raise ValueError(f"{endpoint} observed target count changed")
        blocks.append(
            pd.DataFrame(
                {
                    "Molecule Name": ids.to_numpy(),
                    "endpoint": endpoint,
                    "target": targets,
                    "prediction": predictions,
                    "target_observed": observed,
                }
            )
        )
    result = pd.concat(blocks, ignore_index=True)
    if len(result) != PUBLIC_VALIDATION_ROWS * len(ENDPOINTS):
        raise RuntimeError("standardized prediction grid is incomplete")
    return result.loc[
        :,
        [
            "Molecule Name",
            "endpoint",
            "target",
            "prediction",
            "target_observed",
        ],
    ]


def _validate_existing_training_success(prepared: PreparedChemprop) -> Path:
    root = prepared.root
    training_task, training_hash = _validate_task(
        root / "training_task.json",
        schema=RUNNER_SCHEMA,
        kind=TRAINING_KIND,
    )
    if training_hash != prepared.training_content_hash or training_task != dict(
        prepared.training_task
    ):
        raise ValueError("training task does not match the prepared artifacts")
    success = _read_json(root / "training_success.json")
    if (
        success.get("status") != "success"
        or success.get("execution") != "complete"
        or success.get("content_hash") != training_hash
        or success.get("chemprop_version") != CHEMPROP_REQUIRED_VERSION
        or success.get("public_validation_replay")
        != PUBLIC_VALIDATION_REPLAY_CONTRACT
    ):
        raise ValueError("Chemprop training success marker is invalid")
    selected_epoch_count = success.get("selected_epoch_count")
    maximum_epochs = _maximum_epochs(
        tuple(str(value) for value in prepared.command_contract["argv"])
    )
    if (
        isinstance(selected_epoch_count, bool)
        or not isinstance(selected_epoch_count, int)
        or not 1 <= selected_epoch_count <= maximum_epochs
    ):
        raise ValueError("training success has no valid selected_epoch_count")
    _validate_complete_ledger(
        root,
        success,
        success_name="training_success.json",
    )
    prediction_path = root / "validation_predictions.csv"
    normalized = pd.read_csv(prediction_path)
    expected_columns = [
        "Molecule Name",
        "endpoint",
        "target",
        "prediction",
        "target_observed",
    ]
    if list(normalized.columns) != expected_columns:
        raise ValueError("standardized validation prediction columns changed")
    for endpoint, observed_count in PUBLIC_VALIDATION_OBSERVED.items():
        rows = normalized.loc[normalized["endpoint"].astype(str).eq(endpoint)]
        mask = _parse_boolean(rows["target_observed"])
        predictions = pd.to_numeric(rows["prediction"], errors="coerce").to_numpy(
            dtype=float
        )
        if (
            len(rows) != PUBLIC_VALIDATION_ROWS
            or rows["Molecule Name"].astype(str).duplicated().any()
            or int(mask.sum()) != observed_count
            or not np.isfinite(predictions).all()
        ):
            raise ValueError(f"{endpoint} validation prediction coverage is invalid")
    checkpoint = root / "model" / "model_0" / "best.pt"
    selected_checkpoint = _find_selected_lightning_checkpoint(root / "model")
    selected_source = success.get("selected_epoch_source")
    if (
        not isinstance(selected_source, str)
        or selected_source
        != selected_checkpoint.relative_to(root / "model").as_posix()
    ):
        raise ValueError("training success selected checkpoint source is invalid")
    checkpoint_ledger = success.get("checkpoint_files")
    if not isinstance(checkpoint_ledger, list) or not checkpoint_ledger:
        raise ValueError("training success lacks a checkpoint ledger")
    recorded = {
        str(record.get("path")): record
        for record in checkpoint_ledger
        if isinstance(record, Mapping)
    }
    relative = checkpoint.relative_to(root).as_posix()
    selected_relative = selected_checkpoint.relative_to(root).as_posix()
    if (
        relative not in recorded
        or selected_relative not in recorded
        or not checkpoint.is_file()
        or recorded[relative].get("sha256") != _sha256_file(checkpoint)
        or recorded[selected_relative].get("sha256")
        != _sha256_file(selected_checkpoint)
    ):
        raise ValueError("frozen checkpoints are not covered by the checkpoint ledger")
    return checkpoint


def _validate_prepare_ledger(
    root: Path, runner_success: Mapping[str, Any]
) -> None:
    records = _validated_ledger_records(
        root,
        runner_success,
        context=root / "runner_success.json",
    )
    recorded_paths = set(records)
    if not SOURCE_FILES.issubset(recorded_paths):
        raise ValueError(
            "prepare success ledger lacks required source files: "
            f"{sorted(SOURCE_FILES - recorded_paths)}"
        )
    actual_source = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name != "runner_success.json"
        and not _is_training_output(path.relative_to(root))
    }
    if actual_source != recorded_paths:
        raise ValueError(
            "prepare success ledger does not cover the complete source directory"
        )


def _validate_complete_ledger(
    root: Path,
    success: Mapping[str, Any],
    *,
    success_name: str,
) -> None:
    records = _validated_ledger_records(
        root, success, context=root / success_name
    )
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.relative_to(root).as_posix() != success_name
    }
    if set(records) != actual:
        raise ValueError(
            f"{success_name} ledger is incomplete: "
            f"missing={sorted(actual - set(records))[:5]}, "
            f"extra={sorted(set(records) - actual)[:5]}"
        )


def _validated_ledger_records(
    root: Path,
    success: Mapping[str, Any],
    *,
    context: Path,
) -> dict[str, Mapping[str, Any]]:
    files = success.get("files")
    if not isinstance(files, list):
        raise ValueError(f"success file ledger is missing: {context}")
    result: dict[str, Mapping[str, Any]] = {}
    for record in files:
        if not isinstance(record, Mapping):
            raise ValueError(f"invalid file ledger record: {context}")
        relative = _safe_relative(record.get("path"), context)
        if relative in result:
            raise ValueError(f"duplicate ledger path: {relative}")
        path = root / relative
        if (
            not path.is_file()
            or record.get("sha256") != _sha256_file(path)
            or int(record.get("size_bytes", -1)) != path.stat().st_size
        ):
            raise ValueError(f"success-ledger hash mismatch: {path}")
        result[relative] = record
    return result


def _create_or_validate_training_task(
    root: Path,
    expected: Mapping[str, Any],
    expected_hash: str,
) -> None:
    path = root / "training_task.json"
    if path.is_file():
        observed, observed_hash = _validate_task(
            path, schema=RUNNER_SCHEMA, kind=TRAINING_KIND
        )
        if observed_hash != expected_hash or observed != dict(expected):
            raise FileExistsError("existing training task has different content")
        return
    _atomic_create_json(path, expected)


def _run_command(
    runner: CommandRunner,
    argv: Sequence[str],
    *,
    cwd: Path,
) -> Any:
    logical_argv = tuple(str(value) for value in argv)
    execution_argv = (
        _same_environment_chemprop_argv(logical_argv)
        if runner is subprocess.run
        else logical_argv
    )
    result = runner(
        list(execution_argv),
        cwd=str(cwd),
        check=False,
        text=True,
        capture_output=True,
    )
    if _returncode(result) != 0:
        stderr = str(getattr(result, "stderr", "") or "")
        tail = stderr[-2_000:]
        raise subprocess.CalledProcessError(
            _returncode(result),
            list(logical_argv),
            output=str(getattr(result, "stdout", "") or ""),
            stderr=tail,
        )
    return result


def _same_environment_chemprop_argv(
    argv: Sequence[str], *, python_executable: str | Path | None = None
) -> tuple[str, ...]:
    """Resolve Chemprop beside this runner's Python, independent of ``PATH``."""

    values = tuple(str(value) for value in argv)
    if not values or values[0] != "chemprop":
        return values
    python_path = Path(python_executable or sys.executable).resolve()
    entry_point = python_path.parent / "chemprop"
    if (
        entry_point.is_symlink()
        or not entry_point.is_file()
        or not os.access(entry_point, os.X_OK)
    ):
        raise RuntimeError(
            "Chemprop entry point is absent from the running Python environment"
        )
    return (str(entry_point), *values[1:])


def _find_frozen_checkpoint(model_root: Path) -> Path:
    matches = sorted(model_root.glob("model_*/best.pt"))
    if len(matches) != 1 or matches[0].relative_to(model_root).as_posix() != (
        "model_0/best.pt"
    ):
        raise RuntimeError(
            "Chemprop 2.2.4 single-task training must produce exactly "
            "model_0/best.pt"
        )
    if not matches[0].is_file() or matches[0].stat().st_size == 0:
        raise RuntimeError("Chemprop best.pt is missing or empty")
    return matches[0]


def _find_selected_lightning_checkpoint(model_root: Path) -> Path:
    checkpoint_dir = model_root / "model_0" / "checkpoints"
    matches = sorted(
        path
        for path in checkpoint_dir.glob("*.ckpt")
        if path.name != "last.ckpt"
    )
    if len(matches) != 1 or not matches[0].is_file():
        raise RuntimeError(
            "Chemprop 2.2.4 training must retain exactly one selected "
            "non-last Lightning checkpoint"
        )
    return matches[0]


def _selected_epoch_count(
    checkpoint: Path,
    *,
    train_argv: Sequence[str],
    epoch_reader: CheckpointEpochReader,
) -> int:
    maximum_epochs = _maximum_epochs(train_argv)
    epoch = epoch_reader(checkpoint)
    if isinstance(epoch, bool) or not isinstance(epoch, int):
        raise ValueError("checkpoint epoch reader must return a strict integer")
    if maximum_epochs < 1 or epoch < 0 or epoch >= maximum_epochs:
        raise ValueError(
            "selected Lightning checkpoint epoch is outside the configured "
            f"range: epoch={epoch}, epochs={maximum_epochs}"
        )
    return epoch + 1


def _maximum_epochs(train_argv: Sequence[str]) -> int:
    configured = _option_values(train_argv, "--epochs")
    if len(configured) != 1:
        raise ValueError("Chemprop train command must contain one --epochs value")
    try:
        value = int(configured[0])
    except ValueError as exc:
        raise ValueError("Chemprop --epochs must be an integer") from exc
    if value < 1:
        raise ValueError("Chemprop --epochs must be positive")
    return value


def _checkpoint_ledger(model_root: Path) -> list[dict[str, Any]]:
    root = model_root.parent
    paths = sorted(
        path
        for path in model_root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".pt", ".ckpt"}
    )
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in paths
    ]


def _commit_model_output(
    work_model: Path,
    destination: Path,
    *,
    owned_paths: list[Path],
) -> None:
    """Commit generated model entries while preserving prior attempt records."""

    destination.mkdir(exist_ok=True)
    for source in sorted(work_model.iterdir()):
        target = destination / source.name
        if target.exists():
            raise FileExistsError(f"write-once model entry already exists: {target}")
        os.rename(source, target)
        owned_paths.append(target)
    work_model.rmdir()


def _payload_ledger(
    root: Path, *, excluded: set[str] | None = None
) -> list[dict[str, Any]]:
    excluded_paths = excluded or set()
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        }
        for path in sorted(item for item in root.rglob("*") if item.is_file())
        if path.relative_to(root).as_posix() not in excluded_paths
    ]


def _reject_incomplete_root_outputs(root: Path) -> None:
    forbidden = [
        name
        for name in (
            "validation_predictions.csv",
        )
        if (root / name).exists()
    ]
    if forbidden:
        raise FileExistsError(
            "incomplete write-once Chemprop outputs already exist: "
            f"{forbidden}"
        )
    model = root / "model"
    if model.exists():
        if not model.is_dir():
            raise FileExistsError("incomplete model output is not a directory")
        unexpected = [
            path.relative_to(model).as_posix()
            for path in model.rglob("*")
            if path.is_file()
            and not (
                path.relative_to(model).as_posix().startswith("attempts/attempt_")
                and path.suffix == ".json"
            )
        ]
        if unexpected:
            raise FileExistsError(
                "incomplete model output contains non-attempt files: "
                f"{unexpected[:5]}"
            )


def _rollback_owned_training_outputs(paths: Sequence[Path]) -> None:
    """Remove only paths recorded as committed by the current reservation."""

    for path in reversed(tuple(paths)):
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()


def _write_attempt(
    root: Path, attempt_id: str, value: Mapping[str, Any]
) -> None:
    attempts = root / "model" / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    _atomic_create_json(attempts / f"attempt_{attempt_id}.json", value)


def _acquire_reservation(
    root: Path,
    *,
    attempt_id: str,
    training_content_hash: str,
    started_utc: str,
) -> ActiveReservation:
    path = root / "model" / "active_reservation.json"
    path.parent.mkdir(exist_ok=True)
    value = {
        "schema": RUNNER_SCHEMA,
        "kind": "chemprop_active_reservation",
        "attempt_id": attempt_id,
        "training_content_hash": training_content_hash,
        "started_utc": started_utc,
    }
    payload = (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(path, flags, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(
            f"Chemprop execution already has an active reservation: {path}"
        ) from exc
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        inode = path.stat().st_ino
        _fsync_directory(path.parent)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return ActiveReservation(path=path, inode=inode, payload=payload)


def _release_reservation(reservation: ActiveReservation) -> None:
    try:
        stat = reservation.path.stat()
        payload = reservation.path.read_bytes()
    except OSError as exc:
        raise RuntimeError(
            f"active reservation disappeared before release: {reservation.path}"
        ) from exc
    if stat.st_ino != reservation.inode or payload != reservation.payload:
        raise RuntimeError(
            "refusing to release an active reservation not owned by this attempt"
        )
    reservation.path.unlink()
    _fsync_directory(reservation.path.parent)


def _validate_task(
    path: Path,
    *,
    schema: str,
    kind: str,
) -> tuple[dict[str, Any], str]:
    task = _read_json(path)
    if task.get("schema") != schema or task.get("kind") != kind:
        raise ValueError(f"task schema/kind mismatch: {path}")
    observed = task.get("content_hash")
    if not _is_sha256(observed):
        raise ValueError(f"invalid task content hash: {path}")
    unsigned = {key: value for key, value in task.items() if key != "content_hash"}
    if _content_hash(unsigned) != observed:
        raise ValueError(f"task content hash mismatch: {path}")
    _assert_no_private_labels(task, context=path)
    return task, str(observed)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _load_descriptor_matrix(path: Path) -> np.ndarray:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if archive.files != ["arr_0"]:
                raise ValueError(
                    f"descriptor NPZ must contain only arr_0: {path}"
                )
            matrix = np.asarray(archive["arr_0"])
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load prepared descriptors {path}: {exc}") from exc
    if matrix.ndim != 2:
        raise ValueError(f"descriptor matrix must be two-dimensional: {path}")
    return matrix


def _replace_single_option(
    argv: list[str], flag: str, value: str | Path
) -> None:
    if len(_option_values(tuple(argv), flag)) != 1:
        raise ValueError(f"prepared command must give one value for {flag}")
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) != 1 or positions[0] + 1 >= len(argv):
        raise ValueError(f"prepared command must contain exactly one {flag}")
    index = positions[0]
    if argv[index + 1].startswith("--"):
        raise ValueError(f"prepared command has no value for {flag}")
    argv[index + 1] = str(value)


def _pin_single_option(argv: list[str], flag: str, value: str) -> None:
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) > 1:
        raise ValueError(f"prepared command repeats {flag}")
    if positions:
        index = positions[0]
        if index + 1 >= len(argv) or argv[index + 1].startswith("--"):
            raise ValueError(f"prepared command has no value for {flag}")
        values = _option_values(tuple(argv), flag)
        if values != (value,):
            raise ValueError(f"prepared command does not pin {flag}={value}")
        return
    argv.extend((flag, value))


def _require_option_values(
    argv: Sequence[str], flag: str, expected: Sequence[str]
) -> None:
    observed = _option_values(argv, flag)
    if observed != tuple(expected):
        raise ValueError(
            f"prepared command {flag} must be {tuple(expected)}, got {observed}"
        )


def _option_values(argv: Sequence[str], flag: str) -> tuple[str, ...]:
    positions = [index for index, item in enumerate(argv) if item == flag]
    if len(positions) != 1:
        raise ValueError(f"prepared command must contain exactly one {flag}")
    start = positions[0] + 1
    values: list[str] = []
    for value in argv[start:]:
        if value.startswith("--"):
            break
        values.append(str(value))
    if not values:
        raise ValueError(f"prepared command has no value for {flag}")
    return tuple(values)


def _returncode(result: Any) -> int:
    value = getattr(result, "returncode", None)
    if not isinstance(value, (int, np.integer)):
        raise TypeError("command runner must return an object with integer returncode")
    return int(value)


def _parse_boolean(values: pd.Series) -> np.ndarray:
    result: list[bool] = []
    for value in values:
        if isinstance(value, (bool, np.bool_)):
            result.append(bool(value))
            continue
        normalized = str(value).strip().lower()
        if normalized not in {"true", "false", "1", "0"}:
            raise ValueError("target_observed contains a non-boolean value")
        result.append(normalized in {"true", "1"})
    return np.asarray(result, dtype=bool)


def _development_path(value: str | Path) -> Path:
    path = Path(value)
    normalized = str(path).lower().replace("_", "-")
    if "inhouse" in normalized or "in-house" in normalized:
        raise ValueError("Chemprop development runner refuses in-house paths")
    return path


def _assert_no_private_labels(value: Any, *, context: Path) -> None:
    def walk(item: Any, key: str = "") -> None:
        normalized_key = key.lower().replace("_", "-")
        if isinstance(item, Mapping):
            for child_key, child in item.items():
                walk(child, str(child_key))
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                walk(child, key)
            return
        text = str(item).lower().replace("_", "-")
        if "inhouse" in text or "in-house" in text:
            raise ValueError(f"{context} references forbidden in-house data")
        if "label" in normalized_key and (
            "path" in normalized_key or "file" in normalized_key
        ):
            raise ValueError(f"{context} references a forbidden label path")

    walk(value)


def _is_training_output(relative: Path) -> bool:
    normalized = relative.as_posix()
    return (
        normalized in ROOT_TRAINING_FILES
        or normalized.startswith("attempts/")
        or normalized.startswith("model/")
    )


def _is_shadow_name(value: object) -> bool:
    name = str(value).strip().lower()
    return name.startswith(("shadow__", "noise__")) or "__shadow_" in name


def _safe_relative(value: Any, context: Path) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"invalid ledger path: {context}")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe ledger path {value}: {context}")
    return relative.as_posix()


def _content_hash(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return sha256(payload).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_create_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")
    _atomic_create_bytes(path, payload)


def _atomic_create_bytes(path: Path, payload: bytes) -> None:
    if path.exists():
        raise FileExistsError(f"write-once output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.tmp-",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _fsync_directory(path: Path) -> None:
    """Best-effort directory-entry durability for write-once markers."""

    descriptor = os.open(path, os.O_RDONLY)
    try:
        try:
            os.fsync(descriptor)
        except OSError:
            # Darwin filesystems may reject fsync on directory descriptors.
            pass
    finally:
        os.close(descriptor)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute one ledger-backed Chemprop development member"
    )
    subparsers = parser.add_subparsers(dest="stage", required=True)
    train = subparsers.add_parser(
        "train-development",
        help="train and predict one prepared development member",
    )
    train.add_argument(
        "--prepared-dir",
        required=True,
        help="Directory produced by expansionrx_gpu.training_tasks chemprop-prepare",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage != "train-development":
        raise RuntimeError(f"unsupported Chemprop runner stage: {args.stage}")
    result = run_chemprop_development(args.prepared_dir)
    print(
        json.dumps(
            {
                "root": str(result.root.resolve()),
                "training_content_hash": result.training_content_hash,
                "checkpoint": str(result.checkpoint.resolve()),
                "predictions": str(result.predictions.resolve()),
                "reused": result.reused,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
