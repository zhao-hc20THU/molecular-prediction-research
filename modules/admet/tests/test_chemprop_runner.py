from __future__ import annotations

from hashlib import sha256
import inspect
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

import expansionrx_gpu.chemprop_runner as runner_module
from expansionrx_gpu import development, training_tasks
from expansionrx_gpu.chemprop_runner import (
    Chemprop224CLI,
    PUBLIC_VALIDATION_OBSERVED,
    PUBLIC_VALIDATION_ROWS,
    _acquire_reservation,
    _release_reservation,
    build_parser,
    run_chemprop_development,
)


def test_real_runner_resolves_chemprop_from_current_python_environment(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "env" / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python3.11"
    python.write_bytes(b"python")
    entry_point = bin_dir / "chemprop"
    entry_point.write_text("#!/bin/sh\n", encoding="ascii")
    entry_point.chmod(0o755)

    resolved = runner_module._same_environment_chemprop_argv(
        ("chemprop", "train", "--help"), python_executable=python
    )
    assert resolved == (str(entry_point), "train", "--help")
    assert runner_module._same_environment_chemprop_argv(
        ("python", "-V"), python_executable=python
    ) == ("python", "-V")

    entry_point.unlink()
    with pytest.raises(RuntimeError, match="running Python environment"):
        runner_module._same_environment_chemprop_argv(
            ("chemprop", "predict"), python_executable=python
        )


def _sha(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _content_hash(value: dict[str, object]) -> str:
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    ).hexdigest()


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _ledger(root: Path) -> list[dict[str, object]]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha(path),
        }
        for path in sorted(item for item in root.rglob("*") if item.is_file())
        if path.name != "runner_success.json"
    ]


def _prepared_fixture(root: Path) -> Path:
    root.mkdir()
    n_train = 5_326
    n_test = PUBLIC_VALIDATION_ROWS
    n = n_train + n_test
    ids = np.asarray([f"E-{index:07d}" for index in range(n)], dtype=str)
    split = np.asarray(
        ["train"] * 4_793 + ["val"] * 533 + ["test"] * n_test,
        dtype=str,
    )
    logd = np.linspace(-1.0, 4.0, n, dtype=float)
    ksol = np.linspace(0.0, 5.0, n, dtype=float)
    test_start = n_train
    logd[test_start + PUBLIC_VALIDATION_OBSERVED["LogD"] :] = np.nan
    ksol[test_start + PUBLIC_VALIDATION_OBSERVED["KSOL"] :] = np.nan
    full = pd.DataFrame(
        {
            "Molecule Name": ids,
            "SMILES": ["CCO"] * n,
            "LogD": logd,
            "KSOL": ksol,
            "split": split,
        }
    )
    full.to_csv(root / "chemprop_data.csv", index=False)
    public = full.loc[
        full["split"].eq("test"), ["Molecule Name", "SMILES"]
    ].reset_index(drop=True)
    public.to_csv(root / "public_validation_data.csv", index=False)
    descriptors = np.column_stack(
        (
            np.arange(n, dtype=np.float32) / 100.0,
            np.arange(n, dtype=np.float32) % 7,
        )
    )
    np.savez_compressed(root / "descriptors.npz", descriptors)
    np.savez_compressed(
        root / "public_validation_descriptors.npz",
        descriptors[split == "test"],
    )
    (root / "preprocessor.joblib").write_bytes(b"test-preprocessor-artifact")
    pd.DataFrame(
        {
            "feature_name": ["rdkit__a", "qm__b"],
            "family": ["RDKit", "QM"],
        }
    ).to_csv(root / "descriptor_features.csv", index=False)

    assembly_hash = "a" * 64
    scientific = {
        "schema": "expansionrx_gpu.development_task.v1",
        "kind": "chemprop_artifacts",
        "implementation_sha256": _sha(Path(development.__file__)),
        "assembly_manifest_sha256": assembly_hash,
        "variant": "full",
        "seed": 20260730,
        "drop_groups": [],
        "required_chemprop_version": "2.2.4",
        "split_policy": {
            "official_train": "deterministic_90pct_fit_10pct_early_stop",
            "post_challenge": "test_only_not_early_stopping",
            "split_seed": 20260730,
        },
    }
    scientific_hash = _content_hash(scientific)
    _write_json(
        root / "task.json",
        {**scientific, "content_hash": scientific_hash},
    )
    _write_json(
        root / "success.json",
        {
            "content_hash": scientific_hash,
            "status": "success",
            "execution": "not_started",
        },
    )
    command = [
        "chemprop",
        "train",
        "--data-path",
        str((root / "chemprop_data.csv").resolve()),
        "--descriptors-path",
        str((root / "descriptors.npz").resolve()),
        "--no-descriptor-scaling",
        "--output-dir",
        str((root / "model").resolve()),
        "--splits-column",
        "split",
        "--accelerator",
        "gpu",
        "--devices",
        "1",
        "--num-workers",
        "0",
        "--task-type",
        "regression",
        "--target-columns",
        "LogD",
        "KSOL",
        "--loss-function",
        "mae",
        "--epochs",
        "200",
        "--patience",
        "20",
    ]
    _write_json(
        root / "chemprop_command.json",
        {
            "required_chemprop_version": "2.2.4",
            "argv": command,
            "execution": "not_started",
            "graph_input": "SMILES",
            "descriptor_scaling": (
                "disabled_preprocessed_by_official_train_fitted_artifact"
            ),
            "descriptor_feature_count": descriptors.shape[1],
            "split_counts": {"test": n_test, "train": 4_793, "val": 533},
            "post_challenge_role": "test_only_not_early_stopping",
            "public_validation_data_filename": "public_validation_data.csv",
            "public_validation_descriptors_filename": (
                "public_validation_descriptors.npz"
            ),
            "public_validation_count": n_test,
        },
    )
    runner = {
        "schema": "expansionrx_gpu.training_task_runner.v1",
        "kind": "chemprop_prepare",
        "runner_implementation_sha256": _sha(Path(training_tasks.__file__)),
        "assembly_manifest_sha256": assembly_hash,
        "feature_set": "full",
        "seed": 20260730,
        "accepted_group_gate": {
            "path": None,
            "sha256": None,
            "assembly_manifest_sha256": assembly_hash,
            "accepted_groups": [],
        },
        "drop_groups": [],
        "strict_counts": True,
        "execution": "not_started",
    }
    runner_hash = _content_hash(runner)
    _write_json(
        root / "runner_task.json",
        {**runner, "content_hash": runner_hash},
    )
    _write_json(
        root / "runner_success.json",
        {
            "status": "success",
            "execution": "not_started",
            "content_hash": runner_hash,
            "prepared_content_hash": scientific_hash,
            "files": _ledger(root),
        },
    )
    return root


def _value_after(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


class FakeChemprop:
    def __init__(self, *, fail_mode: str | None = None) -> None:
        self.calls: list[list[str]] = []
        self.fail_mode = fail_mode

    def __call__(self, argv, **kwargs):
        assert kwargs["check"] is False
        assert kwargs["capture_output"] is True
        command = list(argv)
        self.calls.append(command)
        if command[:2] == ["chemprop", "train"]:
            if self.fail_mode == "train":
                return subprocess.CompletedProcess(command, 9, "", "train failed")
            model = Path(_value_after(command, "--output-dir")) / "model_0"
            model.mkdir(parents=True)
            (model / "best.pt").write_bytes(b"frozen-chemprop-2.2.4-model")
            checkpoints = model / "checkpoints"
            checkpoints.mkdir()
            (checkpoints / "best.ckpt").write_bytes(b"checkpoint")
        elif command[:2] == ["chemprop", "predict"]:
            if self.fail_mode == "predict":
                return subprocess.CompletedProcess(command, 7, "", "predict failed")
            source = pd.read_csv(_value_after(command, "--test-path"))
            source["LogD"] = np.linspace(-0.5, 0.5, len(source))
            source["KSOL"] = np.linspace(1.5, 2.5, len(source))
            source.to_csv(_value_after(command, "--preds-path"), index=False)
        else:
            raise AssertionError(f"unexpected command: {command}")
        return subprocess.CompletedProcess(command, 0, "", "")


def test_train_then_frozen_predict_writes_complete_write_once_success(
    tmp_path: Path,
) -> None:
    root = _prepared_fixture(tmp_path / "prepared")
    fake = FakeChemprop()
    parser_calls: list[Path] = []

    def injected_parser(path: Path) -> pd.DataFrame:
        parser_calls.append(path)
        return pd.read_csv(path)

    result = run_chemprop_development(
        root,
        command_runner=fake,
        version_resolver=lambda package: "2.2.4",
        prediction_parser=injected_parser,
        checkpoint_epoch_reader=lambda path: 6,
    )
    assert result.reused is False
    assert [call[:2] for call in fake.calls] == [
        ["chemprop", "train"],
        ["chemprop", "predict"],
    ]
    train, predict = fake.calls
    assert _value_after(train, "--data-path") == str(root / "chemprop_data.csv")
    assert _value_after(train, "--splits-column") == "split"
    assert _value_after(train, "--smiles-columns") == "SMILES"
    assert _value_after(train, "--ensemble-size") == "1"
    assert _value_after(train, "--num-replicates") == "1"
    assert _value_after(predict, "--test-path") == str(
        root / "public_validation_data.csv"
    )
    assert _value_after(predict, "--descriptors-path") == str(
        root / "public_validation_descriptors.npz"
    )
    assert _value_after(predict, "--model-paths").endswith(
        "/model/model_0/best.pt"
    )
    assert len(parser_calls) == 1

    predictions = pd.read_csv(root / "validation_predictions.csv")
    assert list(predictions) == [
        "Molecule Name",
        "endpoint",
        "target",
        "prediction",
        "target_observed",
    ]
    assert len(predictions) == PUBLIC_VALIDATION_ROWS * 2
    assert predictions.groupby("endpoint").size().to_dict() == {
        "KSOL": PUBLIC_VALIDATION_ROWS,
        "LogD": PUBLIC_VALIDATION_ROWS,
    }
    observed = (
        predictions.loc[predictions["target_observed"]]
        .groupby("endpoint")
        .size()
        .to_dict()
    )
    assert observed == PUBLIC_VALIDATION_OBSERVED
    success = json.loads((root / "training_success.json").read_text())
    assert success["status"] == "success"
    assert success["execution"] == "complete"
    assert success["chemprop_version"] == "2.2.4"
    assert (
        success["public_validation_replay"]
        == runner_module.PUBLIC_VALIDATION_REPLAY_CONTRACT
    )
    assert success["prediction_rows_by_endpoint"] == {
        "KSOL": PUBLIC_VALIDATION_ROWS,
        "LogD": PUBLIC_VALIDATION_ROWS,
    }
    assert success["target_observed_by_endpoint"] == PUBLIC_VALIDATION_OBSERVED
    assert success["selected_epoch_count"] == 7
    assert success["selected_epoch_source"] == (
        "model_0/checkpoints/best.ckpt"
    )
    assert any(
        record["path"] == "model/model_0/best.pt"
        for record in success["checkpoint_files"]
    )
    assert any(
        record["path"] == "preprocessor.joblib"
        for record in success["files"]
    )
    successful_attempt = json.loads(
        next((root / "model" / "attempts").glob("attempt_*.json")).read_text()
    )
    assert successful_attempt["selected_epoch_count"] == 7
    task = json.loads((root / "training_task.json").read_text())
    assert task["kind"] == "chemprop_development_member"
    assert task["early_stopping_source"] == "official_train_internal_val_only"
    assert task["post_challenge_role"] == "test_only_not_early_stopping"

    no_more_commands = FakeChemprop(fail_mode="train")
    reused = run_chemprop_development(
        root,
        command_runner=no_more_commands,
        version_resolver=lambda package: "0.0.0",
    )
    assert reused.reused is True
    assert no_more_commands.calls == []


def test_rejects_nonprepared_tampered_private_and_not_started_impostors(
    tmp_path: Path,
) -> None:
    arbitrary = tmp_path / "arbitrary"
    arbitrary.mkdir()
    pd.DataFrame({"SMILES": ["CC"]}).to_csv(arbitrary / "data.csv", index=False)
    with pytest.raises(ValueError, match="complete chemprop_prepare_task"):
        run_chemprop_development(
            arbitrary,
            command_runner=FakeChemprop(),
            version_resolver=lambda package: "2.2.4",
        )
    assert set(inspect.signature(run_chemprop_development).parameters) == {
        "prepared_dir",
        "command_runner",
        "version_resolver",
        "prediction_parser",
        "checkpoint_epoch_reader",
    }

    direct_prepare = _prepared_fixture(tmp_path / "direct_prepare")
    (direct_prepare / "runner_success.json").unlink()
    with pytest.raises(ValueError, match="runner_success.json"):
        run_chemprop_development(
            direct_prepare,
            command_runner=FakeChemprop(),
            version_resolver=lambda package: "2.2.4",
        )

    tampered = _prepared_fixture(tmp_path / "tampered")
    with (tampered / "public_validation_data.csv").open("a", encoding="utf-8") as handle:
        handle.write("forged,CC\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        run_chemprop_development(
            tampered,
            command_runner=FakeChemprop(),
            version_resolver=lambda package: "2.2.4",
        )

    impostor = _prepared_fixture(tmp_path / "impostor")
    marker = json.loads((impostor / "runner_success.json").read_text())
    marker.pop("files")
    _write_json(impostor / "runner_success.json", marker)
    with pytest.raises(ValueError, match="ledger is missing"):
        run_chemprop_development(
            impostor,
            command_runner=FakeChemprop(),
            version_resolver=lambda package: "2.2.4",
        )

    private = _prepared_fixture(tmp_path / "inhouse_labels")
    with pytest.raises(ValueError, match="in-house"):
        run_chemprop_development(
            private,
            command_runner=FakeChemprop(),
            version_resolver=lambda package: "2.2.4",
        )


def test_version_and_subprocess_failures_write_attempt_but_never_success(
    tmp_path: Path,
) -> None:
    wrong_version = _prepared_fixture(tmp_path / "wrong_version")
    fake = FakeChemprop()
    with pytest.raises(RuntimeError, match="Expected chemprop==2.2.4"):
        run_chemprop_development(
            wrong_version,
            command_runner=fake,
            version_resolver=lambda package: "2.2.3",
        )
    assert fake.calls == []
    assert not (wrong_version / "training_success.json").exists()
    attempts = sorted(
        (wrong_version / "model" / "attempts").glob("attempt_*.json")
    )
    assert len(attempts) == 1
    first_attempt_bytes = attempts[0].read_bytes()
    assert json.loads(first_attempt_bytes)["status"] == "failed"

    failed_train = _prepared_fixture(tmp_path / "failed_train")
    old_attempt = failed_train / "model" / "attempts" / "attempt_old.json"
    old_attempt.parent.mkdir(parents=True)
    old_attempt.write_bytes(b'{"status":"failed","attempt_id":"old"}\n')
    old_attempt_bytes = old_attempt.read_bytes()
    failing = FakeChemprop(fail_mode="train")
    with pytest.raises(subprocess.CalledProcessError):
        run_chemprop_development(
            failed_train,
            command_runner=failing,
            version_resolver=lambda package: "2.2.4",
        )
    assert len(failing.calls) == 1
    assert failing.calls[0][:2] == ["chemprop", "train"]
    assert not (failed_train / "training_success.json").exists()
    model_files = {
        path.relative_to(failed_train / "model").as_posix()
        for path in (failed_train / "model").rglob("*")
        if path.is_file()
    }
    assert len(model_files) == 2
    assert all(path.startswith("attempts/attempt_") for path in model_files)
    new_attempt_path = next(
        path
        for path in (failed_train / "model" / "attempts").glob("attempt_*.json")
        if path.name != "attempt_old.json"
    )
    failed_attempt = json.loads(
        new_attempt_path.read_text()
    )
    assert failed_attempt["status"] == "failed"
    assert failed_attempt["train_argv"][:2] == ["chemprop", "train"]
    assert failed_attempt["train_returncode"] == 9
    assert attempts[0].read_bytes() == first_attempt_bytes
    assert old_attempt.read_bytes() == old_attempt_bytes
    retry_runner = FakeChemprop()
    retry_result = run_chemprop_development(
        failed_train,
        command_runner=retry_runner,
        version_resolver=lambda package: "2.2.4",
        checkpoint_epoch_reader=lambda path: 11,
    )
    assert retry_result.reused is False
    assert (failed_train / "training_success.json").is_file()
    assert old_attempt.read_bytes() == old_attempt_bytes
    assert len(
        list((failed_train / "model" / "attempts").glob("attempt_*.json"))
    ) == 3

    invalid_epoch = _prepared_fixture(tmp_path / "invalid_epoch")
    trained = FakeChemprop()
    with pytest.raises(ValueError, match="outside the configured range"):
        run_chemprop_development(
            invalid_epoch,
            command_runner=trained,
            version_resolver=lambda package: "2.2.4",
            checkpoint_epoch_reader=lambda path: 200,
        )
    assert [call[:2] for call in trained.calls] == [["chemprop", "train"]]
    assert not (invalid_epoch / "training_success.json").exists()


def test_active_reservation_is_exclusive_and_released_only_by_owner(
    tmp_path: Path,
) -> None:
    root = tmp_path / "reservation"
    root.mkdir()
    first = _acquire_reservation(
        root,
        attempt_id="first",
        training_content_hash="a" * 64,
        started_utc="2026-07-30T00:00:00+00:00",
    )
    original = first.path.read_bytes()
    with pytest.raises(FileExistsError, match="active reservation"):
        _acquire_reservation(
            root,
            attempt_id="second",
            training_content_hash="a" * 64,
            started_utc="2026-07-30T00:00:01+00:00",
        )
    assert first.path.read_bytes() == original
    _release_reservation(first)
    assert not first.path.exists()
    retry = _acquire_reservation(
        root,
        attempt_id="retry",
        training_content_hash="a" * 64,
        started_utc="2026-07-30T00:00:02+00:00",
    )
    _release_reservation(retry)


def test_renderer_centralizes_224_flags_and_forbids_transfer_learning(
    tmp_path: Path,
) -> None:
    prepared = (
        "chemprop",
        "train",
        "--data-path",
        "prepared.csv",
        "--descriptors-path",
        "prepared.npz",
        "--no-descriptor-scaling",
        "--output-dir",
        "model",
        "--splits-column",
        "split",
        "--target-columns",
        "LogD",
        "KSOL",
    )
    rendered = Chemprop224CLI.render_train(
        prepared,
        data_path=tmp_path / "data.csv",
        descriptors_path=tmp_path / "descriptors.npz",
        output_dir=tmp_path / "model",
    )
    assert _value_after(list(rendered), "--smiles-columns") == "SMILES"
    assert _value_after(list(rendered), "--ensemble-size") == "1"
    assert rendered.count("--no-descriptor-scaling") == 1
    with pytest.raises(ValueError, match="--checkpoint"):
        Chemprop224CLI.render_train(
            (*prepared, "--checkpoint", "foreign.pt"),
            data_path=tmp_path / "data.csv",
            descriptors_path=tmp_path / "descriptors.npz",
            output_dir=tmp_path / "model",
        )


def test_public_cli_matches_worker_allowlisted_stage(tmp_path: Path) -> None:
    parsed = build_parser().parse_args(
        [
            "train-development",
            "--prepared-dir",
            str(tmp_path / "prepared"),
        ]
    )
    assert parsed.stage == "train-development"
    assert parsed.prepared_dir == str(tmp_path / "prepared")
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "train-development",
                "--prepared-dir",
                str(tmp_path / "prepared"),
                "--output-dir",
                str(tmp_path / "forbidden"),
            ]
        )
