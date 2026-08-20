"""Controlled post-freeze 7,608-row refit and 69-row inference.

The public execution surface accepts only the formal development freeze, the
hash-bound development assembly, the feature-only in-house snapshot, and a
write-once destination.  It deliberately has no estimator factory, command
runner, adapter, checkpoint, data-frame, or arbitrary model argument.

All inputs are verified by :func:`frozen_route.build_frozen_route_plan` before
optional ML dependencies are imported and before any training starts.  The
private backend seam exists only so that orchestration and aggregation can be
unit-tested without a GPU; the public runner always constructs
``_RealProductionBackend`` itself.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import development as _development
from . import frozen_route as _frozen_route
from . import inhouse_features as _inhouse_features
from .frozen_route import (
    ADAPTER_RESULT_SCHEMA,
    ENDPOINTS,
    EXPECTED_ASSEMBLY_ROWS,
    EXPECTED_INHOUSE_ROWS,
    FINAL_ENSEMBLE_SEEDS,
    PREDICTION_COLUMNS,
    TARGET_COLUMNS,
    VARIANTS,
    FrozenRoutePlan,
    FrozenRouteRun,
    build_frozen_route_plan,
)
from .models import (
    CHEMPROP_REQUIRED_VERSION,
    XGBOOST_REQUIRED_VERSION,
    assert_shadow_free,
    xgboost_gpu_config,
)

RUN_SCHEMA = "expansionrx_gpu.production_refit_run.v1"
MEMBER_TASK_SCHEMA = "expansionrx_gpu.production_refit_member_task.v1"
MEMBER_SUCCESS_SCHEMA = "expansionrx_gpu.production_refit_member_success.v1"
SUCCESS_SCHEMA = "expansionrx_gpu.production_refit_success.v1"
CLI_ASSUMPTIONS_SCHEMA = "expansionrx_gpu.chemprop_2_2_4_refit_cli.v1"

XGBOOST_MEMBER_COUNT = 20
CHEMPROP_MEMBER_COUNT = 10
TOTAL_MEMBER_COUNT = XGBOOST_MEMBER_COUNT + CHEMPROP_MEMBER_COUNT
ENSEMBLE_SIZE = len(FINAL_ENSEMBLE_SEEDS)
MEMBER_PREDICTION_COLUMNS = ("molecule_id", "endpoint", "prediction")
WIDE_COLUMNS = ("IHM_ID", "LogD_prediction", "KSOL_prediction")

_PLAN_NAME = "plan.json"
_RUN_NAME = "run.json"
_SUCCESS_NAME = "success.json"
_LONG_PREDICTIONS_NAME = "predictions.csv"
_WIDE_DIRECTORY = "predictions"
_MEMBERS_DIRECTORY = "members"
_MODEL_FILE_BY_FAMILY = {
    "xgboost": "model.joblib",
    "chemprop": "final_epoch.pt",
}
_NATIVE_ARTIFACT_BY_FAMILY = {
    "xgboost": "booster.ubj",
    "chemprop": "last.ckpt",
}
_NATIVE_FORMAT_BY_FAMILY = {
    "xgboost": "xgboost_booster",
    "chemprop": "chemprop_lightning_checkpoint",
}


class ProductionRefitError(RuntimeError):
    """Raised when a production refit input, model, or ledger fails closed."""


@dataclass(frozen=True)
class ProductionRefitRun:
    """A newly committed or exactly reused production refit."""

    output_dir: Path
    content_hash: str
    predictions_path: Path
    success_path: Path
    reused: bool


@dataclass(frozen=True)
class _PreparedInputs:
    """Strictly aligned data made only from the three formal inputs."""

    plan: FrozenRoutePlan
    assembly: Any
    inhouse_ids: tuple[str, ...]
    inhouse_features: pd.DataFrame
    inhouse_smiles: tuple[str, ...]


@dataclass(frozen=True)
class _MemberResult:
    """One private backend result before campaign-level aggregation."""

    variant: str
    member_key: str
    model_family: str
    predictions: pd.DataFrame
    model_relative_path: str
    native_artifact_relative_path: str
    native_artifact_format: str
    success: Mapping[str, Any]


class Chemprop224RefitCLI:
    """The complete version-sensitive Chemprop 2.2.4 CLI surface.

    A JSON split containing only ``train`` is used instead of a validation
    split.  ``--patience`` and every checkpoint/foundation-model input are
    forbidden, so the frozen epoch count is the sole stopping rule.
    """

    REQUIRED_TRAIN_FLAGS = (
        "--data-path",
        "--descriptors-path",
        "--no-descriptor-scaling",
        "--output-dir",
        "--splits-file",
        "--smiles-columns",
        "--target-columns",
        "--epochs",
        "--accelerator",
        "--devices",
        "--num-workers",
        "--ensemble-size",
        "--num-replicates",
    )
    REQUIRED_PREDICT_FLAGS = (
        "--test-path",
        "--descriptors-path",
        "--no-descriptor-scaling",
        "--model-paths",
        "--preds-path",
        "--smiles-columns",
        "--accelerator",
        "--devices",
        "--num-workers",
    )
    FORBIDDEN_TRAIN_FLAGS = (
        "--patience",
        "--splits-column",
        "--split-sizes",
        "--checkpoint",
        "--model-frzn",
        "--from-foundation",
        "--config-path",
        "--atom-features-path",
        "--atom-descriptors-path",
        "--bond-features-path",
        "--bond-descriptors-path",
        "--constraints-path",
    )

    @classmethod
    def assumptions(cls) -> Mapping[str, Any]:
        """Return the immutable real-CLI contract included in the run hash."""

        return MappingProxyType(
            {
                "schema": CLI_ASSUMPTIONS_SCHEMA,
                "chemprop_version": CHEMPROP_REQUIRED_VERSION,
                "train_subcommand": ["chemprop", "train"],
                "predict_subcommand": ["chemprop", "predict"],
                "split_contract": {
                    "format": "json",
                    "replicates": 1,
                    "keys": ["train"],
                    "train_rows": EXPECTED_ASSEMBLY_ROWS,
                    "validation_rows": 0,
                    "test_rows": 0,
                },
                "checkpoint_contract": {
                    "source_glob": "model_0/checkpoints/last.ckpt",
                    "expected_epoch_zero_based": "frozen_epochs_minus_one",
                    "saved_model": "final_epoch.pt",
                    "best_checkpoint_permitted": False,
                },
                "descriptor_scaling": False,
                "num_workers": 0,
                "ensemble_size": 1,
                "num_replicates": 1,
            }
        )

    @classmethod
    def render_train(
        cls,
        member: Mapping[str, Any],
        *,
        data_path: Path,
        descriptors_path: Path,
        split_path: Path,
        output_dir: Path,
    ) -> tuple[str, ...]:
        config = member["logical_model_config"]
        epochs = int(member["frozen_parameter"]["epochs"])
        argv = (
            "chemprop",
            "train",
            "--data-path",
            str(data_path),
            "--descriptors-path",
            str(descriptors_path),
            "--no-descriptor-scaling",
            "--output-dir",
            str(output_dir),
            "--splits-file",
            str(split_path),
            "--smiles-columns",
            "SMILES",
            "--target-columns",
            *ENDPOINTS,
            "--task-type",
            str(config["task_type"]),
            "--loss-function",
            str(config["loss_function"]),
            "--message-hidden-dim",
            str(config["message_hidden_dim"]),
            "--depth",
            str(config["depth"]),
            "--ffn-num-layers",
            str(config["ffn_num_layers"]),
            "--ffn-hidden-dim",
            str(config["ffn_hidden_dim"]),
            "--aggregation",
            str(config["aggregation"]),
            "--dropout",
            str(config["dropout"]),
            "--batch-size",
            str(config["batch_size"]),
            "--epochs",
            str(epochs),
            "--init-lr",
            str(config["init_lr"]),
            "--max-lr",
            str(config["max_lr"]),
            "--final-lr",
            str(config["final_lr"]),
            "--data-seed",
            str(member["seed"]),
            "--pytorch-seed",
            str(member["seed"]),
            "--accelerator",
            "gpu",
            "--devices",
            "1",
            "--num-workers",
            "0",
            "--ensemble-size",
            "1",
            "--num-replicates",
            "1",
        )
        cls.validate_train(argv, expected_epochs=epochs)
        return argv

    @classmethod
    def render_predict(
        cls,
        *,
        data_path: Path,
        descriptors_path: Path,
        model_path: Path,
        predictions_path: Path,
    ) -> tuple[str, ...]:
        argv = (
            "chemprop",
            "predict",
            "--test-path",
            str(data_path),
            "--descriptors-path",
            str(descriptors_path),
            "--no-descriptor-scaling",
            "--model-paths",
            str(model_path),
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
        cls.validate_predict(argv)
        return argv

    @classmethod
    def validate_train(cls, argv: Sequence[object], *, expected_epochs: int) -> None:
        values = tuple(str(item) for item in argv)
        if values[:2] != ("chemprop", "train"):
            raise ProductionRefitError("Chemprop refit must use `chemprop train`")
        _require_flags_once(values, cls.REQUIRED_TRAIN_FLAGS)
        if any(flag in values for flag in cls.FORBIDDEN_TRAIN_FLAGS):
            raise ProductionRefitError(
                "Chemprop refit command contains validation, early-stop, "
                "checkpoint, or unbound feature injection"
            )
        _require_option(values, "--target-columns", ENDPOINTS)
        _require_option(values, "--epochs", (str(expected_epochs),))
        _require_option(values, "--accelerator", ("gpu",))
        _require_option(values, "--devices", ("1",))
        _require_option(values, "--num-workers", ("0",))
        _require_option(values, "--ensemble-size", ("1",))
        _require_option(values, "--num-replicates", ("1",))

    @classmethod
    def validate_predict(cls, argv: Sequence[object]) -> None:
        values = tuple(str(item) for item in argv)
        if values[:2] != ("chemprop", "predict"):
            raise ProductionRefitError("Chemprop inference must use `chemprop predict`")
        _require_flags_once(values, cls.REQUIRED_PREDICT_FLAGS)
        _require_option(values, "--accelerator", ("gpu",))
        _require_option(values, "--devices", ("1",))
        _require_option(values, "--num-workers", ("0",))


class _RealProductionBackend:
    """The only backend constructed by the public execution entry point."""

    is_production_backend = True

    def __init__(self) -> None:
        self._xgboost: Any = None
        self._chemprop: Any = None
        self._torch: Any = None

    def preflight(self) -> Mapping[str, Any]:
        """Verify pinned packages, actual factories, CUDA, and CLI flags."""

        try:
            import chemprop
            import torch
            import xgboost
        except ImportError as exc:
            raise ProductionRefitError(
                "Production refit requires xgboost==3.2.0, chemprop==2.2.4, "
                "torch, and their GPU runtime before any member may train"
            ) from exc
        if str(xgboost.__version__) != XGBOOST_REQUIRED_VERSION:
            raise ProductionRefitError(
                f"Expected xgboost=={XGBOOST_REQUIRED_VERSION}, "
                f"found {xgboost.__version__}"
            )
        installed_chemprop = str(importlib.metadata.version("chemprop"))
        module_chemprop = str(getattr(chemprop, "__version__", installed_chemprop))
        if (
            installed_chemprop != CHEMPROP_REQUIRED_VERSION
            or module_chemprop != CHEMPROP_REQUIRED_VERSION
        ):
            raise ProductionRefitError(
                f"Expected chemprop=={CHEMPROP_REQUIRED_VERSION}, "
                f"found distribution={installed_chemprop}, module={module_chemprop}"
            )
        if not bool(torch.cuda.is_available()):
            raise ProductionRefitError("Chemprop production refit requires CUDA")
        build_info = (
            xgboost.build_info()
            if callable(getattr(xgboost, "build_info", None))
            else {}
        )
        use_cuda = str(build_info.get("USE_CUDA", "")).lower()
        if use_cuda not in {"true", "1", "on"}:
            raise ProductionRefitError("xgboost==3.2.0 was not built with CUDA")
        if xgboost.XGBRegressor.__module__ != "xgboost.sklearn":
            raise ProductionRefitError("Unexpected XGBoost sklearn factory")
        try:
            from chemprop.models import MPNN
        except (ImportError, AttributeError) as exc:
            raise ProductionRefitError(
                "chemprop==2.2.4 lacks the required chemprop.models.MPNN factory"
            ) from exc
        if not inspect.isclass(MPNN):
            raise ProductionRefitError("Chemprop MPNN factory is not a class")
        help_train = _run_command(("chemprop", "train", "--help"), cwd=Path.cwd())
        help_predict = _run_command(("chemprop", "predict", "--help"), cwd=Path.cwd())
        train_help = f"{help_train.stdout}\n{help_train.stderr}"
        predict_help = f"{help_predict.stdout}\n{help_predict.stderr}"
        for flag in Chemprop224RefitCLI.REQUIRED_TRAIN_FLAGS:
            if flag not in train_help:
                raise ProductionRefitError(
                    f"chemprop==2.2.4 train help lacks required flag {flag}"
                )
        for flag in Chemprop224RefitCLI.REQUIRED_PREDICT_FLAGS:
            if flag not in predict_help:
                raise ProductionRefitError(
                    f"chemprop==2.2.4 predict help lacks required flag {flag}"
                )
        self._xgboost = xgboost
        self._chemprop = chemprop
        self._torch = torch
        return MappingProxyType(
            {
                "backend": f"{type(self).__module__}.{type(self).__qualname__}",
                "xgboost_version": str(xgboost.__version__),
                "chemprop_version": installed_chemprop,
                "torch_version": str(torch.__version__),
                "python_version": platform.python_version(),
                "cuda_available": True,
                "xgboost_use_cuda": True,
                "cli_assumptions": dict(Chemprop224RefitCLI.assumptions()),
            }
        )

    def fit_xgboost(
        self,
        prepared: _PreparedInputs,
        member: Mapping[str, Any],
        member_root: Path,
    ) -> _MemberResult:
        xgboost = self._xgboost
        if xgboost is None:
            raise ProductionRefitError("Production backend was not preflighted")
        _require_real_preprocessor(member)
        preprocessor = joblib.load(member["preprocessing_contract"]["artifact_path"])
        if type(preprocessor) is not _development.FoldFeaturePreprocessor:
            raise ProductionRefitError(
                f"{member['member_key']} preprocessor is not the real "
                "FoldFeaturePreprocessor"
            )
        feature_names = assert_shadow_free(
            member["preprocessing_contract"]["feature_names"]
        )
        source_estimator_path = (
            Path(member["preprocessing_contract"]["artifact_path"]).parent
            / "estimator.joblib"
        )
        if not source_estimator_path.is_file() or source_estimator_path.is_symlink():
            raise ProductionRefitError(
                f"Frozen XGBoost source estimator is missing: {source_estimator_path}"
            )
        source_estimator_digest = _freeze_bound_file_digest(
            prepared.plan,
            variant=str(member["variant"]),
            path=source_estimator_path,
        )
        source_estimator = joblib.load(source_estimator_path)
        if type(source_estimator) is not xgboost.XGBRegressor:
            raise ProductionRefitError(
                f"{member['member_key']} frozen estimator is not the pinned "
                "xgboost.sklearn.XGBRegressor"
            )
        expected_source = xgboost_gpu_config(int(member["seed"]))
        _validate_exact_model_parameters(
            source_estimator.get_params(), expected_source, context="frozen XGBoost"
        )
        X_refit = _transform_exact(
            preprocessor,
            prepared.assembly.features,
            feature_names=feature_names,
            context=f"{member['member_key']} refit",
        )
        X_inhouse = _transform_exact(
            preprocessor,
            prepared.inhouse_features,
            feature_names=feature_names,
            context=f"{member['member_key']} in-house",
        )
        endpoint = str(member["endpoint"])
        target_column = TARGET_COLUMNS[endpoint]
        target = prepared.assembly.targets[target_column].to_numpy(dtype=float)
        observed = np.isfinite(target)
        if int(observed.sum()) != int(member["fit_contract"]["fit_row_count"]):
            raise ProductionRefitError(
                f"{member['member_key']} observed-label mask changed"
            )
        params = dict(member["model_config"])
        if (
            params.get("tree_method") != "hist"
            or params.get("device") != "cuda"
            or params.get("n_jobs") != 2
            or params.get("early_stopping_rounds") is not None
            or int(params.get("n_estimators", -1))
            != int(member["frozen_parameter"]["best_iteration"]) + 1
        ):
            raise ProductionRefitError(
                f"{member['member_key']} XGBoost production parameters are invalid"
            )
        estimator = xgboost.XGBRegressor(**params)
        if type(estimator) is not xgboost.XGBRegressor:
            raise ProductionRefitError("Unexpected XGBoost production factory result")
        _validate_exact_model_parameters(
            estimator.get_params(), params, context="new XGBoost"
        )
        estimator.fit(
            X_refit.loc[observed, list(feature_names)],
            target[observed],
        )
        before = np.asarray(
            estimator.predict(X_inhouse.loc[:, list(feature_names)]), dtype=float
        )
        _validate_prediction_vector(before, EXPECTED_INHOUSE_ROWS)
        model_path = member_root / _MODEL_FILE_BY_FAMILY["xgboost"]
        joblib.dump(estimator, model_path, compress=3)
        reloaded = joblib.load(model_path)
        if type(reloaded) is not xgboost.XGBRegressor:
            raise ProductionRefitError("Reloaded XGBoost model type changed")
        _validate_exact_model_parameters(
            reloaded.get_params(), params, context="reloaded XGBoost"
        )
        after = np.asarray(
            reloaded.predict(X_inhouse.loc[:, list(feature_names)]), dtype=float
        )
        if not np.array_equal(before, after):
            raise ProductionRefitError(
                f"{member['member_key']} predictions changed after joblib reload"
            )
        native_path = member_root / _NATIVE_ARTIFACT_BY_FAMILY["xgboost"]
        reloaded.get_booster().save_model(str(native_path))
        native_booster = xgboost.Booster()
        native_booster.load_model(str(native_path))
        native_after = np.asarray(
            native_booster.predict(
                xgboost.DMatrix(X_inhouse.loc[:, list(feature_names)])
            ),
            dtype=float,
        )
        if not np.array_equal(after, native_after):
            raise ProductionRefitError(
                f"{member['member_key']} predictions changed after native UBJ reload"
            )
        booster_config = str(native_booster.save_config())
        booster_runtime = _validate_booster_runtime(booster_config)
        predictions = pd.DataFrame(
            {
                "molecule_id": prepared.inhouse_ids,
                "endpoint": endpoint,
                "prediction": after,
            }
        )
        return _MemberResult(
            variant=str(member["variant"]),
            member_key=str(member["member_key"]),
            model_family="xgboost",
            predictions=predictions,
            model_relative_path=model_path.relative_to(member_root).as_posix(),
            native_artifact_relative_path=native_path.relative_to(
                member_root
            ).as_posix(),
            native_artifact_format=_NATIVE_FORMAT_BY_FAMILY["xgboost"],
            success=MappingProxyType(
                {
                    "model_type": (
                        f"{type(reloaded).__module__}.{type(reloaded).__qualname__}"
                    ),
                    "model_version": str(xgboost.__version__),
                    "model_parameters": params,
                    "source_estimator_sha256": source_estimator_digest["sha256"],
                    "booster_config_sha256": sha256(
                        booster_config.encode("utf-8")
                    ).hexdigest(),
                    "booster_runtime": booster_runtime,
                    "prediction_rows": EXPECTED_INHOUSE_ROWS,
                    "prediction_rows_by_endpoint": {endpoint: EXPECTED_INHOUSE_ROWS},
                    "reload_predictions_equal": True,
                    "native_reload_predictions_equal": True,
                    "fit_observed_rows": int(observed.sum()),
                    "nthread": 2,
                }
            ),
        )

    def fit_chemprop(
        self,
        prepared: _PreparedInputs,
        member: Mapping[str, Any],
        member_root: Path,
    ) -> _MemberResult:
        if self._chemprop is None or self._torch is None:
            raise ProductionRefitError("Production backend was not preflighted")
        _require_real_preprocessor(member)
        preprocessor = joblib.load(member["preprocessing_contract"]["artifact_path"])
        if type(preprocessor) is not _development.FoldFeaturePreprocessor:
            raise ProductionRefitError(
                f"{member['member_key']} preprocessor is not the real "
                "FoldFeaturePreprocessor"
            )
        feature_names = assert_shadow_free(
            member["preprocessing_contract"]["feature_names"]
        )
        X_refit = _transform_exact(
            preprocessor,
            prepared.assembly.features,
            feature_names=feature_names,
            context=f"{member['member_key']} refit",
        )
        X_inhouse = _transform_exact(
            preprocessor,
            prepared.inhouse_features,
            feature_names=feature_names,
            context=f"{member['member_key']} in-house",
        )
        data_path = member_root / "refit_data.csv"
        descriptors_path = member_root / "refit_descriptors.npz"
        split_path = member_root / "refit_split.json"
        inference_path = member_root / "inference_data.csv"
        inference_descriptors_path = member_root / "inference_descriptors.npz"
        output_dir = member_root / ".chemprop_training"
        raw_last_predictions = member_root / "last_checkpoint_predictions.csv"
        raw_final_predictions = member_root / "final_model_predictions.csv"

        refit_data = prepared.assembly.table.loc[
            :, ["Molecule Name", "SMILES", "LogD", "KSOL_log10_uM"]
        ].copy()
        refit_data = refit_data.rename(columns={"KSOL_log10_uM": "KSOL"})
        if tuple(refit_data["Molecule Name"].astype(str)) != tuple(
            prepared.assembly.model_ids
        ):
            raise ProductionRefitError("Chemprop refit data order changed")
        if np.isinf(refit_data.loc[:, list(ENDPOINTS)].to_numpy(dtype=float)).any():
            raise ProductionRefitError("Chemprop refit targets contain infinity")
        refit_data.to_csv(data_path, index=False, lineterminator="\n")
        np.savez_compressed(
            descriptors_path,
            X_refit.loc[:, list(feature_names)].to_numpy(dtype=np.float32),
        )
        _write_json(
            split_path,
            [
                {
                    "train": list(range(EXPECTED_ASSEMBLY_ROWS)),
                }
            ],
        )
        inference_data = pd.DataFrame(
            {
                "Molecule Name": prepared.inhouse_ids,
                "SMILES": prepared.inhouse_smiles,
            }
        )
        inference_data.to_csv(inference_path, index=False, lineterminator="\n")
        np.savez_compressed(
            inference_descriptors_path,
            X_inhouse.loc[:, list(feature_names)].to_numpy(dtype=np.float32),
        )
        epochs = int(member["frozen_parameter"]["epochs"])
        train_argv = Chemprop224RefitCLI.render_train(
            member,
            data_path=data_path,
            descriptors_path=descriptors_path,
            split_path=split_path,
            output_dir=output_dir,
        )
        _run_command(train_argv, cwd=member_root)
        last_matches = sorted(output_dir.glob("model_*/checkpoints/last.ckpt"))
        if len(last_matches) != 1 or last_matches[0].as_posix().endswith("best.ckpt"):
            raise ProductionRefitError(
                f"{member['member_key']} must produce exactly one last.ckpt"
            )
        training_last = last_matches[0]
        checkpoint = self._torch.load(
            training_last, map_location="cpu", weights_only=False
        )
        if (
            not isinstance(checkpoint, Mapping)
            or isinstance(checkpoint.get("epoch"), bool)
            or checkpoint.get("epoch") != epochs - 1
        ):
            raise ProductionRefitError(
                f"{member['member_key']} last.ckpt is not frozen final epoch "
                f"{epochs - 1}"
            )
        last_path = member_root / "last.ckpt"
        shutil.copy2(training_last, last_path)
        last_predict_argv = Chemprop224RefitCLI.render_predict(
            data_path=inference_path,
            descriptors_path=inference_descriptors_path,
            model_path=last_path,
            predictions_path=raw_last_predictions,
        )
        _run_command(last_predict_argv, cwd=member_root)
        final_path = member_root / _MODEL_FILE_BY_FAMILY["chemprop"]
        model_type = self._convert_last_checkpoint(last_path, final_path)
        final_predict_argv = Chemprop224RefitCLI.render_predict(
            data_path=inference_path,
            descriptors_path=inference_descriptors_path,
            model_path=final_path,
            predictions_path=raw_final_predictions,
        )
        _run_command(final_predict_argv, cwd=member_root)
        last_values = _parse_chemprop_predictions(
            raw_last_predictions,
            expected_rows=EXPECTED_INHOUSE_ROWS,
            allow_generic_checkpoint_columns=True,
        )
        final_values = _parse_chemprop_predictions(
            raw_final_predictions, expected_rows=EXPECTED_INHOUSE_ROWS
        )
        if not np.array_equal(last_values, final_values):
            raise ProductionRefitError(
                f"{member['member_key']} predictions changed after last.ckpt "
                "conversion/reload"
            )
        shutil.rmtree(output_dir)
        predictions = pd.DataFrame(
            [
                {
                    "molecule_id": molecule_id,
                    "endpoint": endpoint,
                    "prediction": float(final_values[row, column]),
                }
                for row, molecule_id in enumerate(prepared.inhouse_ids)
                for column, endpoint in enumerate(ENDPOINTS)
            ]
        )
        observed = {
            endpoint: int(
                np.isfinite(
                    prepared.assembly.targets[TARGET_COLUMNS[endpoint]].to_numpy(
                        dtype=float
                    )
                ).sum()
            )
            for endpoint in ENDPOINTS
        }
        if observed != dict(member["fit_contract"]["observed_target_counts"]):
            raise ProductionRefitError(
                f"{member['member_key']} masked target counts changed"
            )
        return _MemberResult(
            variant=str(member["variant"]),
            member_key=str(member["member_key"]),
            model_family="chemprop",
            predictions=predictions,
            model_relative_path=final_path.relative_to(member_root).as_posix(),
            native_artifact_relative_path=last_path.relative_to(member_root).as_posix(),
            native_artifact_format=_NATIVE_FORMAT_BY_FAMILY["chemprop"],
            success=MappingProxyType(
                {
                    "model_type": model_type,
                    "model_version": CHEMPROP_REQUIRED_VERSION,
                    "model_parameters": dict(member["logical_model_config"]),
                    "selected_epoch_count": epochs,
                    "selected_checkpoint": "last.ckpt",
                    "best_checkpoint_permitted": False,
                    "selection_validation_generated": False,
                    "descriptor_scaling": False,
                    "num_workers": 0,
                    "prediction_rows": EXPECTED_INHOUSE_ROWS * len(ENDPOINTS),
                    "prediction_rows_by_endpoint": {
                        endpoint: EXPECTED_INHOUSE_ROWS for endpoint in ENDPOINTS
                    },
                    "reload_predictions_equal": True,
                    "observed_target_counts": observed,
                    "train_argv": _normalize_member_argv(
                        train_argv, member_root=member_root
                    ),
                    "last_predict_argv": _normalize_member_argv(
                        last_predict_argv, member_root=member_root
                    ),
                    "final_predict_argv": _normalize_member_argv(
                        final_predict_argv, member_root=member_root
                    ),
                }
            ),
        )

    def _convert_last_checkpoint(self, source: Path, destination: Path) -> str:
        try:
            from chemprop.models import MPNN, load_model, save_model
        except (ImportError, AttributeError) as exc:
            raise ProductionRefitError(
                "Cannot import the Chemprop model serialization API"
            ) from exc
        model = MPNN.load_from_checkpoint(str(source), map_location="cpu")
        if type(model) is not MPNN:
            raise ProductionRefitError("last.ckpt did not load as exact Chemprop MPNN")
        model.eval()
        # Chemprop CLI expects its portable mapping format, not a pickled
        # Python MPNN object.  Preserve the frozen target order explicitly.
        save_model(destination, model, list(ENDPOINTS))
        reloaded = load_model(destination)
        if type(reloaded) is not MPNN:
            raise ProductionRefitError(
                "final_epoch.pt did not reload as exact Chemprop MPNN"
            )
        return f"{type(reloaded).__module__}.{type(reloaded).__qualname__}"


def run_production_refit(
    freeze_manifest_path: str | Path,
    assembly_dir: str | Path,
    feature_snapshot_dir: str | Path,
    output_dir: str | Path,
) -> ProductionRefitRun:
    """Run the pinned production refit without any injectable executable seam."""

    plan = build_frozen_route_plan(
        freeze_manifest_path, assembly_dir, feature_snapshot_dir
    )
    destination = _strict_output_path(output_dir)
    run_content = _run_content(plan)
    content_hash = _canonical_sha256(run_content)
    if destination.exists():
        verified = verify_production_refit_output(destination)
        if verified.content_hash != content_hash:
            raise FileExistsError(
                "Production refit output exists for a different frozen plan"
            )
        return ProductionRefitRun(
            output_dir=verified.output_dir,
            content_hash=verified.content_hash,
            predictions_path=verified.predictions_path,
            success_path=verified.success_path,
            reused=True,
        )
    prepared = _prepare_inputs(plan)
    backend = _RealProductionBackend()
    if type(backend) is not _RealProductionBackend:
        raise ProductionRefitError("Production backend substitution is forbidden")
    preflight = backend.preflight()
    return _execute_prepared(
        prepared,
        destination,
        backend=backend,
        run_content=run_content,
        content_hash=content_hash,
        preflight=preflight,
        verify_after_commit=True,
    )


def verify_production_refit_output(
    output_dir: str | Path,
) -> ProductionRefitRun:
    """Verify every hash, member, real model type, and canonical prediction."""

    root = _strict_existing_directory(output_dir, context="production refit")
    success = _read_json(root / _SUCCESS_NAME, context="production success")
    run = _read_json(root / _RUN_NAME, context="production run")
    plan_record = _read_json(root / _PLAN_NAME, context="production plan")
    recorded_hash = run.get("content_hash")
    unsigned_run = dict(run)
    unsigned_run.pop("content_hash", None)
    if (
        run.get("schema") != RUN_SCHEMA
        or not _is_sha256(recorded_hash)
        or _canonical_sha256(unsigned_run) != recorded_hash
        or success.get("schema") != SUCCESS_SCHEMA
        or success.get("status") != "success"
        or success.get("content_hash") != recorded_hash
        or success.get("member_count") != TOTAL_MEMBER_COUNT
        or success.get("xgboost_member_count") != XGBOOST_MEMBER_COUNT
        or success.get("chemprop_member_count") != CHEMPROP_MEMBER_COUNT
    ):
        raise ProductionRefitError("Production run/success contract is invalid")
    input_paths = run.get("input_paths")
    if (
        not isinstance(input_paths, Mapping)
        or set(input_paths)
        != {
            "freeze_manifest_path",
            "assembly_dir",
            "feature_snapshot_dir",
        }
        or any(
            not isinstance(value, str)
            or not Path(value).is_absolute()
            or str(Path(value).resolve()) != value
            for value in input_paths.values()
        )
    ):
        raise ProductionRefitError("Production formal-input path metadata is invalid")
    plan_hash = plan_record.get("content_hash")
    unsigned_plan = dict(plan_record)
    unsigned_plan.pop("content_hash", None)
    if (
        not _is_sha256(plan_hash)
        or _canonical_sha256(unsigned_plan) != plan_hash
        or run.get("plan_content_hash") != plan_hash
        or success.get("plan_content_hash") != plan_hash
    ):
        raise ProductionRefitError("Production plan content hash is invalid")
    _verify_ledger_exact(root, success.get("files"), excluded={_SUCCESS_NAME})
    members = plan_record.get("members")
    inhouse = plan_record.get("inhouse")
    if (
        not isinstance(members, Mapping)
        or set(members) != set(VARIANTS)
        or not isinstance(inhouse, Mapping)
    ):
        raise ProductionRefitError("Production plan grid is invalid")
    expected_ids = tuple(str(value) for value in inhouse.get("molecule_ids", ()))
    if len(expected_ids) != EXPECTED_INHOUSE_ROWS:
        raise ProductionRefitError("Production plan does not contain the locked 69 IDs")

    observed_frames: list[pd.DataFrame] = []
    observed_xgb = 0
    observed_chemprop = 0
    for variant in VARIANTS:
        expected = {str(item["member_key"]): item for item in members[variant]}
        variant_root = root / _MEMBERS_DIRECTORY / variant
        actual_roots = {
            path.name: path for path in variant_root.iterdir() if path.is_dir()
        }
        if set(actual_roots) != set(expected):
            raise ProductionRefitError(f"{variant} member directory grid is incomplete")
        for key, member_root in actual_roots.items():
            predictions, family = _verify_member_directory(
                member_root,
                expected_member=expected[key],
                expected_ids=expected_ids,
                verify_real_model=True,
            )
            observed_frames.append(
                predictions.assign(variant=variant).loc[:, PREDICTION_COLUMNS]
            )
            if family == "xgboost":
                observed_xgb += 1
            else:
                observed_chemprop += 1
    if (
        observed_xgb != XGBOOST_MEMBER_COUNT
        or observed_chemprop != CHEMPROP_MEMBER_COUNT
    ):
        raise ProductionRefitError("Production member-family counts are incomplete")
    expected_long = _aggregate_members(
        observed_frames,
        expected_ids=expected_ids,
    )
    actual_long = pd.read_csv(root / _LONG_PREDICTIONS_NAME, keep_default_na=False)
    _assert_frames_identical(
        _validate_canonical_long(actual_long, expected_ids=expected_ids),
        expected_long,
        context="canonical long predictions",
    )
    wide_hashes = success.get("prediction_sha256")
    if not isinstance(wide_hashes, Mapping) or set(wide_hashes) != set(VARIANTS):
        raise ProductionRefitError("Production success lacks four wide hashes")
    for variant in VARIANTS:
        path = root / _WIDE_DIRECTORY / f"{variant}.csv"
        if wide_hashes[variant] != _sha256_file(path):
            raise ProductionRefitError(f"{variant} wide prediction hash changed")
        actual = pd.read_csv(path, keep_default_na=False)
        expected_wide = _wide_predictions(
            expected_long, variant=variant, expected_ids=expected_ids
        )
        _assert_frames_identical(actual, expected_wide, context=f"{variant} wide")
    return ProductionRefitRun(
        output_dir=root,
        content_hash=str(recorded_hash),
        predictions_path=root / _LONG_PREDICTIONS_NAME,
        success_path=root / _SUCCESS_NAME,
        reused=False,
    )


def materialize_frozen_route_adapter_result(
    production_output_dir: str | Path,
    variant: str,
    adapter_output_dir: str | Path,
) -> Mapping[str, Any]:
    """Materialize one existing ``frozen_route`` adapter-result payload.

    This compatibility function accepts paths and a variant only.  It does not
    accept or execute a callable.  ``adapter_output_dir`` must already be an
    empty directory, as it is when called inside the existing frozen-route
    adapter boundary.  Only the family-native primary artifact is copied;
    production success/task ledgers and portable reload models remain in the
    production output.
    """

    verified = verify_production_refit_output(production_output_dir)
    if variant not in VARIANTS:
        raise ProductionRefitError(f"Unknown frozen variant: {variant}")
    destination = _strict_existing_directory(
        adapter_output_dir, context="adapter output"
    )
    if any(destination.iterdir()):
        raise FileExistsError("Adapter output must be empty and write-once")
    plan = _read_json(verified.output_dir / _PLAN_NAME, context="production plan")
    return _materialize_verified_adapter_result(
        verified.output_dir,
        plan,
        variant=variant,
        destination=destination,
    )


def run_verified_frozen_route(
    production_output_dir: str | Path,
    freeze_manifest_path: str | Path,
    assembly_dir: str | Path,
    feature_snapshot_dir: str | Path,
    output_dir: str | Path,
) -> FrozenRouteRun:
    """Create a hardened frozen-route output from one verified production run.

    The only callables passed to :func:`frozen_route.run_frozen_route` are four
    closures constructed inside this function.  Callers cannot provide or
    substitute an adapter/backend.  Before any output is materialized, the
    production plan, its three canonical input paths, and a newly built plan
    from the supplied freeze/assembly/snapshot must be byte-for-byte
    equivalent.
    """

    production = verify_production_refit_output(production_output_dir)
    supplied_plan = build_frozen_route_plan(
        freeze_manifest_path, assembly_dir, feature_snapshot_dir
    )
    production_plan = _read_json(
        production.output_dir / _PLAN_NAME, context="production plan"
    )
    _assert_production_matches_plan(
        production.output_dir,
        production_plan=production_plan,
        supplied_plan=supplied_plan,
    )
    production_payload_sha256 = _sha256_file(production.success_path)

    def make_adapter(expected_variant: str):
        def verified_production_adapter(
            *,
            plan: FrozenRoutePlan,
            variant: str,
            assembly_dir: Path,
            feature_snapshot_dir: Path,
            output_dir: Path,
        ) -> Mapping[str, Any]:
            if (
                variant != expected_variant
                or plan.content_hash != supplied_plan.content_hash
                or dict(plan.content) != dict(supplied_plan.content)
                or Path(assembly_dir).resolve() != supplied_plan.assembly_root
                or Path(feature_snapshot_dir).resolve()
                != supplied_plan.feature_snapshot_root
            ):
                raise ProductionRefitError(
                    "Internally constructed adapter received a mismatched frozen plan"
                )
            destination = _strict_existing_directory(
                output_dir, context=f"{variant} frozen-route adapter output"
            )
            if any(destination.iterdir()):
                raise FileExistsError("Frozen-route adapter output is not empty")
            return _materialize_verified_adapter_result(
                production.output_dir,
                production_plan,
                variant=variant,
                destination=destination,
            )

        verified_production_adapter.__qualname__ = (
            "verified_production_adapter__"
            f"{expected_variant}__{production_payload_sha256}"
        )
        return verified_production_adapter

    adapters = {variant: make_adapter(variant) for variant in VARIANTS}
    return _frozen_route.run_frozen_route(
        freeze_manifest_path,
        assembly_dir,
        feature_snapshot_dir,
        output_dir,
        adapters=adapters,
    )


def _assert_production_matches_plan(
    production_root: Path,
    *,
    production_plan: Mapping[str, Any],
    supplied_plan: FrozenRoutePlan,
) -> None:
    recorded_hash = production_plan.get("content_hash")
    unsigned = dict(production_plan)
    unsigned.pop("content_hash", None)
    expected_content = json.loads(
        json.dumps(dict(supplied_plan.content), sort_keys=True)
    )
    if recorded_hash != supplied_plan.content_hash or unsigned != expected_content:
        raise ProductionRefitError(
            "Production plan differs from the supplied frozen-route inputs"
        )
    run = _read_json(production_root / _RUN_NAME, context="production run")
    if run.get("input_paths") != _plan_input_paths(supplied_plan):
        raise ProductionRefitError(
            "Production formal-input paths differ from the supplied paths"
        )


def _materialize_verified_adapter_result(
    production_root: Path,
    production_plan: Mapping[str, Any],
    *,
    variant: str,
    destination: Path,
) -> Mapping[str, Any]:
    members: list[dict[str, Any]] = []
    for expected in production_plan["members"][variant]:
        key = str(expected["member_key"])
        family = str(expected["model_family"])
        source = (
            production_root
            / _MEMBERS_DIRECTORY
            / variant
            / key
            / _NATIVE_ARTIFACT_BY_FAMILY[family]
        )
        relative = f"models/{key}/{source.name}"
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if _sha256_file(target) != _sha256_file(source):
            raise ProductionRefitError(f"Copied adapter model hash changed: {key}")
        members.append(
            {
                **json.loads(json.dumps(expected, sort_keys=True)),
                "model_files": [relative],
                "model_artifact": relative,
                "model_format": _NATIVE_FORMAT_BY_FAMILY[family],
                "model_validated": True,
            }
        )
    long_predictions = pd.read_csv(
        production_root / _LONG_PREDICTIONS_NAME, keep_default_na=False
    )
    predictions = long_predictions.loc[
        long_predictions["variant"].astype(str).eq(variant),
        list(PREDICTION_COLUMNS),
    ].reset_index(drop=True)
    return MappingProxyType(
        {
            "schema": ADAPTER_RESULT_SCHEMA,
            "members": members,
            "predictions": predictions,
        }
    )


def _prepare_inputs(plan: FrozenRoutePlan) -> _PreparedInputs:
    """Re-read and align only the plan-bound assembly and feature snapshot."""

    assembly = _development.load_development_assembly(
        plan.assembly_root, strict_counts=True
    )
    if (
        assembly.manifest_sha256 != plan.content["assembly_manifest_sha256"]
        or len(assembly.model_ids) != EXPECTED_ASSEMBLY_ROWS
    ):
        raise ProductionRefitError("Re-read assembly differs from the frozen plan")
    snapshot = _inhouse_features.verify_inhouse_feature_snapshot(
        plan.feature_snapshot_root, verify_sources=False
    )
    if snapshot.manifest_sha256 != plan.content["feature_snapshot_manifest_sha256"]:
        raise ProductionRefitError("Re-read feature snapshot differs from the plan")
    expected_ids = tuple(plan.content["inhouse"]["molecule_ids"])
    inhouse_features = _load_inhouse_feature_matrix(
        plan.feature_snapshot_root,
        expected_ids=expected_ids,
        expected_columns=tuple(str(value) for value in assembly.features.columns),
    )
    inhouse_smiles = _load_bound_inhouse_smiles(
        plan.feature_snapshot_root, expected_ids=expected_ids
    )
    return _PreparedInputs(
        plan=plan,
        assembly=assembly,
        inhouse_ids=expected_ids,
        inhouse_features=inhouse_features,
        inhouse_smiles=inhouse_smiles,
    )


def _execute_prepared(
    prepared: _PreparedInputs,
    destination: Path,
    *,
    backend: Any,
    run_content: Mapping[str, Any],
    content_hash: str,
    preflight: Mapping[str, Any],
    verify_after_commit: bool,
) -> ProductionRefitRun:
    """Private execution seam used by production and fake-backend unit tests."""

    if not hasattr(backend, "fit_xgboost") or not hasattr(backend, "fit_chemprop"):
        raise TypeError("Internal backend does not implement both model families")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        _write_json(
            temporary / _PLAN_NAME,
            {**dict(prepared.plan.content), "content_hash": prepared.plan.content_hash},
        )
        _write_json(
            temporary / _RUN_NAME,
            {**dict(run_content), "content_hash": content_hash},
        )
        member_frames: list[pd.DataFrame] = []
        member_count_by_family = {"xgboost": 0, "chemprop": 0}
        for variant in VARIANTS:
            expected_members = prepared.plan.members_for(variant)
            for member in expected_members:
                family = str(member["model_family"])
                key = str(member["member_key"])
                member_root = temporary / _MEMBERS_DIRECTORY / variant / key
                member_root.mkdir(parents=True)
                task = {
                    "schema": MEMBER_TASK_SCHEMA,
                    "plan_content_hash": prepared.plan.content_hash,
                    "variant": variant,
                    "member_key": key,
                    "model_family": family,
                    "frozen_member": json.loads(
                        json.dumps(dict(member), sort_keys=True)
                    ),
                    "preflight": dict(preflight),
                }
                task_hash = _canonical_sha256(task)
                _write_json(
                    member_root / "task.json",
                    {**task, "content_hash": task_hash},
                )
                result = (
                    backend.fit_xgboost(prepared, member, member_root)
                    if family == "xgboost"
                    else backend.fit_chemprop(prepared, member, member_root)
                )
                _validate_private_result(result, member=member)
                normalized = _validate_member_predictions(
                    result.predictions,
                    expected_ids=prepared.inhouse_ids,
                    expected_endpoints=(
                        (str(member["endpoint"]),) if family == "xgboost" else ENDPOINTS
                    ),
                )
                normalized.to_csv(
                    member_root / "predictions.csv",
                    index=False,
                    lineterminator="\n",
                )
                files = _directory_ledger(member_root, excluded={"success.json"})
                success = {
                    "schema": MEMBER_SUCCESS_SCHEMA,
                    "status": "success",
                    "content_hash": task_hash,
                    "variant": variant,
                    "member_key": key,
                    "model_family": family,
                    "model_relative_path": result.model_relative_path,
                    "native_artifact_relative_path": (
                        result.native_artifact_relative_path
                    ),
                    "native_artifact_format": result.native_artifact_format,
                    **dict(result.success),
                    "prediction_sha256": _sha256_file(member_root / "predictions.csv"),
                    "files": files,
                }
                _write_json(member_root / "success.json", success)
                _verify_member_directory(
                    member_root,
                    expected_member=member,
                    expected_ids=prepared.inhouse_ids,
                    verify_real_model=False,
                )
                member_frames.append(
                    normalized.assign(variant=variant).loc[:, PREDICTION_COLUMNS]
                )
                member_count_by_family[family] += 1
        if member_count_by_family != {
            "xgboost": XGBOOST_MEMBER_COUNT,
            "chemprop": CHEMPROP_MEMBER_COUNT,
        }:
            raise ProductionRefitError(
                "Aggregation requires exactly 20 XGBoost and 10 Chemprop members"
            )
        predictions = _aggregate_members(
            member_frames, expected_ids=prepared.inhouse_ids
        )
        predictions.to_csv(
            temporary / _LONG_PREDICTIONS_NAME,
            index=False,
            lineterminator="\n",
        )
        wide_root = temporary / _WIDE_DIRECTORY
        wide_root.mkdir()
        wide_hashes: dict[str, str] = {}
        for variant in VARIANTS:
            wide = _wide_predictions(
                predictions,
                variant=variant,
                expected_ids=prepared.inhouse_ids,
            )
            path = wide_root / f"{variant}.csv"
            wide.to_csv(path, index=False, lineterminator="\n")
            wide_hashes[variant] = _sha256_file(path)
        ledger = _directory_ledger(temporary, excluded={_SUCCESS_NAME})
        _write_json(
            temporary / _SUCCESS_NAME,
            {
                "schema": SUCCESS_SCHEMA,
                "status": "success",
                "content_hash": content_hash,
                "plan_content_hash": prepared.plan.content_hash,
                "member_count": TOTAL_MEMBER_COUNT,
                "xgboost_member_count": XGBOOST_MEMBER_COUNT,
                "chemprop_member_count": CHEMPROP_MEMBER_COUNT,
                "prediction_rows": len(predictions),
                "prediction_sha256": wide_hashes,
                "files": ledger,
            },
        )
        if destination.exists():
            raise FileExistsError(
                f"Production output appeared during execution: {destination}"
            )
        os.rename(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    if verify_after_commit:
        verified = verify_production_refit_output(destination)
        if verified.content_hash != content_hash:
            raise ProductionRefitError("Committed production content hash changed")
        return verified
    return ProductionRefitRun(
        output_dir=destination,
        content_hash=content_hash,
        predictions_path=destination / _LONG_PREDICTIONS_NAME,
        success_path=destination / _SUCCESS_NAME,
        reused=False,
    )


def _run_content(plan: FrozenRoutePlan) -> dict[str, Any]:
    return {
        "schema": RUN_SCHEMA,
        "plan_content_hash": plan.content_hash,
        "input_paths": _plan_input_paths(plan),
        "runner": (
            f"{_RealProductionBackend.__module__}.{_RealProductionBackend.__qualname__}"
        ),
        "required_versions": {
            "xgboost": XGBOOST_REQUIRED_VERSION,
            "chemprop": CHEMPROP_REQUIRED_VERSION,
        },
        "xgboost_runtime": {
            "factory": "xgboost.sklearn.XGBRegressor",
            "tree_method": "hist",
            "device": "cuda",
            "nthread": 2,
            "official_train_fitted_preprocessing": True,
            "reload_prediction_equality": "exact",
        },
        "chemprop_cli": dict(Chemprop224RefitCLI.assumptions()),
        "member_counts": {
            "xgboost": XGBOOST_MEMBER_COUNT,
            "chemprop": CHEMPROP_MEMBER_COUNT,
        },
    }


def _plan_input_paths(plan: FrozenRoutePlan) -> dict[str, str]:
    """Return the canonical formal-input paths bound to a production run."""

    return {
        "freeze_manifest_path": str(Path(plan.freeze.path).resolve()),
        "assembly_dir": str(Path(plan.assembly_root).resolve()),
        "feature_snapshot_dir": str(Path(plan.feature_snapshot_root).resolve()),
    }


def _load_inhouse_feature_matrix(
    root: Path,
    *,
    expected_ids: Sequence[str],
    expected_columns: Sequence[str],
) -> pd.DataFrame:
    """Load only the five real feature families; Morgan is not model input."""

    def load(name: str, *, feature_names: bool = False) -> dict[str, np.ndarray]:
        path = root / name
        with np.load(path, allow_pickle=False) as archive:
            required = {"matrix", "IHM_ID"}
            if feature_names:
                required.add("feature_names")
            if not required.issubset(archive.files):
                raise ProductionRefitError(f"{name} is missing required arrays")
            return {key: np.asarray(archive[key]) for key in archive.files}

    fast = load("fast_descriptors.npz", feature_names=True)
    e3fp = load("e3fp_1024.npz")
    soap = load("soap_global.npz")
    qm = load("qm_stable.npz", feature_names=True)
    expected_ids_tuple = tuple(str(value) for value in expected_ids)
    for name, value in (
        ("fast", fast),
        ("e3fp", e3fp),
        ("soap", soap),
        ("qm", qm),
    ):
        if tuple(str(item) for item in value["IHM_ID"]) != expected_ids_tuple:
            raise ProductionRefitError(f"In-house {name} IDs are not aligned")
    fast_names = tuple(str(value) for value in fast["feature_names"])
    e3fp_names = tuple(f"e3fp__{index:04d}" for index in range(e3fp["matrix"].shape[1]))
    soap_names = tuple(f"soap__{index:04d}" for index in range(soap["matrix"].shape[1]))
    qm_names = tuple(f"qm__{value}" for value in qm["feature_names"])
    names = (*fast_names, *e3fp_names, *soap_names, *qm_names)
    if names != tuple(expected_columns):
        raise ProductionRefitError(
            "In-house feature columns differ from the formal assembly"
        )
    matrix = np.concatenate(
        (fast["matrix"], e3fp["matrix"], soap["matrix"], qm["matrix"]), axis=1
    ).astype(float, copy=False)
    if matrix.shape != (EXPECTED_INHOUSE_ROWS, len(names)):
        raise ProductionRefitError("In-house feature matrix shape is invalid")
    if np.isinf(matrix).any():
        raise ProductionRefitError("In-house feature matrix contains infinity")
    return pd.DataFrame(matrix, index=expected_ids_tuple, columns=names)


def _load_bound_inhouse_smiles(
    root: Path, *, expected_ids: Sequence[str]
) -> tuple[str, ...]:
    """Derive graph SMILES only from manifest-hash-bound optimized SDF files."""

    manifest = _read_json(root / "manifest.json", context="feature manifest")
    sources = manifest.get("source_files")
    if not isinstance(sources, list):
        raise ProductionRefitError("Feature snapshot lacks its source ledger")
    by_id: dict[str, Mapping[str, Any]] = {}
    for item in sources:
        if not isinstance(item, Mapping) or item.get("kind") != "optimized_sdf":
            continue
        molecule_id = str(item.get("IHM_ID", ""))
        if molecule_id in by_id:
            raise ProductionRefitError(f"Duplicate optimized SDF for {molecule_id}")
        by_id[molecule_id] = item
    if set(by_id) != set(expected_ids):
        raise ProductionRefitError(
            "Chemprop graph input requires one hash-bound optimized SDF per IHM ID"
        )
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ProductionRefitError(
            "RDKit is required to derive bound Chemprop SMILES"
        ) from exc
    smiles: list[str] = []
    for molecule_id in expected_ids:
        record = by_id[str(molecule_id)]
        path = Path(str(record.get("path", "")))
        if (
            not path.is_absolute()
            or path.is_symlink()
            or not path.is_file()
            or record.get("sha256") != _sha256_file(path)
            or record.get("size_bytes") != path.stat().st_size
        ):
            raise ProductionRefitError(
                f"Hash-bound optimized SDF is absent or changed: {molecule_id}"
            )
        molecule = Chem.MolFromMolFile(
            str(path), sanitize=True, removeHs=True, strictParsing=True
        )
        if molecule is None:
            raise ProductionRefitError(
                f"Cannot parse hash-bound optimized SDF: {molecule_id}"
            )
        value = str(Chem.MolToSmiles(molecule, isomericSmiles=True)).strip()
        if not value:
            raise ProductionRefitError(f"Derived SMILES is blank: {molecule_id}")
        smiles.append(value)
    return tuple(smiles)


def _require_real_preprocessor(member: Mapping[str, Any]) -> None:
    contract = member.get("preprocessing_contract")
    if not isinstance(contract, Mapping):
        raise ProductionRefitError("Frozen member lacks preprocessing contract")
    path = Path(str(contract.get("artifact_path", "")))
    metadata = Path(str(contract.get("feature_contract_path", "")))
    if (
        contract.get("source") != "official_train_frozen"
        or contract.get("refit_on_public_validation_permitted") is not False
        or path.is_symlink()
        or not path.is_file()
        or metadata.is_symlink()
        or not metadata.is_file()
        or contract.get("artifact_sha256") != _sha256_file(path)
        or contract.get("feature_contract_sha256") != _sha256_file(metadata)
    ):
        raise ProductionRefitError(
            f"{member.get('member_key')} frozen preprocessor contract changed"
        )


def _transform_exact(
    preprocessor: Any,
    frame: pd.DataFrame,
    *,
    feature_names: Sequence[str],
    context: str,
) -> pd.DataFrame:
    try:
        transformed = preprocessor.transform(frame)
    except Exception as exc:
        raise ProductionRefitError(f"{context} preprocessing failed") from exc
    if not isinstance(transformed, pd.DataFrame):
        raise ProductionRefitError(f"{context} preprocessing is not a DataFrame")
    missing = [name for name in feature_names if name not in transformed.columns]
    if missing:
        raise ProductionRefitError(
            f"{context} lacks frozen selected features: {missing[:5]}"
        )
    values = transformed.loc[:, list(feature_names)]
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ProductionRefitError(f"{context} preprocessing is non-finite")
    return transformed


def _validate_exact_model_parameters(
    observed: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    context: str,
) -> None:
    mismatch = {
        key: (observed.get(key), value)
        for key, value in expected.items()
        if observed.get(key) != value
    }
    if mismatch:
        raise ProductionRefitError(
            f"{context} parameters differ from the frozen factory: {mismatch}"
        )


def _parse_chemprop_predictions(
    path: Path,
    *,
    expected_rows: int,
    allow_generic_checkpoint_columns: bool = False,
) -> np.ndarray:
    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise ProductionRefitError(
            f"Cannot parse Chemprop predictions: {path}"
        ) from exc
    columns: tuple[str, ...]
    if set(ENDPOINTS).issubset(frame.columns):
        columns = ENDPOINTS
    elif allow_generic_checkpoint_columns and {"pred_0", "pred_1"}.issubset(
        frame.columns
    ):
        # A raw Lightning ``last.ckpt`` has no serialized output-column
        # labels, so Chemprop 2.2.4 emits pred_0/pred_1 in the same order as
        # the frozen --target-columns contract.  The converted final .pt must
        # still emit the explicit endpoint names.
        columns = ("pred_0", "pred_1")
    else:
        columns = ()
    if len(frame) != expected_rows or not columns:
        raise ProductionRefitError("Chemprop prediction coverage is incomplete")
    values = frame.loc[:, list(columns)].to_numpy(dtype=float)
    if values.shape != (expected_rows, len(ENDPOINTS)) or not np.isfinite(values).all():
        raise ProductionRefitError("Chemprop predictions are non-finite or malformed")
    return values


def _run_command(
    argv: Sequence[object], *, cwd: Path
) -> subprocess.CompletedProcess[str]:
    logical_argv = tuple(str(value) for value in argv)
    execution_argv = _same_environment_chemprop_argv(logical_argv)
    result = subprocess.run(
        execution_argv,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise ProductionRefitError(
            f"Command failed ({result.returncode}): "
            f"{' '.join(logical_argv[:2])}; "
            f"stderr={result.stderr[-2000:]}"
        )
    return result


def _same_environment_chemprop_argv(
    argv: Sequence[str], *, python_executable: str | Path | None = None
) -> tuple[str, ...]:
    """Resolve the Chemprop entry point beside the running Python executable.

    The project environment is deliberately not shell-activated.  Relying on
    an inherited ``PATH`` could therefore execute another Chemprop installation
    or fail after an otherwise valid remote launch.
    """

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
        raise ProductionRefitError(
            "Chemprop entry point is absent from the running Python environment"
        )
    return (str(entry_point), *values[1:])


def _validate_private_result(result: Any, *, member: Mapping[str, Any]) -> None:
    if not isinstance(result, _MemberResult):
        raise TypeError("Internal backend must return _MemberResult")
    if (
        result.variant != member["variant"]
        or result.member_key != member["member_key"]
        or result.model_family != member["model_family"]
    ):
        raise ProductionRefitError("Internal backend result identity changed")


def _validate_member_predictions(
    frame: pd.DataFrame,
    *,
    expected_ids: Sequence[str],
    expected_endpoints: Sequence[str],
) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != (
        MEMBER_PREDICTION_COLUMNS
    ):
        raise ProductionRefitError(
            f"Member predictions must be exactly {MEMBER_PREDICTION_COLUMNS}"
        )
    result = frame.copy()
    result["molecule_id"] = result["molecule_id"].astype(str)
    result["endpoint"] = result["endpoint"].astype(str)
    result["prediction"] = pd.to_numeric(result["prediction"], errors="coerce")
    expected_grid = {
        (molecule_id, endpoint)
        for molecule_id in expected_ids
        for endpoint in expected_endpoints
    }
    observed_grid = set(
        result.loc[:, ["molecule_id", "endpoint"]].itertuples(index=False, name=None)
    )
    if (
        len(result) != len(expected_grid)
        or result.duplicated(["molecule_id", "endpoint"]).any()
        or observed_grid != expected_grid
        or not np.isfinite(result["prediction"].to_numpy(dtype=float)).all()
    ):
        raise ProductionRefitError(
            "Member predictions have missing, duplicate, extra, or non-finite rows"
        )
    order = pd.MultiIndex.from_product(
        (list(expected_ids), list(expected_endpoints)),
        names=("molecule_id", "endpoint"),
    )
    result = result.set_index(["molecule_id", "endpoint"]).reindex(order).reset_index()
    return result.loc[:, MEMBER_PREDICTION_COLUMNS]


def _aggregate_members(
    member_frames: Sequence[pd.DataFrame],
    *,
    expected_ids: Sequence[str],
) -> pd.DataFrame:
    if len(member_frames) != TOTAL_MEMBER_COUNT:
        raise ProductionRefitError(
            "Canonical aggregation requires exactly 30 member prediction tables"
        )
    stacked = pd.concat(member_frames, ignore_index=True)
    if tuple(stacked.columns) != PREDICTION_COLUMNS:
        raise ProductionRefitError("Member aggregation schema is invalid")
    counts = (
        stacked.groupby(["molecule_id", "endpoint", "variant"], sort=False)
        .size()
        .to_dict()
    )
    expected_grid = {
        (molecule_id, endpoint, variant)
        for molecule_id in expected_ids
        for endpoint in ENDPOINTS
        for variant in VARIANTS
    }
    if set(counts) != expected_grid or set(counts.values()) != {ENSEMBLE_SIZE}:
        raise ProductionRefitError(
            "Every variant/endpoint/IHM prediction needs exactly five members"
        )
    result = (
        stacked.groupby(
            ["molecule_id", "endpoint", "variant"],
            sort=False,
            as_index=False,
        )["prediction"]
        .mean()
        .sort_values(["molecule_id", "endpoint", "variant"], kind="mergesort")
        .reset_index(drop=True)
    )
    return _validate_canonical_long(result, expected_ids=expected_ids)


def _validate_canonical_long(
    frame: pd.DataFrame, *, expected_ids: Sequence[str]
) -> pd.DataFrame:
    if (
        not isinstance(frame, pd.DataFrame)
        or tuple(frame.columns) != PREDICTION_COLUMNS
    ):
        raise ProductionRefitError(
            f"Canonical predictions must be exactly {PREDICTION_COLUMNS}"
        )
    result = frame.copy()
    for column in ("molecule_id", "endpoint", "variant"):
        result[column] = result[column].astype(str)
    result["prediction"] = pd.to_numeric(result["prediction"], errors="coerce")
    expected_grid = {
        (molecule_id, endpoint, variant)
        for molecule_id in expected_ids
        for endpoint in ENDPOINTS
        for variant in VARIANTS
    }
    observed = set(
        result.loc[:, ["molecule_id", "endpoint", "variant"]].itertuples(
            index=False, name=None
        )
    )
    if (
        len(result) != len(expected_grid)
        or observed != expected_grid
        or result.duplicated(["molecule_id", "endpoint", "variant"]).any()
        or not np.isfinite(result["prediction"].to_numpy(dtype=float)).all()
    ):
        raise ProductionRefitError("Canonical prediction grid is incomplete")
    return result.sort_values(
        ["molecule_id", "endpoint", "variant"], kind="mergesort"
    ).reset_index(drop=True)


def _wide_predictions(
    frame: pd.DataFrame,
    *,
    variant: str,
    expected_ids: Sequence[str],
) -> pd.DataFrame:
    validated = _validate_canonical_long(frame, expected_ids=expected_ids)
    pivot = (
        validated.loc[validated["variant"].eq(variant)]
        .pivot(index="molecule_id", columns="endpoint", values="prediction")
        .reindex(index=list(expected_ids), columns=list(ENDPOINTS))
    )
    if pivot.isna().any().any():
        raise ProductionRefitError(f"{variant} wide prediction is incomplete")
    return pd.DataFrame(
        {
            "IHM_ID": list(expected_ids),
            "LogD_prediction": pivot["LogD"].to_numpy(dtype=float),
            "KSOL_prediction": pivot["KSOL"].to_numpy(dtype=float),
        },
        columns=WIDE_COLUMNS,
    )


def _verify_member_directory(
    root: Path,
    *,
    expected_member: Mapping[str, Any],
    expected_ids: Sequence[str],
    verify_real_model: bool,
) -> tuple[pd.DataFrame, str]:
    task = _read_json(root / "task.json", context="member task")
    success = _read_json(root / "success.json", context="member success")
    recorded = task.get("content_hash")
    unsigned = dict(task)
    unsigned.pop("content_hash", None)
    family = str(expected_member["model_family"])
    expected_endpoints = (
        (str(expected_member["endpoint"]),) if family == "xgboost" else ENDPOINTS
    )
    if (
        task.get("schema") != MEMBER_TASK_SCHEMA
        or not _is_sha256(recorded)
        or _canonical_sha256(unsigned) != recorded
        or task.get("frozen_member")
        != json.loads(json.dumps(dict(expected_member), sort_keys=True))
        or success.get("schema") != MEMBER_SUCCESS_SCHEMA
        or success.get("status") != "success"
        or success.get("content_hash") != recorded
        or success.get("model_family") != family
        or success.get("variant") != expected_member["variant"]
        or success.get("member_key") != expected_member["member_key"]
    ):
        raise ProductionRefitError(f"Member task/success contract is invalid: {root}")
    _verify_ledger_exact(root, success.get("files"), excluded={"success.json"})
    predictions_path = root / "predictions.csv"
    if success.get("prediction_sha256") != _sha256_file(predictions_path):
        raise ProductionRefitError(f"Member prediction hash changed: {root}")
    predictions = _validate_member_predictions(
        pd.read_csv(predictions_path, keep_default_na=False),
        expected_ids=expected_ids,
        expected_endpoints=expected_endpoints,
    )
    expected_rows = len(expected_ids) * len(expected_endpoints)
    expected_by_endpoint = {
        endpoint: len(expected_ids) for endpoint in expected_endpoints
    }
    if (
        success.get("prediction_rows") != expected_rows
        or success.get("prediction_rows_by_endpoint") != expected_by_endpoint
        or success.get("reload_predictions_equal") is not True
        or success.get("model_version")
        != (
            XGBOOST_REQUIRED_VERSION
            if family == "xgboost"
            else CHEMPROP_REQUIRED_VERSION
        )
    ):
        raise ProductionRefitError(f"Member prediction/model audit is invalid: {root}")
    expected_parameters = (
        expected_member["model_config"]
        if family == "xgboost"
        else expected_member["logical_model_config"]
    )
    if success.get("model_parameters") != expected_parameters:
        raise ProductionRefitError(f"Member model parameters changed: {root}")
    if family == "chemprop" and (
        success.get("selected_epoch_count")
        != expected_member["frozen_parameter"]["epochs"]
        or success.get("descriptor_scaling") is not False
        or success.get("num_workers") != 0
    ):
        raise ProductionRefitError(f"Chemprop frozen execution audit changed: {root}")
    if (
        family == "xgboost"
        and success.get("native_reload_predictions_equal") is not True
    ):
        raise ProductionRefitError(f"XGBoost native reload audit changed: {root}")
    model_relative = success.get("model_relative_path")
    if model_relative != _MODEL_FILE_BY_FAMILY[family]:
        raise ProductionRefitError(f"Member final model path is invalid: {root}")
    model_path = root / str(model_relative)
    if not model_path.is_file() or model_path.is_symlink():
        raise ProductionRefitError(f"Member final model is absent: {root}")
    native_relative = success.get("native_artifact_relative_path")
    native_format = success.get("native_artifact_format")
    if (
        native_relative != _NATIVE_ARTIFACT_BY_FAMILY[family]
        or native_format != _NATIVE_FORMAT_BY_FAMILY[family]
    ):
        raise ProductionRefitError(
            f"Member native artifact metadata is invalid: {root}"
        )
    native_path = root / str(native_relative)
    if (
        native_path.is_symlink()
        or not native_path.is_file()
        or native_path.stat().st_size < 1
    ):
        raise ProductionRefitError(f"Member native artifact is absent: {root}")
    if verify_real_model:
        _verify_real_saved_model(
            model_path,
            native_path=native_path,
            family=family,
            success=success,
            expected_member=expected_member,
        )
    return predictions, family


def _verify_real_saved_model(
    path: Path,
    *,
    native_path: Path,
    family: str,
    success: Mapping[str, Any],
    expected_member: Mapping[str, Any],
) -> None:
    if family == "xgboost":
        try:
            import xgboost
        except ImportError as exc:
            raise ProductionRefitError("Cannot verify saved XGBoost model") from exc
        if str(xgboost.__version__) != XGBOOST_REQUIRED_VERSION:
            raise ProductionRefitError("Saved XGBoost model version is unavailable")
        try:
            model = joblib.load(path)
        except Exception as exc:
            raise ProductionRefitError(
                "Saved XGBoost model is an unreadable impostor"
            ) from exc
        if (
            type(model) is not xgboost.XGBRegressor
            or success.get("model_type")
            != f"{type(model).__module__}.{type(model).__qualname__}"
        ):
            raise ProductionRefitError("Saved XGBoost model is an impostor")
        _validate_exact_model_parameters(
            model.get_params(),
            expected_member["model_config"],
            context="saved XGBoost",
        )
        _verify_hardened_native_artifact(
            native_path,
            family=family,
            expected_member=expected_member,
        )
    else:
        try:
            from chemprop.models import MPNN, load_model
        except ImportError as exc:
            raise ProductionRefitError("Cannot verify saved Chemprop model") from exc
        if str(importlib.metadata.version("chemprop")) != CHEMPROP_REQUIRED_VERSION:
            raise ProductionRefitError("Saved Chemprop model version is unavailable")
        try:
            model = load_model(path)
        except Exception as exc:
            raise ProductionRefitError(
                "Saved Chemprop model is an unreadable impostor"
            ) from exc
        if (
            type(model) is not MPNN
            or success.get("model_type")
            != f"{type(model).__module__}.{type(model).__qualname__}"
            or success.get("selected_checkpoint") != "last.ckpt"
            or success.get("best_checkpoint_permitted") is not False
            or success.get("selection_validation_generated") is not False
        ):
            raise ProductionRefitError("Saved Chemprop model is an impostor")
        _verify_hardened_native_artifact(
            native_path,
            family=family,
            expected_member=expected_member,
        )


def _verify_hardened_native_artifact(
    path: Path,
    *,
    family: str,
    expected_member: Mapping[str, Any],
) -> None:
    """Delegate native parsing to the single hardened frozen-route allowlist."""

    try:
        _frozen_route._verify_model_artifact(
            path,
            model_format=_NATIVE_FORMAT_BY_FAMILY[family],
            expected=expected_member,
        )
    except Exception as exc:
        raise ProductionRefitError(
            f"Saved {family} native artifact failed hardened validation"
        ) from exc


def _validate_prediction_vector(values: np.ndarray, expected_rows: int) -> None:
    if values.shape != (expected_rows,) or not np.isfinite(values).all():
        raise ProductionRefitError("Prediction vector is malformed or non-finite")


def _freeze_bound_file_digest(
    plan: FrozenRoutePlan, *, variant: str, path: Path
) -> Mapping[str, Any]:
    """Verify a frozen payload not copied into the logical member contract."""

    variants = plan.freeze.manifest.get("variants")
    if not isinstance(variants, Mapping) or variant not in variants:
        raise ProductionRefitError(f"Freeze manifest lacks variant {variant}")
    record = variants[variant]
    if not isinstance(record, Mapping):
        raise ProductionRefitError(f"Freeze manifest record is invalid: {variant}")
    root = Path(str(record.get("root", ""))).resolve()
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(root).as_posix()
    except ValueError as exc:
        raise ProductionRefitError(
            f"Frozen payload escapes its variant root: {path}"
        ) from exc
    files = record.get("files")
    if not isinstance(files, list):
        raise ProductionRefitError(f"Freeze payload ledger is absent: {variant}")
    matches = [
        item
        for item in files
        if isinstance(item, Mapping) and item.get("path") == relative
    ]
    if len(matches) != 1:
        raise ProductionRefitError(
            f"Frozen payload is not uniquely ledger-bound: {relative}"
        )
    expected = matches[0]
    actual = {
        "sha256": _sha256_file(resolved),
        "size_bytes": resolved.stat().st_size,
    }
    if (
        expected.get("sha256") != actual["sha256"]
        or expected.get("size_bytes") != actual["size_bytes"]
    ):
        raise ProductionRefitError(f"Frozen payload changed after plan: {relative}")
    return MappingProxyType(actual)


def _validate_booster_runtime(value: str) -> dict[str, Any]:
    """Read fitted Booster JSON and attest GPU hist plus two CPU threads."""

    try:
        config = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ProductionRefitError("Fitted XGBoost booster config is invalid") from exc
    observed: dict[str, list[Any]] = {}

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                observed.setdefault(str(key), []).append(child)
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(config)
    tree_methods = {str(item) for item in observed.get("tree_method", ())}
    devices = {str(item) for item in observed.get("device", ())}
    nthreads = {str(item) for item in observed.get("nthread", ())}
    if (
        "hist" not in tree_methods
        or not any(item == "cuda" or item.startswith("cuda:") for item in devices)
        or "2" not in nthreads
    ):
        raise ProductionRefitError(
            "Fitted XGBoost booster did not attest hist/cuda/nthread=2"
        )
    return {
        "tree_method": "hist",
        "device": min(
            item for item in devices if item == "cuda" or item.startswith("cuda:")
        ),
        "nthread": 2,
    }


def _require_flags_once(values: Sequence[str], flags: Sequence[str]) -> None:
    for flag in flags:
        if values.count(flag) != 1:
            raise ProductionRefitError(f"CLI flag must occur exactly once: {flag}")


def _require_option(
    values: Sequence[str], flag: str, expected_values: Sequence[str]
) -> None:
    try:
        index = values.index(flag)
    except ValueError as exc:
        raise ProductionRefitError(f"CLI option is missing: {flag}") from exc
    actual = tuple(values[index + 1 : index + 1 + len(expected_values)])
    if actual != tuple(expected_values):
        raise ProductionRefitError(
            f"CLI option {flag} must be {tuple(expected_values)}, found {actual}"
        )


def _normalize_member_argv(argv: Sequence[str], *, member_root: Path) -> list[str]:
    prefix = str(member_root.resolve())
    return [
        (f"$MEMBER_ROOT{value[len(prefix) :]}" if value.startswith(prefix) else value)
        for value in argv
    ]


def _assert_frames_identical(
    observed: pd.DataFrame, expected: pd.DataFrame, *, context: str
) -> None:
    if (
        tuple(observed.columns) != tuple(expected.columns)
        or observed.shape != expected.shape
    ):
        raise ProductionRefitError(f"{context} schema/shape changed")
    for column in observed.columns:
        left = observed[column]
        right = expected[column]
        if pd.api.types.is_numeric_dtype(right):
            if not np.array_equal(
                pd.to_numeric(left, errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(right, errors="coerce").to_numpy(dtype=float),
            ):
                raise ProductionRefitError(f"{context} numeric values changed")
        elif not left.astype(str).equals(right.astype(str)):
            raise ProductionRefitError(f"{context} text values changed")


def _directory_ledger(root: Path, *, excluded: set[str]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ProductionRefitError(f"Symlink is forbidden in output: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        result.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return result


def _verify_ledger_exact(root: Path, value: Any, *, excluded: set[str]) -> None:
    if not isinstance(value, list):
        raise ProductionRefitError(f"File ledger is missing: {root}")
    recorded: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping):
            raise ProductionRefitError(f"Malformed file ledger: {root}")
        relative = item.get("path")
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or Path(relative).as_posix() != relative
            or relative in recorded
        ):
            raise ProductionRefitError(f"Unsafe/duplicate ledger path: {relative}")
        path = root / relative
        if (
            path.is_symlink()
            or not path.is_file()
            or item.get("sha256") != _sha256_file(path)
            or item.get("size_bytes") != path.stat().st_size
        ):
            raise ProductionRefitError(f"File ledger mismatch: {path}")
        recorded.add(relative)
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.relative_to(root).as_posix() not in excluded
    }
    if actual != recorded:
        raise ProductionRefitError(f"File ledger is incomplete or has extras: {root}")


def _strict_existing_directory(value: str | Path, *, context: str) -> Path:
    path = Path(value)
    if path.is_symlink() or not path.is_dir():
        raise ProductionRefitError(f"{context} is missing or a symlink: {path}")
    resolved = path.resolve()
    if any(parent.is_symlink() for parent in (path, *path.parents) if parent.exists()):
        raise ProductionRefitError(f"{context} contains a symlink component")
    return resolved


def _strict_output_path(value: str | Path) -> Path:
    path = Path(value)
    if path.name in {"", ".", ".."} or path.is_symlink():
        raise ProductionRefitError("Production output path is unsafe")
    if path.exists():
        return _strict_existing_directory(path, context="production output")
    parent = path.parent.resolve()
    current = path.parent
    while True:
        if current.exists() and current.is_symlink():
            raise ProductionRefitError(
                "Production output parent contains a symlink component"
            )
        if current.exists() or current.parent == current:
            break
        current = current.parent
    if not current.is_dir():
        raise ProductionRefitError("Production output parent is not a directory")
    return parent / path.name


def _read_json(path: Path, *, context: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ProductionRefitError(f"{context} is missing or a symlink: {path}")
    try:
        value = json.loads(path.read_text(encoding="ascii"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProductionRefitError(f"{context} is invalid JSON") from exc
    if not isinstance(value, dict):
        raise ProductionRefitError(f"{context} must be a JSON object")
    return value


def _write_json(path: Path, value: Any) -> None:
    if path.exists():
        raise FileExistsError(f"Write-once artifact exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    ).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the strict standalone production-refit CLI."""

    parser = argparse.ArgumentParser(prog="python -m expansionrx_gpu.production_refit")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--freeze-manifest", required=True)
    run.add_argument("--assembly-dir", required=True)
    run.add_argument("--feature-snapshot-dir", required=True)
    run.add_argument("--output-dir", required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--output-dir", required=True)
    adapter = subparsers.add_parser("adapter-result")
    adapter.add_argument("--production-output-dir", required=True)
    adapter.add_argument("--variant", choices=VARIANTS, required=True)
    adapter.add_argument("--adapter-output-dir", required=True)
    frozen_route = subparsers.add_parser("frozen-route")
    frozen_route.add_argument("--production-output-dir", required=True)
    frozen_route.add_argument("--freeze-manifest", required=True)
    frozen_route.add_argument("--assembly-dir", required=True)
    frozen_route.add_argument("--feature-snapshot-dir", required=True)
    frozen_route.add_argument("--output-dir", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run, verify, or materialize one compatibility adapter result."""

    args = build_parser().parse_args(argv)
    if args.command == "run":
        result = run_production_refit(
            args.freeze_manifest,
            args.assembly_dir,
            args.feature_snapshot_dir,
            args.output_dir,
        )
        print(result.output_dir)
    elif args.command == "verify":
        result = verify_production_refit_output(args.output_dir)
        print(result.output_dir)
    elif args.command == "adapter-result":
        result = materialize_frozen_route_adapter_result(
            args.production_output_dir,
            args.variant,
            args.adapter_output_dir,
        )
        # DataFrames are not JSON; print the deterministic coverage only.
        print(
            json.dumps(
                {
                    "schema": result["schema"],
                    "members": len(result["members"]),
                    "predictions": len(result["predictions"]),
                },
                sort_keys=True,
            )
        )
    else:
        result = run_verified_frozen_route(
            args.production_output_dir,
            args.freeze_manifest,
            args.assembly_dir,
            args.feature_snapshot_dir,
            args.output_dir,
        )
        print(result.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
