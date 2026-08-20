"""Explicit, write-once task runner for the GPU development campaign.

This module is intentionally a collection of *single-stage* commands.  No
command invokes another campaign stage, discovers an in-house data location,
or accepts an in-house label argument.  Long endpoint campaigns retain only
successfully committed fold/seed subdirectories and may be invoked again to
reuse those exact successful outputs.

The module CLI is available as::

    python -m expansionrx_gpu.training_tasks --help
"""

from __future__ import annotations

import argparse
import importlib.metadata
import inspect
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .development import (
    DEVELOPMENT_SCHEMA,
    fit_final_xgboost,
    fit_morgan_baseline,
    load_development_assembly,
    make_development_folds,
    prepare_chemprop_artifacts,
    run_screening_fold,
    summarize_screening_tasks,
    validate_common_drop_states_on_public_validation,
)
from .models import ENDPOINTS, FINAL_ENSEMBLE_SEEDS, assert_shadow_free
from .screening import assign_empirical_states

TASK_SCHEMA = "expansionrx_gpu.training_task_runner.v1"
FREEZE_SCHEMA = "expansionrx_gpu.development_freeze_manifest.v1"
COMMANDS = (
    "make-folds",
    "screen-endpoint",
    "morgan-endpoint",
    "validate-drop",
    "xgb-development",
    "chemprop-prepare",
    "freeze-development",
)
XGBOOST_VARIANTS = ("xgboost_full", "xgboost_reduced")
CHEMPROP_VARIANTS = ("chemprop_full", "chemprop_reduced")
REQUIRED_VARIANTS = (*XGBOOST_VARIANTS, *CHEMPROP_VARIANTS)
PUBLIC_VALIDATION_COUNTS = {"LogD": 2270, "KSOL": 2170}
_DYNAMIC_FILES = {"heartbeat.json"}
# This exact runner and these two exact parent tasks are the already-started
# 2026-07-30 production S0 screens.  The runner's only differences from the
# independently reviewed successor are in Chemprop freeze-artifact validation,
# downstream of screening.  Compatibility is deliberately limited to these
# immutable batch identities; every other task still requires the current
# runner.
S0_LEGACY_SCREEN_RUNNER_SHA256 = (
    "4f3cc9574d1393de318b05a0b10ade885a00d82ca0766b475a3737fecfa98327"
)
S0_LEGACY_SCREEN_ASSEMBLY_SHA256 = (
    "86915cd7d93fefda89b7e1b4a11fd7dfc5afbfbed3b968c654d29039baa765c6"
)
S0_LEGACY_SCREEN_FOLDS_SHA256 = (
    "4c6032ffe5b9aeb47b8254ca961bd97b3e379cf54566a268ab80f275aa048480"
)
S0_LEGACY_SCREEN_PARENT_SHA256 = {
    "LogD": "de64a92014a6a614fc35750ac8a721dd89ee87f085335b993b5f530ec807f80e",
    "KSOL": "e7af17d51b56209e6bab445c476e152ba4c37fe5e8db804e54232a55b344793a",
}


@dataclass(frozen=True)
class TaskRun:
    """One completed or exactly reused task-run directory."""

    output: Path
    content_hash: str
    reused: bool


@dataclass(frozen=True)
class FreezeRun:
    """One completed or exactly reused development freeze manifest."""

    manifest: Path
    manifest_sha256: str
    reused: bool


def make_folds_task(
    assembly_dir: str | Path,
    output_dir: str | Path,
    *,
    strict_counts: bool = True,
    fold_builder: Callable[..., pd.DataFrame] | None = None,
) -> TaskRun:
    """Write the official-train five-fold assignment exactly once."""

    assembly_path = _development_path(assembly_dir)
    destination = _development_path(output_dir)
    assembly = load_development_assembly(assembly_path, strict_counts=strict_counts)
    builder = fold_builder or make_development_folds
    content = _task_content(
        "make_folds",
        assembly_manifest_sha256=assembly.manifest_sha256,
        strict_counts=bool(strict_counts),
        fold_builder=_callable_identity(builder),
        execution_mode=_execution_mode(
            strict_counts=strict_counts, fold_builder=fold_builder
        ),
    )

    def produce(root: Path) -> Mapping[str, Any]:
        folds = builder(assembly_path, strict_counts=strict_counts)
        _validate_folds_output(folds, assembly, strict_counts=strict_counts)
        folds.to_csv(root / "folds.csv", index=False)
        fold_counts = {
            str(int(fold)): int(count)
            for fold, count in folds["fold"].value_counts().sort_index().items()
        }
        _write_json_file(
            root / "fold_summary.json",
            {
                "official_split": "train",
                "n_folds": 5,
                "n_molecules": len(folds),
                "fold_counts": fold_counts,
                "stereochemistry_used": False,
            },
        )
        return {"n_folds": 5, "n_molecules": len(folds)}

    return _atomic_directory_task(destination, content, produce)


def screen_endpoint_task(
    assembly_dir: str | Path,
    folds_csv: str | Path,
    output_dir: str | Path,
    *,
    endpoint: str,
    estimator_factory: Callable | None = None,
    strict_counts: bool = True,
) -> TaskRun:
    """Sequentially run exactly five folds for one explicitly named endpoint."""

    endpoint_name = _endpoint(endpoint)
    assembly_path = _development_path(assembly_dir)
    fold_path = _development_path(folds_csv)
    destination = _development_path(output_dir)
    assembly = load_development_assembly(assembly_path, strict_counts=strict_counts)
    folds = pd.read_csv(fold_path)
    _validate_folds_output(folds, assembly, strict_counts=strict_counts)
    content = _task_content(
        "screen_endpoint",
        assembly_manifest_sha256=assembly.manifest_sha256,
        folds_sha256=_sha256_file(fold_path),
        endpoint=endpoint_name,
        folds=list(range(5)),
        model_seeds=list(FINAL_ENSEMBLE_SEEDS),
        estimator_factory=_callable_identity(estimator_factory),
        execution_mode=_execution_mode(
            strict_counts=strict_counts, estimator_factory=estimator_factory
        ),
        strict_counts=bool(strict_counts),
    )
    content_hash = _content_hash(content)
    reused = _open_resumable_task(destination, content, content_hash)
    if reused:
        return TaskRun(destination, content_hash, True)

    try:
        _heartbeat(
            destination,
            content_hash,
            "starting",
            endpoint=endpoint_name,
            completed_folds=[],
        )
        fold_dirs: list[Path] = []
        reused_folds: list[int] = []
        for fold in range(5):
            fold_dir = destination / f"fold_{fold}"
            _heartbeat(
                destination,
                content_hash,
                "running_fold",
                endpoint=endpoint_name,
                fold=fold,
                completed_folds=list(range(fold)),
            )
            result = run_screening_fold(
                assembly_path,
                folds,
                fold=fold,
                endpoint=endpoint_name,
                output_dir=fold_dir,
                estimator_factory=estimator_factory,
                strict_counts=strict_counts,
            )
            _ensure_screen_fold_ledger(
                fold_dir,
                execution_mode=str(content["execution_mode"]),
                screen_task_content_hash=content_hash,
                strict_counts=bool(strict_counts),
                estimator_factory=_callable_identity(estimator_factory),
            )
            fold_dirs.append(fold_dir)
            if result.reused:
                reused_folds.append(fold)
            _heartbeat(
                destination,
                content_hash,
                "fold_complete",
                endpoint=endpoint_name,
                fold=fold,
                completed_folds=list(range(fold + 1)),
                reused_folds=reused_folds,
            )
        _heartbeat(
            destination,
            content_hash,
            "summarizing",
            endpoint=endpoint_name,
            completed_folds=list(range(5)),
        )
        combined, states = _summarize_one_endpoint(fold_dirs, endpoint_name)
        _atomic_create_dataframe(destination / "pfi_calibrated_all.csv", combined)
        _atomic_create_dataframe(destination / "endpoint_states.csv", states)
        state_counts = {
            str(state): int(count)
            for state, count in states["state"].value_counts().sort_index().items()
        }
        _atomic_create_json(
            destination / "endpoint_summary.json",
            {
                "endpoint": endpoint_name,
                "folds": list(range(5)),
                "model_seeds": list(FINAL_ENSEMBLE_SEEDS),
                "state_counts": state_counts,
                "reused_folds": reused_folds,
            },
        )
        extra = {
            "endpoint": endpoint_name,
            "completed_folds": list(range(5)),
            "reused_folds": reused_folds,
        }
        _complete_resumable_task(destination, content_hash, extra)
        _heartbeat(
            destination,
            content_hash,
            "complete",
            endpoint=endpoint_name,
            completed_folds=list(range(5)),
        )
    except BaseException as exc:
        _heartbeat(
            destination,
            content_hash,
            "failed",
            endpoint=endpoint_name,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise
    return TaskRun(destination, content_hash, False)


def morgan_endpoint_task(
    assembly_dir: str | Path,
    output_dir: str | Path,
    *,
    endpoint: str,
    estimator_factory: Callable | None = None,
    fingerprint_builder: Callable[[Sequence[str]], np.ndarray] | None = None,
    strict_counts: bool = True,
) -> TaskRun:
    """Fit and persist one Morgan endpoint for all five fixed seeds."""

    endpoint_name = _endpoint(endpoint)
    assembly_path = _development_path(assembly_dir)
    destination = _development_path(output_dir)
    assembly = load_development_assembly(assembly_path, strict_counts=strict_counts)
    content = _task_content(
        "morgan_endpoint",
        assembly_manifest_sha256=assembly.manifest_sha256,
        endpoint=endpoint_name,
        seeds=list(FINAL_ENSEMBLE_SEEDS),
        estimator_factory=_callable_identity(estimator_factory),
        fingerprint_builder=_callable_identity(fingerprint_builder),
        execution_mode=_execution_mode(
            strict_counts=strict_counts,
            estimator_factory=estimator_factory,
            fingerprint_builder=fingerprint_builder,
        ),
        strict_counts=bool(strict_counts),
    )
    return _seed_model_campaign(
        destination,
        content,
        endpoint=endpoint_name,
        kind="morgan_baseline",
        fit_member=lambda seed: fit_morgan_baseline(
            assembly_path,
            endpoint=endpoint_name,
            seed=seed,
            estimator_factory=estimator_factory,
            fingerprint_builder=fingerprint_builder,
            strict_counts=strict_counts,
        ),
        require_preprocessor=False,
    )


def validate_drop_task(
    assembly_dir: str | Path,
    screen_dirs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    estimator_factory: Callable | None = None,
    strict_counts: bool = True,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
) -> TaskRun:
    """Summarize the ten screen directories and write the public gate once."""

    if len(screen_dirs) != 10:
        raise ValueError("validate-drop requires exactly ten --screen-dir values")
    assembly_path = _development_path(assembly_dir)
    destination = _development_path(output_dir)
    screens = tuple(_development_path(path) for path in screen_dirs)
    assembly = load_development_assembly(assembly_path, strict_counts=strict_counts)
    screen_hashes = _screen_task_hashes(
        screens, expected_assembly_sha256=assembly.manifest_sha256
    )
    screen_provenance = _screen_provenance(screens)
    content = _task_content(
        "validate_drop",
        assembly_manifest_sha256=assembly.manifest_sha256,
        screen_task_hashes=sorted(screen_hashes),
        screen_provenance=screen_provenance,
        estimator_factory=_callable_identity(estimator_factory),
        strict_counts=bool(strict_counts),
        n_bootstrap=int(n_bootstrap),
        confidence=float(confidence),
        execution_mode=_execution_mode(
            strict_counts=strict_counts, estimator_factory=estimator_factory
        ),
    )

    def produce(root: Path) -> Mapping[str, Any]:
        states, candidates = summarize_screening_tasks(screens)
        validation = validate_common_drop_states_on_public_validation(
            assembly_path,
            states,
            estimator_factory=estimator_factory,
            strict_counts=strict_counts,
            n_bootstrap=n_bootstrap,
            confidence=confidence,
        )
        states.to_csv(root / "endpoint_states.csv", index=False)
        candidates.to_csv(root / "common_candidate_groups.csv", index=False)
        validation.endpoint_results.to_csv(
            root / "public_validation_noninferiority.csv", index=False
        )
        gate = {
            "schema": TASK_SCHEMA,
            "kind": "accepted_drop_groups",
            "status": "success",
            "gate_complete": True,
            "candidate_drop_groups": list(validation.requested_drop_groups),
            "accepted_drop_groups": list(validation.accepted_drop_groups),
            "all_endpoints_noninferior": validation.all_endpoints_noninferior,
            "validation_content_hash": validation.content_hash,
            "empty_is_valid": True,
        }
        _write_json_file(root / "accepted_groups.json", gate)
        return {
            "candidate_group_count": len(validation.requested_drop_groups),
            "accepted_group_count": len(validation.accepted_drop_groups),
            "all_endpoints_noninferior": validation.all_endpoints_noninferior,
            "validation_content_hash": validation.content_hash,
        }

    return _atomic_directory_task(destination, content, produce)


def xgb_development_task(
    assembly_dir: str | Path,
    output_dir: str | Path,
    *,
    endpoint: str,
    feature_set: str,
    accepted_groups: str | Path | None = None,
    estimator_factory: Callable | None = None,
    strict_counts: bool = True,
) -> TaskRun:
    """Fit one full/reduced XGBoost endpoint for all five fixed seeds."""

    endpoint_name = _endpoint(endpoint)
    variant = _feature_set(feature_set)
    assembly_path = _development_path(assembly_dir)
    destination = _development_path(output_dir)
    assembly = load_development_assembly(assembly_path, strict_counts=strict_counts)
    drops, gate_record = _drop_gate_for_variant(variant, accepted_groups)
    content = _task_content(
        "xgb_development",
        assembly_manifest_sha256=assembly.manifest_sha256,
        endpoint=endpoint_name,
        feature_set=variant,
        accepted_group_gate=gate_record,
        drop_groups=list(drops),
        seeds=list(FINAL_ENSEMBLE_SEEDS),
        estimator_factory=_callable_identity(estimator_factory),
        canonical_assembly_path=str(assembly_path.resolve()),
        execution_mode=_execution_mode(
            strict_counts=strict_counts, estimator_factory=estimator_factory
        ),
        strict_counts=bool(strict_counts),
    )
    return _seed_model_campaign(
        destination,
        content,
        endpoint=endpoint_name,
        kind=f"xgboost_{variant}",
        fit_member=lambda seed: fit_final_xgboost(
            assembly_path,
            endpoint=endpoint_name,
            seed=seed,
            feature_set=variant,
            reduced_drop_groups=drops,
            estimator_factory=estimator_factory,
            strict_counts=strict_counts,
        ),
        require_preprocessor=True,
    )


def chemprop_prepare_task(
    assembly_dir: str | Path,
    output_dir: str | Path,
    *,
    feature_set: str,
    seed: int,
    accepted_groups: str | Path | None = None,
    strict_counts: bool = True,
) -> TaskRun:
    """Prepare one Chemprop seed without executing the generated command."""

    variant = _feature_set(feature_set)
    if int(seed) not in FINAL_ENSEMBLE_SEEDS:
        raise ValueError(f"seed must be one of {FINAL_ENSEMBLE_SEEDS}")
    assembly_path = _development_path(assembly_dir)
    destination = _development_path(output_dir)
    assembly = load_development_assembly(assembly_path, strict_counts=strict_counts)
    drops, gate_record = _drop_gate_for_variant(variant, accepted_groups)
    content = _task_content(
        "chemprop_prepare",
        assembly_manifest_sha256=assembly.manifest_sha256,
        feature_set=variant,
        seed=int(seed),
        accepted_group_gate=gate_record,
        drop_groups=list(drops),
        strict_counts=bool(strict_counts),
        execution="not_started",
        execution_mode=_execution_mode(strict_counts=strict_counts),
    )
    content_hash = _content_hash(content)
    runner_success = destination / "runner_success.json"
    if runner_success.is_file():
        _validate_success(destination, content_hash, success_name="runner_success.json")
        return TaskRun(destination, content_hash, True)

    artifacts = prepare_chemprop_artifacts(
        assembly_path,
        destination,
        variant=variant,
        seed=int(seed),
        reduced_drop_groups=drops,
        strict_counts=strict_counts,
    )
    if tuple(artifacts.command[:2]) != ("chemprop", "train"):
        raise RuntimeError("Chemprop preparation returned an unexpected command")
    _atomic_create_json(
        destination / "runner_task.json",
        {**content, "content_hash": content_hash},
    )
    files = _payload_ledger(
        destination,
        excluded={"runner_success.json", *tuple(_DYNAMIC_FILES)},
    )
    _atomic_create_json(
        runner_success,
        {
            "status": "success",
            "execution": "not_started",
            "content_hash": content_hash,
            "prepared_content_hash": artifacts.content_hash,
            "files": files,
        },
    )
    return TaskRun(destination, content_hash, False)


def freeze_development_task(
    variant_dirs: Mapping[str, str | Path],
    accepted_groups: str | Path,
    output_manifest: str | Path,
) -> FreezeRun:
    """Freeze only a complete four-variant, shadow-free development grid."""

    if set(variant_dirs) != set(REQUIRED_VARIANTS):
        missing = sorted(set(REQUIRED_VARIANTS) - set(variant_dirs))
        extra = sorted(set(variant_dirs) - set(REQUIRED_VARIANTS))
        raise ValueError(
            f"freeze requires exactly {REQUIRED_VARIANTS}; missing={missing}, extra={extra}"
        )
    gate_groups, gate_record = _read_accepted_groups(accepted_groups)
    gate_task = _read_json(Path(str(gate_record["path"])).parent / "task.json")
    _require_production_task(
        gate_task,
        Path(str(gate_record["path"])).parent / "task.json",
        default_injectables=("estimator_factory",),
    )
    _require_production_screen_provenance(gate_task)
    assert_shadow_free(gate_groups)
    variant_records: dict[str, Any] = {}
    for name in REQUIRED_VARIANTS:
        root = _development_path(variant_dirs[name])
        if not root.is_dir():
            raise ValueError(f"variant directory does not exist: {root}")
        if name in XGBOOST_VARIANTS:
            completion = _validate_xgboost_variant(root, name, gate_groups, gate_record)
        else:
            completion = _validate_chemprop_variant(
                root, name, gate_groups, gate_record
            )
        shadows = _find_shadow_features(root)
        if shadows:
            raise ValueError(
                f"{name} contains forbidden shadow features: {shadows[:5]}"
            )
        variant_records[name] = {
            "root": str(root.resolve()),
            "completion": completion,
            "files": _payload_ledger(root),
        }

    assembly_hashes = {
        str(record["completion"]["assembly_manifest_sha256"])
        for record in variant_records.values()
    }
    if assembly_hashes != {str(gate_record["assembly_manifest_sha256"])}:
        raise ValueError(
            "all four variants and the accepted-group gate must share one "
            "assembly manifest"
        )
    gate_hashes = {
        str(record["completion"]["accepted_group_gate_sha256"])
        for record in variant_records.values()
    }
    if gate_hashes != {str(gate_record["sha256"])}:
        raise ValueError(
            "all four variants must point to the supplied accepted-group gate"
        )
    for endpoint in ENDPOINTS:
        prediction_hashes = {
            str(record["completion"]["prediction_id_sha256"][endpoint])
            for record in variant_records.values()
        }
        if len(prediction_hashes) != 1:
            raise ValueError(
                f"four-variant public-validation IDs differ for {endpoint}"
            )

    manifest: dict[str, Any] = {
        "schema": FREEZE_SCHEMA,
        "accepted_drop_gate": gate_record,
        "accepted_drop_groups": list(gate_groups),
        "variants": variant_records,
        "required_endpoints": list(ENDPOINTS),
        "required_seeds": list(FINAL_ENSEMBLE_SEEDS),
        "shadow_features_allowed": False,
        "implementation_sha256": _sha256_file(Path(__file__)),
    }
    manifest_hash = _content_hash(manifest)
    manifest["manifest_sha256"] = manifest_hash
    destination = _development_path(output_manifest)
    if destination.exists():
        existing = _read_json(destination)
        if existing.get("manifest_sha256") != manifest_hash:
            raise FileExistsError(
                f"write-once freeze manifest already exists with different content: {destination}"
            )
        return FreezeRun(destination, manifest_hash, True)
    _atomic_create_json(destination, manifest)
    return FreezeRun(destination, manifest_hash, False)


def _seed_model_campaign(
    destination: Path,
    content: Mapping[str, Any],
    *,
    endpoint: str,
    kind: str,
    fit_member: Callable[[int], Any],
    require_preprocessor: bool,
) -> TaskRun:
    content_hash = _content_hash(content)
    reused = _open_resumable_task(destination, content, content_hash)
    if reused:
        return TaskRun(destination, content_hash, True)
    reused_seeds: list[int] = []
    try:
        for index, seed in enumerate(FINAL_ENSEMBLE_SEEDS):
            _heartbeat(
                destination,
                content_hash,
                "running_seed",
                endpoint=endpoint,
                seed=seed,
                completed_seeds=list(FINAL_ENSEMBLE_SEEDS[:index]),
            )
            seed_dir = destination / f"seed_{seed}"
            member_content = _task_content(
                "model_member",
                parent_content_hash=content_hash,
                model_kind=kind,
                endpoint=endpoint,
                seed=seed,
                execution_mode=str(content["execution_mode"]),
                strict_counts=bool(content["strict_counts"]),
            )

            def produce(root: Path, member_seed: int = seed) -> Mapping[str, Any]:
                result = fit_member(member_seed)
                if result.endpoint != endpoint or int(result.seed) != member_seed:
                    raise RuntimeError(
                        "Model result does not match requested endpoint/seed"
                    )
                if require_preprocessor and result.preprocessor is None:
                    raise RuntimeError(
                        "XGBoost member is missing its fitted preprocessor"
                    )
                joblib.dump(result.estimator, root / "estimator.joblib", compress=3)
                if result.preprocessor is not None:
                    joblib.dump(
                        result.preprocessor,
                        root / "preprocessor.joblib",
                        compress=3,
                    )
                result.validation_predictions.to_csv(
                    root / "validation_predictions.csv", index=False
                )
                metadata = {
                    "schema": TASK_SCHEMA,
                    "kind": "xgboost_development_member"
                    if require_preprocessor
                    else "morgan_development_member",
                    "model_kind": kind,
                    "endpoint": result.endpoint,
                    "seed": result.seed,
                    "feature_set": result.feature_set,
                    "feature_names": list(result.feature_names),
                    "dropped_groups": list(result.dropped_groups),
                    "scientific_content_hash": result.content_hash,
                    "best_iteration": result.best_iteration,
                    "frozen_parameters": _frozen_estimator_parameters(
                        result.estimator
                    ),
                }
                _write_json_file(root / "metadata.json", metadata)
                return {
                    "endpoint": result.endpoint,
                    "seed": result.seed,
                    "feature_set": result.feature_set,
                    "best_iteration": result.best_iteration,
                    "scientific_content_hash": result.content_hash,
                }

            member = _atomic_directory_task(seed_dir, member_content, produce)
            if member.reused:
                reused_seeds.append(seed)
            _heartbeat(
                destination,
                content_hash,
                "seed_complete",
                endpoint=endpoint,
                seed=seed,
                completed_seeds=list(FINAL_ENSEMBLE_SEEDS[: index + 1]),
                reused_seeds=reused_seeds,
            )
        _complete_resumable_task(
            destination,
            content_hash,
            {
                "endpoint": endpoint,
                "seeds": list(FINAL_ENSEMBLE_SEEDS),
                "reused_seeds": reused_seeds,
            },
        )
        _heartbeat(
            destination,
            content_hash,
            "complete",
            endpoint=endpoint,
            completed_seeds=list(FINAL_ENSEMBLE_SEEDS),
        )
    except BaseException as exc:
        _heartbeat(
            destination,
            content_hash,
            "failed",
            endpoint=endpoint,
            error_type=type(exc).__name__,
            error=str(exc),
        )
        raise
    return TaskRun(destination, content_hash, False)


def _atomic_directory_task(
    destination: Path,
    content: Mapping[str, Any],
    producer: Callable[[Path], Mapping[str, Any] | None],
) -> TaskRun:
    content_hash = _content_hash(content)
    if destination.exists():
        _validate_success(destination, content_hash)
        return TaskRun(destination, content_hash, True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    )
    try:
        extra = dict(producer(temporary) or {})
        _write_json_file(
            temporary / "task.json", {**content, "content_hash": content_hash}
        )
        files = _payload_ledger(
            temporary, excluded={"success.json", *tuple(_DYNAMIC_FILES)}
        )
        _write_json_file(
            temporary / "success.json",
            {
                "status": "success",
                "content_hash": content_hash,
                "files": files,
                **extra,
            },
        )
        if destination.exists():
            raise FileExistsError(
                f"task output appeared during execution: {destination}"
            )
        os.rename(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return TaskRun(destination, content_hash, False)


def _open_resumable_task(
    destination: Path,
    content: Mapping[str, Any],
    content_hash: str,
) -> bool:
    if (destination / "success.json").is_file():
        _validate_success(destination, content_hash)
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_dir() or not (destination / "task.json").is_file():
            raise FileExistsError(
                f"incomplete output lacks its write-once task contract: {destination}"
            )
        task = _read_json(destination / "task.json")
        if task.get("content_hash") != content_hash:
            raise FileExistsError(
                f"incomplete output has a different content hash: {destination}"
            )
    else:
        destination.mkdir()
        _atomic_create_json(
            destination / "task.json",
            {**content, "content_hash": content_hash},
        )
    return False


def _complete_resumable_task(
    destination: Path,
    content_hash: str,
    extra: Mapping[str, Any],
) -> None:
    files = _payload_ledger(
        destination, excluded={"success.json", *tuple(_DYNAMIC_FILES)}
    )
    _atomic_create_json(
        destination / "success.json",
        {
            "status": "success",
            "content_hash": content_hash,
            "files": files,
            **dict(extra),
        },
    )


def _validate_success(
    root: Path,
    expected_hash: str,
    *,
    success_name: str = "success.json",
    allowed_unlisted: Sequence[str] = (),
) -> Mapping[str, Any]:
    if not root.is_dir():
        raise FileExistsError(f"task output is not a directory: {root}")
    path = root / success_name
    if not path.is_file():
        raise FileExistsError(f"task output exists without {success_name}: {root}")
    success = _read_json(path)
    if success.get("status") != "success":
        raise FileExistsError(f"task output is not successful: {root}")
    if success.get("content_hash") != expected_hash:
        raise FileExistsError(f"successful output has a different content hash: {root}")
    files = success.get("files")
    if not isinstance(files, list):
        raise TypeError(f"success file ledger is missing: {path}")
    recorded_paths: set[str] = set()
    for record in files:
        if not isinstance(record, Mapping):
            raise TypeError(f"invalid file ledger record: {path}")
        relative = _safe_ledger_path(record.get("path"), path)
        if relative in recorded_paths:
            raise ValueError(f"duplicate success-ledger path: {relative}")
        recorded_paths.add(relative)
        payload = root / relative
        if (
            not payload.is_file()
            or record.get("sha256") != _sha256_file(payload)
            or int(record.get("size_bytes", -1)) != payload.stat().st_size
        ):
            raise ValueError(f"successful payload hash mismatch: {payload}")
    actual_paths = {
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file()
        and item.name not in _DYNAMIC_FILES
        and item.relative_to(root).as_posix() != success_name
        and not _matches_allowed_path(
            item.relative_to(root).as_posix(), allowed_unlisted
        )
    }
    recorded_required = {
        value
        for value in recorded_paths
        if not _matches_allowed_path(value, allowed_unlisted)
    }
    if recorded_required != actual_paths:
        raise ValueError(
            f"success file ledger is incomplete for {root}: "
            f"missing={sorted(actual_paths - recorded_required)[:5]}, "
            f"extra={sorted(recorded_required - actual_paths)[:5]}"
        )
    return success


def _validate_task_contract(
    task: Mapping[str, Any],
    *,
    expected_schema: str,
    expected_kind: str,
    context: Path,
) -> str:
    if task.get("schema") != expected_schema or task.get("kind") != expected_kind:
        raise ValueError(f"task schema/kind mismatch: {context}")
    recorded = task.get("content_hash")
    if not _is_sha256(recorded):
        raise ValueError(f"task content_hash is invalid: {context}")
    unsigned = {key: value for key, value in task.items() if key != "content_hash"}
    if _content_hash(unsigned) != recorded:
        raise ValueError(f"task content_hash does not match its content: {context}")
    _assert_no_private_labels(task, context=str(context))
    return str(recorded)


def _require_current_runner(task: Mapping[str, Any], context: Path) -> None:
    if task.get("runner_implementation_sha256") != _sha256_file(Path(__file__)):
        raise ValueError(
            f"task was not produced by this task-runner version: {context}"
        )


def _require_screen_compatible_runner(
    task: Mapping[str, Any], context: Path
) -> None:
    """Accept only the current runner or one reviewed production S0 runner."""

    observed = task.get("runner_implementation_sha256")
    if observed == _sha256_file(Path(__file__)):
        return
    if observed != S0_LEGACY_SCREEN_RUNNER_SHA256:
        raise ValueError(
            f"screen task was not produced by a compatible task-runner: {context}"
        )
    endpoint = _endpoint(str(task.get("endpoint")))
    if (
        task.get("kind") not in {"screen_endpoint", "screen_fold_ledger"}
        or task.get("execution_mode") != "production"
        or task.get("strict_counts") is not True
        or task.get("estimator_factory") != "default"
        or task.get("assembly_manifest_sha256")
        != S0_LEGACY_SCREEN_ASSEMBLY_SHA256
    ):
        raise ValueError(
            f"legacy screen compatibility requires an exact production contract: {context}"
        )
    if task.get("kind") == "screen_endpoint":
        if (
            task.get("content_hash") != S0_LEGACY_SCREEN_PARENT_SHA256[endpoint]
            or task.get("folds") != list(range(5))
            or task.get("model_seeds") != list(FINAL_ENSEMBLE_SEEDS)
            or task.get("folds_sha256") != S0_LEGACY_SCREEN_FOLDS_SHA256
        ):
            raise ValueError(
                f"legacy screen endpoint contract is incomplete: {context}"
            )
        return
    if (
        int(task.get("fold", -1)) not in range(5)
        or not _is_sha256(task.get("scientific_content_hash"))
        or not _is_sha256(task.get("pfi_calibrated_sha256"))
        or task.get("screen_task_content_hash")
        != S0_LEGACY_SCREEN_PARENT_SHA256[endpoint]
    ):
        raise ValueError(f"legacy screen fold contract is incomplete: {context}")


def _require_production_task(
    task: Mapping[str, Any],
    context: Path,
    *,
    default_injectables: Sequence[str] = (),
) -> None:
    """Reject test hooks before a task is allowed into a freeze manifest."""

    if task.get("execution_mode") != "production":
        raise ValueError(f"test-injected task cannot enter production freeze: {context}")
    if task.get("strict_counts") is not True:
        raise ValueError(f"production freeze requires strict_counts=True: {context}")
    for field in default_injectables:
        if task.get(field) != "default":
            raise ValueError(
                f"production freeze requires the default {field}: {context}"
            )


def _ledger_by_path(
    success: Mapping[str, Any], context: Path
) -> dict[str, Mapping[str, Any]]:
    files = success.get("files")
    if not isinstance(files, list):
        raise TypeError(f"success file ledger is missing: {context}")
    result: dict[str, Mapping[str, Any]] = {}
    for record in files:
        if not isinstance(record, Mapping):
            raise TypeError(f"invalid file ledger record: {context}")
        relative = _safe_ledger_path(record.get("path"), context)
        if relative in result:
            raise ValueError(f"duplicate success-ledger path: {relative}")
        result[relative] = record
    return result


def _safe_ledger_path(value: Any, context: Path) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"invalid success-ledger path: {context}")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"unsafe success-ledger path: {value}")
    normalized = relative.as_posix()
    if normalized in {"", "."}:
        raise ValueError(f"invalid success-ledger path: {value}")
    return normalized


def _matches_allowed_path(value: str, allowed: Sequence[str]) -> bool:
    return any(
        value == prefix.rstrip("/") or value.startswith(prefix.rstrip("/") + "/")
        for prefix in allowed
    )


def _summarize_one_endpoint(
    fold_dirs: Sequence[Path], endpoint: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(fold_dirs) != 5:
        raise ValueError("one endpoint summary requires five fold directories")
    tables: list[pd.DataFrame] = []
    observed: set[int] = set()
    assembly_hashes: set[str] = set()
    for root in fold_dirs:
        record = _validate_screen_fold(root)
        if record["endpoint"] != endpoint:
            raise ValueError(f"screen fold endpoint mismatch: {root}")
        fold = int(record["fold"])
        if fold in observed:
            raise ValueError(f"duplicate screen fold: {fold}")
        observed.add(fold)
        assembly_hashes.add(str(record["assembly_manifest_sha256"]))
        tables.append(record["pfi"])
    if observed != set(range(5)) or len(assembly_hashes) != 1:
        raise ValueError("screen endpoint fold grid is incomplete or inconsistent")
    combined = pd.concat(tables, ignore_index=True)
    states = assign_empirical_states(combined)
    if set(states["endpoint"].astype(str)) != {endpoint}:
        raise ValueError("endpoint state summary contains another endpoint")
    return combined, states


def _screen_task_hashes(
    screen_dirs: Sequence[Path],
    *,
    expected_assembly_sha256: str | None = None,
) -> tuple[str, ...]:
    values: list[str] = []
    grid: set[tuple[str, int]] = set()
    assemblies: set[str] = set()
    for root in screen_dirs:
        record = _validate_screen_fold(root)
        key = (str(record["endpoint"]), int(record["fold"]))
        if key in grid:
            raise ValueError(f"duplicate screen endpoint/fold: {key}")
        grid.add(key)
        assemblies.add(str(record["assembly_manifest_sha256"]))
        values.append(str(record["scientific_content_hash"]))
    expected_grid = {(endpoint, fold) for endpoint in ENDPOINTS for fold in range(5)}
    if grid != expected_grid:
        raise ValueError(
            f"screen task grid is incomplete: {sorted(expected_grid - grid)}"
        )
    if len(assemblies) != 1:
        raise ValueError("the ten screen tasks do not share one assembly manifest")
    if expected_assembly_sha256 is not None and assemblies != {
        expected_assembly_sha256
    }:
        raise ValueError("screen tasks and validate-drop assembly manifests differ")
    if len(set(values)) != 10:
        raise ValueError("the ten screen tasks must have distinct content hashes")
    return tuple(values)


def _screen_provenance(screen_dirs: Sequence[Path]) -> list[dict[str, Any]]:
    """Bind validate-drop to the runner-owned screen contracts it consumed."""

    records: list[dict[str, Any]] = []
    for root in screen_dirs:
        task_path = root / "runner_task.json"
        runner_task = _read_json(task_path)
        runner_hash = _validate_task_contract(
            runner_task,
            expected_schema=TASK_SCHEMA,
            expected_kind="screen_fold_ledger",
            context=task_path,
        )
        _require_screen_compatible_runner(runner_task, task_path)
        parent_path = root.parent / "task.json"
        parent_hash: str | None = None
        parent_mode = "test_injected"
        parent_factory: str | None = None
        if parent_path.is_file():
            parent_task = _read_json(parent_path)
            if parent_task.get("kind") == "screen_endpoint":
                parent_hash = _validate_task_contract(
                    parent_task,
                    expected_schema=TASK_SCHEMA,
                    expected_kind="screen_endpoint",
                    context=parent_path,
                )
                _require_screen_compatible_runner(parent_task, parent_path)
                if (
                    runner_task.get("runner_implementation_sha256")
                    != parent_task.get("runner_implementation_sha256")
                ):
                    raise ValueError(
                        "screen fold and parent runner versions differ"
                    )
                parent_mode = str(parent_task.get("execution_mode"))
                parent_factory = parent_task.get("estimator_factory")
                if runner_task.get("screen_task_content_hash") != parent_hash:
                    raise ValueError("screen fold ledger is not bound to its parent task")
        records.append(
            {
                "endpoint": runner_task.get("endpoint"),
                "fold": runner_task.get("fold"),
                "runner_content_hash": runner_hash,
                "screen_task_content_hash": parent_hash,
                "execution_mode": parent_mode,
                "estimator_factory": parent_factory,
            }
        )
    return sorted(records, key=lambda item: (str(item["endpoint"]), int(item["fold"])))


def _require_production_screen_provenance(task: Mapping[str, Any]) -> None:
    records = task.get("screen_provenance")
    if not isinstance(records, list) or len(records) != 10:
        raise ValueError("production freeze requires ten bound screen contracts")
    expected = {(endpoint, fold) for endpoint in ENDPOINTS for fold in range(5)}
    observed: set[tuple[str, int]] = set()
    hashes: set[str] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("production freeze screen provenance is invalid")
        endpoint = _endpoint(str(record.get("endpoint")))
        fold = int(record.get("fold", -1))
        if record.get("execution_mode") != "production":
            raise ValueError("test-injected screen task cannot enter production freeze")
        if record.get("estimator_factory") != "default":
            raise ValueError("production freeze requires the default screen estimator_factory")
        runner_hash = record.get("runner_content_hash")
        parent_hash = record.get("screen_task_content_hash")
        if not _is_sha256(runner_hash) or not _is_sha256(parent_hash):
            raise ValueError("production freeze screen provenance hash is invalid")
        observed.add((endpoint, fold))
        hashes.add(str(parent_hash))
    if observed != expected or len(hashes) != len(ENDPOINTS):
        raise ValueError("production freeze screen provenance grid is incomplete")


def _ensure_screen_fold_ledger(
    root: Path,
    *,
    execution_mode: str,
    screen_task_content_hash: str,
    strict_counts: bool,
    estimator_factory: str,
) -> None:
    """Add the runner-owned immutable ledger around a scientific fold output."""

    task = _read_json(root / "task.json")
    scientific_hash = _validate_task_contract(
        task,
        expected_schema=DEVELOPMENT_SCHEMA,
        expected_kind="screening_fold",
        context=root / "task.json",
    )
    success = _read_json(root / "success.json")
    if (
        success.get("status") != "success"
        or success.get("content_hash") != scientific_hash
    ):
        raise ValueError(f"screen fold scientific task/success mismatch: {root}")
    pfi_path = root / "pfi_calibrated.csv"
    _validate_pfi_table(
        pd.read_csv(pfi_path),
        endpoint=_endpoint(str(task.get("endpoint"))),
        fold=int(task.get("fold")),
        context=pfi_path,
    )
    ledger_content = _task_content(
        "screen_fold_ledger",
        scientific_content_hash=scientific_hash,
        assembly_manifest_sha256=task.get("assembly_manifest_sha256"),
        endpoint=task.get("endpoint"),
        fold=task.get("fold"),
        pfi_calibrated_sha256=_sha256_file(pfi_path),
        execution_mode=execution_mode,
        screen_task_content_hash=screen_task_content_hash,
        strict_counts=bool(strict_counts),
        estimator_factory=estimator_factory,
    )
    runner_hash = _content_hash(ledger_content)
    if (root / "runner_success.json").is_file():
        runner_task = _read_json(root / "runner_task.json")
        observed = _validate_task_contract(
            runner_task,
            expected_schema=TASK_SCHEMA,
            expected_kind="screen_fold_ledger",
            context=root / "runner_task.json",
        )
        _require_current_runner(runner_task, root / "runner_task.json")
        if observed != runner_hash:
            raise ValueError(f"screen fold runner ledger contract changed: {root}")
        _validate_success(root, runner_hash, success_name="runner_success.json")
        return
    _atomic_create_json(
        root / "runner_task.json",
        {**ledger_content, "content_hash": runner_hash},
    )
    files = _payload_ledger(
        root, excluded={"runner_success.json", *tuple(_DYNAMIC_FILES)}
    )
    _atomic_create_json(
        root / "runner_success.json",
        {
            "status": "success",
            "content_hash": runner_hash,
            "scientific_content_hash": scientific_hash,
            "files": files,
        },
    )


def _validate_screen_fold(root: Path) -> dict[str, Any]:
    task = _read_json(root / "task.json")
    scientific_hash = _validate_task_contract(
        task,
        expected_schema=DEVELOPMENT_SCHEMA,
        expected_kind="screening_fold",
        context=root / "task.json",
    )
    scientific_success = _read_json(root / "success.json")
    if (
        scientific_success.get("status") != "success"
        or scientific_success.get("content_hash") != scientific_hash
    ):
        raise ValueError(f"screen fold scientific task/success mismatch: {root}")
    runner_task = _read_json(root / "runner_task.json")
    runner_hash = _validate_task_contract(
        runner_task,
        expected_schema=TASK_SCHEMA,
        expected_kind="screen_fold_ledger",
        context=root / "runner_task.json",
    )
    _require_screen_compatible_runner(runner_task, root / "runner_task.json")
    runner_success = _validate_success(
        root, runner_hash, success_name="runner_success.json"
    )
    if (
        runner_task.get("scientific_content_hash") != scientific_hash
        or runner_success.get("scientific_content_hash") != scientific_hash
    ):
        raise ValueError(f"screen fold runner/scientific hash mismatch: {root}")
    endpoint = _endpoint(str(task.get("endpoint")))
    fold = int(task.get("fold"))
    if (
        runner_task.get("endpoint") != endpoint
        or int(runner_task.get("fold", -1)) != fold
        or runner_task.get("assembly_manifest_sha256")
        != task.get("assembly_manifest_sha256")
    ):
        raise ValueError(f"screen fold runner/scientific metadata mismatch: {root}")
    pfi_path = root / "pfi_calibrated.csv"
    pfi_sha256 = _sha256_file(pfi_path)
    if runner_task.get("pfi_calibrated_sha256") != pfi_sha256:
        raise ValueError(f"screen fold PFI hash mismatch: {root}")
    ledger = _ledger_by_path(runner_success, root / "runner_success.json")
    pfi_record = ledger.get("pfi_calibrated.csv")
    if (
        pfi_record is None
        or pfi_record.get("sha256") != pfi_sha256
        or int(pfi_record.get("size_bytes", -1)) != pfi_path.stat().st_size
    ):
        raise ValueError(f"screen fold PFI is absent from its file ledger: {root}")
    table = pd.read_csv(pfi_path)
    _validate_pfi_table(table, endpoint=endpoint, fold=fold, context=pfi_path)
    assembly_hash = task.get("assembly_manifest_sha256")
    if not _is_sha256(assembly_hash):
        raise ValueError(f"screen fold assembly manifest hash is invalid: {root}")
    return {
        "scientific_content_hash": scientific_hash,
        "assembly_manifest_sha256": str(assembly_hash),
        "endpoint": endpoint,
        "fold": fold,
        "pfi": table,
    }


def _validate_pfi_table(
    table: pd.DataFrame,
    *,
    endpoint: str,
    fold: int,
    context: Path,
) -> None:
    required = {
        "endpoint",
        "fold",
        "seed",
        "repeat",
        "group_id",
        "raw",
        "shadow_q95",
        "gap",
        "width_normalized",
    }
    if table.empty or not required.issubset(table):
        raise ValueError(f"screen PFI table lacks its basic contract: {context}")
    if (
        set(table["endpoint"].astype(str)) != {endpoint}
        or set(pd.to_numeric(table["fold"], errors="raise").astype(int)) != {fold}
        or set(pd.to_numeric(table["seed"], errors="raise").astype(int))
        != set(FINAL_ENSEMBLE_SEEDS)
    ):
        raise ValueError(f"screen PFI endpoint/fold/seed contract differs: {context}")
    group_ids = table["group_id"].astype(str)
    if group_ids.str.len().eq(0).any() or group_ids.map(_is_shadow_name).any():
        raise ValueError(f"screen calibrated PFI has invalid real group IDs: {context}")
    for column in ("raw", "shadow_q95", "gap", "width_normalized"):
        values = pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"screen PFI {column} is not finite: {context}")
    keys = table.loc[:, ["seed", "group_id", "repeat"]].copy()
    keys["seed"] = pd.to_numeric(keys["seed"], errors="raise").astype(int)
    keys["repeat"] = pd.to_numeric(keys["repeat"], errors="raise").astype(int)
    if keys.duplicated().any():
        raise ValueError(f"screen PFI contains duplicate repeat units: {context}")
    expected_repeats = set(range(30))
    for (_seed, _group), unit in keys.groupby(["seed", "group_id"], sort=False):
        if set(unit["repeat"]) != expected_repeats:
            raise ValueError(f"screen PFI repeat coverage is incomplete: {context}")
    groups_by_seed = {
        int(seed): set(frame["group_id"].astype(str))
        for seed, frame in table.groupby("seed", sort=False)
    }
    if len({frozenset(groups) for groups in groups_by_seed.values()}) != 1:
        raise ValueError(f"screen PFI group coverage differs by seed: {context}")


def _drop_gate_for_variant(
    feature_set: str, accepted_groups: str | Path | None
) -> tuple[tuple[str, ...], Mapping[str, Any] | None]:
    if accepted_groups is None:
        raise ValueError(
            "full and reduced development tasks require --accepted-groups "
            "from validate-drop"
        )
    groups, gate = _read_accepted_groups(accepted_groups)
    return (() if feature_set == "full" else groups), gate


def _read_accepted_groups(
    value: str | Path,
) -> tuple[tuple[str, ...], Mapping[str, Any]]:
    path = _development_path(value)
    if path.is_dir():
        path = path / "accepted_groups.json"
    if path.name != "accepted_groups.json":
        raise ValueError(
            "accepted groups must be the accepted_groups.json output of validate-drop"
        )
    root = path.parent
    task = _read_json(root / "task.json")
    _validate_task_contract(
        task,
        expected_schema=TASK_SCHEMA,
        expected_kind="validate_drop",
        context=root / "task.json",
    )
    _require_current_runner(task, root / "task.json")
    task_hash = str(task["content_hash"])
    assembly_hash = task.get("assembly_manifest_sha256")
    if not _is_sha256(assembly_hash):
        raise ValueError(f"validate-drop assembly manifest hash is invalid: {root}")
    success = _validate_success(root, task_hash)
    if success.get("all_endpoints_noninferior") not in {True, False}:
        raise ValueError(f"validate-drop success decision is invalid: {root}")
    ledger = _ledger_by_path(success, root / "success.json")
    accepted_record = ledger.get("accepted_groups.json")
    if accepted_record is None:
        raise ValueError("validate-drop success ledger omits accepted_groups.json")
    gate = _read_json(path)
    _assert_no_private_labels(gate, context=str(path))
    if (
        gate.get("schema") != TASK_SCHEMA
        or gate.get("kind") != "accepted_drop_groups"
        or gate.get("status") != "success"
        or gate.get("gate_complete") is not True
    ):
        raise ValueError(f"accepted-group gate is not complete: {path}")
    validation_hash = gate.get("validation_content_hash")
    if not _is_sha256(validation_hash):
        raise ValueError(f"accepted-group validation_content_hash is invalid: {path}")
    if success.get("validation_content_hash") != validation_hash:
        raise ValueError("accepted-group gate and parent validation hashes differ")
    groups = gate.get("accepted_drop_groups")
    if not isinstance(groups, list) or any(
        not isinstance(item, str) for item in groups
    ):
        raise ValueError(f"accepted_drop_groups must be a JSON string list: {path}")
    normalized = tuple(dict.fromkeys(groups))
    if len(normalized) != len(groups):
        raise ValueError(f"accepted_drop_groups contains duplicates: {path}")
    assert_shadow_free(normalized)
    candidates = gate.get("candidate_drop_groups")
    if not isinstance(candidates, list) or any(
        not isinstance(item, str) for item in candidates
    ):
        raise ValueError(f"candidate_drop_groups must be a JSON string list: {path}")
    decision = gate.get("all_endpoints_noninferior")
    if decision not in {True, False}:
        raise ValueError(f"accepted-group noninferiority decision is invalid: {path}")
    if (
        (decision is True and tuple(candidates) != normalized)
        or (decision is False and normalized)
        or (normalized and success.get("all_endpoints_noninferior") is not True)
    ):
        raise ValueError(
            "accepted groups do not match the all-endpoint noninferiority decision"
        )
    if success.get("all_endpoints_noninferior") is not decision:
        raise ValueError("accepted-group gate and parent success decision differ")
    if int(success.get("accepted_group_count", -1)) != len(normalized):
        raise ValueError("accepted-group gate and parent success count differ")
    if int(success.get("candidate_group_count", -1)) != len(candidates):
        raise ValueError("candidate-group gate and parent success count differ")
    validation_path = root / "public_validation_noninferiority.csv"
    validation_table = pd.read_csv(validation_path)
    if not {"endpoint", "noninferior"}.issubset(validation_table):
        raise ValueError("validate-drop noninferiority table is incomplete")
    if set(validation_table["endpoint"].astype(str)) != set(ENDPOINTS) or len(
        validation_table
    ) != len(ENDPOINTS):
        raise ValueError("validate-drop noninferiority endpoint grid is incomplete")
    endpoint_decisions = _boolean_mask(validation_table["noninferior"], validation_path)
    if bool(endpoint_decisions.all()) is not decision:
        raise ValueError("validate-drop table and accepted-group decision differ")
    if (
        accepted_record.get("sha256") != _sha256_file(path)
        or int(accepted_record.get("size_bytes", -1)) != path.stat().st_size
    ):
        raise ValueError("accepted-group file does not match its success ledger")
    return normalized, {
        "path": str(path.resolve()),
        "sha256": _sha256_file(path),
        "size_bytes": path.stat().st_size,
        "task_content_hash": task_hash,
        "assembly_manifest_sha256": assembly_hash,
        "validation_content_hash": validation_hash,
        "accepted_group_count": len(normalized),
        "gate_complete": True,
    }


def _validate_xgboost_variant(
    root: Path,
    variant: str,
    accepted_groups: Sequence[str],
    gate_record: Mapping[str, Any],
) -> Mapping[str, Any]:
    expected_feature_set = variant.removeprefix("xgboost_")
    expected_drops = tuple(accepted_groups) if expected_feature_set == "reduced" else ()
    campaigns: dict[str, Path] = {}
    prediction_ids: dict[str, set[str]] = {}
    member_count = 0
    for task_path in root.rglob("task.json"):
        candidate = _read_json(task_path)
        if candidate.get("kind") != "xgb_development":
            continue
        campaign_hash = _validate_task_contract(
            candidate,
            expected_schema=TASK_SCHEMA,
            expected_kind="xgb_development",
            context=task_path,
        )
        _require_current_runner(candidate, task_path)
        _require_production_task(
            candidate, task_path, default_injectables=("estimator_factory",)
        )
        campaign = task_path.parent
        replay_assembly = _load_xgb_replay_assembly(candidate, task_path)
        campaign_success = _validate_success(campaign, campaign_hash)
        endpoint = _endpoint(str(candidate.get("endpoint")))
        if endpoint in campaigns:
            raise ValueError(f"duplicate XGBoost endpoint campaign: {endpoint}")
        campaigns[endpoint] = campaign
        if (
            candidate.get("feature_set") != expected_feature_set
            or tuple(candidate.get("drop_groups", ())) != expected_drops
            or tuple(candidate.get("seeds", ())) != FINAL_ENSEMBLE_SEEDS
            or candidate.get("accepted_group_gate") != gate_record
        ):
            raise ValueError(f"XGBoost campaign contract mismatch: {campaign}")
        assembly_hash = candidate.get("assembly_manifest_sha256")
        if not _is_sha256(assembly_hash):
            raise ValueError(f"invalid XGBoost assembly manifest hash: {campaign}")
        if (
            campaign_success.get("endpoint") != endpoint
            or tuple(campaign_success.get("seeds", ())) != FINAL_ENSEMBLE_SEEDS
        ):
            raise ValueError(f"XGBoost campaign success grid mismatch: {campaign}")

        endpoint_ids: set[str] | None = None
        for seed in FINAL_ENSEMBLE_SEEDS:
            member = campaign / f"seed_{seed}"
            member_task = _read_json(member / "task.json")
            member_hash = _validate_task_contract(
                member_task,
                expected_schema=TASK_SCHEMA,
                expected_kind="model_member",
                context=member / "task.json",
            )
            _require_current_runner(member_task, member / "task.json")
            _require_production_task(member_task, member / "task.json")
            member_success = _validate_success(member, member_hash)
            if (
                member_task.get("parent_content_hash") != campaign_hash
                or member_task.get("model_kind") != variant
                or member_task.get("endpoint") != endpoint
                or int(member_task.get("seed", -1)) != seed
            ):
                raise ValueError(f"XGBoost member task mismatch: {member}")
            metadata = _read_json(member / "metadata.json")
            names = metadata.get("feature_names")
            if not isinstance(names, list):
                raise TypeError(f"XGBoost feature names missing in {member}")
            assert_shadow_free(names)
            if (
                metadata.get("schema") != TASK_SCHEMA
                or metadata.get("kind") != "xgboost_development_member"
                or metadata.get("model_kind") != variant
                or metadata.get("endpoint") != endpoint
                or int(metadata.get("seed", -1)) != seed
                or metadata.get("feature_set") != expected_feature_set
                or tuple(metadata.get("dropped_groups", ())) != expected_drops
                or not _is_sha256(metadata.get("scientific_content_hash"))
                or not isinstance(metadata.get("frozen_parameters"), Mapping)
            ):
                raise ValueError(f"XGBoost member metadata mismatch: {member}")
            if (
                member_success.get("endpoint") != endpoint
                or int(member_success.get("seed", -1)) != seed
                or member_success.get("feature_set") != expected_feature_set
                or member_success.get("scientific_content_hash")
                != metadata.get("scientific_content_hash")
            ):
                raise ValueError(f"XGBoost member success metadata mismatch: {member}")
            required = (
                member / "estimator.joblib",
                member / "preprocessor.joblib",
                member / "validation_predictions.csv",
            )
            if not all(path.is_file() for path in required):
                raise ValueError(
                    f"incomplete XGBoost model/prediction member: {member}"
                )
            _validate_xgboost_member_artifacts(
                member,
                metadata=metadata,
                assembly=replay_assembly,
                endpoint=endpoint,
            )
            ids = _validation_prediction_ids(
                pd.read_csv(member / "validation_predictions.csv"),
                endpoints=(endpoint,),
                context=member / "validation_predictions.csv",
            )[endpoint]
            if endpoint_ids is None:
                endpoint_ids = ids
            elif endpoint_ids != ids:
                raise ValueError(
                    f"XGBoost validation IDs differ across seeds: {campaign}"
                )
            member_count += 1
        if endpoint_ids is None:
            raise ValueError(f"XGBoost endpoint has no members: {campaign}")
        prediction_ids[endpoint] = endpoint_ids
    if set(campaigns) != set(ENDPOINTS):
        raise ValueError(
            f"{variant} endpoint campaigns incomplete; "
            f"missing={sorted(set(ENDPOINTS) - set(campaigns))}"
        )
    assembly_hashes = {
        str(_read_json(path / "task.json")["assembly_manifest_sha256"])
        for path in campaigns.values()
    }
    if len(assembly_hashes) != 1:
        raise ValueError(f"{variant} campaigns use different assembly manifests")
    return {
        "model_family": "xgboost",
        "feature_set": expected_feature_set,
        "member_count": member_count,
        "assembly_manifest_sha256": next(iter(assembly_hashes)),
        "accepted_group_gate_sha256": gate_record["sha256"],
        "drop_groups": list(expected_drops),
        "prediction_id_sha256": {
            endpoint: _hash_ids(prediction_ids[endpoint]) for endpoint in ENDPOINTS
        },
    }


def _load_xgb_replay_assembly(
    campaign_task: Mapping[str, Any], context: Path
) -> Any:
    """Load only the hash-bound public assembly used to create an XGB member."""

    value = campaign_task.get("canonical_assembly_path")
    if not isinstance(value, str) or not value:
        raise ValueError(f"XGBoost task lacks a canonical assembly path: {context}")
    assembly_path = _development_path(value)
    assembly = load_development_assembly(assembly_path, strict_counts=True)
    if assembly.manifest_sha256 != campaign_task.get("assembly_manifest_sha256"):
        raise ValueError(f"XGBoost canonical assembly hash differs: {context}")
    return assembly


def _validate_xgboost_member_artifacts(
    member: Path,
    *,
    metadata: Mapping[str, Any],
    assembly: Any,
    endpoint: str,
) -> None:
    """Fail closed on serialized models and replay their public predictions."""

    try:
        estimator = joblib.load(member / "estimator.joblib")
        preprocessor = joblib.load(member / "preprocessor.joblib")
    except Exception as exc:
        raise ValueError(f"XGBoost joblib artifact cannot be loaded: {member}") from exc
    try:
        import xgboost
        from xgboost import XGBRegressor

        installed = importlib.metadata.version("xgboost")
    except Exception as exc:  # pragma: no cover - deployment dependency.
        raise ValueError("production freeze requires xgboost==3.2.0") from exc
    if installed != "3.2.0" or str(getattr(xgboost, "__version__", installed)) != "3.2.0":
        raise ValueError("production freeze requires xgboost==3.2.0")
    if not isinstance(estimator, XGBRegressor):
        raise TypeError(f"XGBoost estimator is not XGBRegressor: {member}")
    names = tuple(str(value) for value in metadata["feature_names"])
    if not names or tuple(getattr(estimator, "feature_names_in_", ())) != names:
        raise ValueError(f"XGBoost frozen feature names differ: {member}")
    if _frozen_estimator_parameters(estimator) != dict(metadata["frozen_parameters"]):
        raise ValueError(f"XGBoost frozen parameters differ: {member}")
    observed_iteration = getattr(estimator, "best_iteration", None)
    if observed_iteration != metadata.get("best_iteration"):
        raise ValueError(f"XGBoost best_iteration differs: {member}")
    if not hasattr(preprocessor, "transform"):
        raise TypeError(f"XGBoost preprocessor is invalid: {member}")
    validation_ids = tuple(
        np.asarray(assembly.model_ids)[assembly.public_validation_mask].astype(str)
    )
    prepared = preprocessor.transform(assembly.features)
    if not isinstance(prepared, pd.DataFrame) or tuple(prepared.index.astype(str)) != tuple(
        assembly.table.index.astype(str)
    ):
        raise ValueError(f"XGBoost preprocessor replay output is invalid: {member}")
    replay = np.asarray(
        estimator.predict(prepared.loc[list(validation_ids), list(names)]), dtype=float
    )
    recorded = pd.read_csv(member / "validation_predictions.csv")
    rows = recorded.loc[recorded["endpoint"].astype(str).eq(endpoint)].copy()
    if tuple(rows["Molecule Name"].astype(str)) != validation_ids:
        raise ValueError(f"XGBoost validation ID order differs during replay: {member}")
    values = pd.to_numeric(rows["prediction"], errors="coerce").to_numpy(dtype=float)
    if replay.shape != values.shape or not np.allclose(replay, values, rtol=0.0, atol=1e-12):
        raise ValueError(f"XGBoost public-validation replay differs: {member}")


def _validate_chemprop_member_artifacts(
    member: Path,
    *,
    runner_task: Mapping[str, Any],
    training_task: Mapping[str, Any],
    training_success: Mapping[str, Any],
) -> None:
    """Verify a real Chemprop 2.2.4 training outcome, not a placeholder."""

    checkpoint = member / "model" / "model_0" / "best.pt"
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        raise ValueError(f"Chemprop best.pt is missing or empty: {member}")
    try:
        import chemprop
        from . import chemprop_runner

        installed = importlib.metadata.version("chemprop")
    except Exception as exc:  # pragma: no cover - deployment dependency.
        raise ValueError("production freeze requires chemprop==2.2.4") from exc
    if installed != "2.2.4" or str(getattr(chemprop, "__version__", installed)) != "2.2.4":
        raise ValueError("production freeze requires chemprop==2.2.4")
    if training_task.get("runner_implementation_sha256") != _sha256_file(
        Path(chemprop_runner.__file__)
    ):
        raise ValueError(f"Chemprop training was not run by the default runner: {member}")
    command = _read_json(member / "chemprop_command.json")
    argv = command.get("argv")
    if not isinstance(argv, list) or tuple(argv[:2]) != ("chemprop", "train") or "--no-descriptor-scaling" not in argv:
        raise ValueError(f"Chemprop command lacks default descriptor-scaling contract: {member}")
    selected = training_success.get("selected_epoch_count")
    if isinstance(selected, bool) or not isinstance(selected, int) or selected < 1:
        raise ValueError(f"Chemprop training has no valid selected_epoch_count: {member}")
    if training_success.get("chemprop_version") != "2.2.4":
        raise ValueError(f"Chemprop training ledger has a wrong version: {member}")
    try:
        _load_chemprop_portable_model(checkpoint)
    except Exception as exc:
        raise ValueError(f"Chemprop best.pt is not a loadable MPNN: {member}") from exc
    # This task does not execute a second Chemprop CLI route.  A completed
    # production freeze must explicitly hand the bound prediction ledger to
    # the formal route verifier; omission is not an implicit pass.
    if (
        training_success.get("public_validation_replay")
        != chemprop_runner.PUBLIC_VALIDATION_REPLAY_CONTRACT
    ):
        raise ValueError(f"Chemprop replay must be deferred to the formal route: {member}")


def _load_chemprop_portable_model(checkpoint: Path) -> Any:
    """Load CLI ``best.pt`` through Chemprop's portable-model API."""

    from chemprop.models import MPNN, load_model

    model = load_model(checkpoint)
    if type(model) is not MPNN:
        raise TypeError(f"Chemprop best.pt is not an exact MPNN: {checkpoint}")
    return model


def _validate_chemprop_variant(
    root: Path,
    variant: str,
    accepted_groups: Sequence[str],
    gate_record: Mapping[str, Any],
) -> Mapping[str, Any]:
    expected_feature_set = variant.removeprefix("chemprop_")
    expected_drops = tuple(accepted_groups) if expected_feature_set == "reduced" else ()
    records: dict[int, Path] = {}
    assembly_hashes: set[str] = set()
    prediction_ids: dict[str, set[str] | None] = {
        endpoint: None for endpoint in ENDPOINTS
    }
    for runner_task_path in root.rglob("runner_task.json"):
        runner_task = _read_json(runner_task_path)
        if runner_task.get("kind") != "chemprop_prepare":
            continue
        runner_hash = _validate_task_contract(
            runner_task,
            expected_schema=TASK_SCHEMA,
            expected_kind="chemprop_prepare",
            context=runner_task_path,
        )
        _require_current_runner(runner_task, runner_task_path)
        _require_production_task(runner_task, runner_task_path)
        member = runner_task_path.parent
        seed = int(runner_task.get("seed", -1))
        if seed not in FINAL_ENSEMBLE_SEEDS:
            raise ValueError(f"unexpected Chemprop seed in {runner_task_path}")
        if (
            runner_task.get("feature_set") != expected_feature_set
            or tuple(runner_task.get("drop_groups", ())) != expected_drops
            or runner_task.get("accepted_group_gate") != gate_record
            or runner_task.get("execution") != "not_started"
        ):
            raise ValueError(f"Chemprop prepare contract mismatch: {member}")
        assembly_hash = runner_task.get("assembly_manifest_sha256")
        if not _is_sha256(assembly_hash):
            raise ValueError(f"invalid Chemprop assembly manifest hash: {member}")
        assembly_hashes.add(str(assembly_hash))

        scientific_task = _read_json(member / "task.json")
        scientific_hash = _validate_task_contract(
            scientific_task,
            expected_schema=DEVELOPMENT_SCHEMA,
            expected_kind="chemprop_artifacts",
            context=member / "task.json",
        )
        scientific_success = _read_json(member / "success.json")
        if (
            scientific_success.get("status") != "success"
            or scientific_success.get("execution") != "not_started"
            or scientific_success.get("content_hash") != scientific_hash
            or scientific_task.get("assembly_manifest_sha256") != assembly_hash
            or scientific_task.get("variant") != expected_feature_set
            or int(scientific_task.get("seed", -1)) != seed
            or tuple(scientific_task.get("drop_groups", ())) != expected_drops
        ):
            raise ValueError(f"Chemprop scientific prepare chain mismatch: {member}")
        runner_success = _validate_success(
            member,
            runner_hash,
            success_name="runner_success.json",
            allowed_unlisted=(
                "training_task.json",
                "training_success.json",
                "validation_predictions.csv",
                "model",
            ),
        )
        if (
            runner_success.get("execution") != "not_started"
            or runner_success.get("prepared_content_hash") != scientific_hash
        ):
            raise ValueError(f"Chemprop runner prepare chain mismatch: {member}")

        training_task_path = member / "training_task.json"
        training_success_path = member / "training_success.json"
        prediction_path = member / "validation_predictions.csv"
        model_dir = member / "model"
        if (
            not training_task_path.is_file()
            or not training_success_path.is_file()
            or not prediction_path.is_file()
            or not model_dir.is_dir()
            or not any(path.is_file() for path in model_dir.rglob("*"))
        ):
            raise ValueError(f"incomplete Chemprop model/prediction member: {member}")
        training_task = _read_json(training_task_path)
        training_hash = _validate_task_contract(
            training_task,
            expected_schema=TASK_SCHEMA,
            expected_kind="chemprop_development_member",
            context=training_task_path,
        )
        training_success = _validate_success(
            member, training_hash, success_name="training_success.json"
        )
        _validate_chemprop_member_artifacts(
            member,
            runner_task=runner_task,
            training_task=training_task,
            training_success=training_success,
        )
        status = str(training_success.get("status", "")).lower()
        execution = str(training_success.get("execution", "")).lower()
        if (
            status not in {"success", "succeeded"}
            or execution not in {"complete", "completed", "success", "succeeded"}
            or training_task.get("assembly_manifest_sha256") != assembly_hash
            or training_task.get("feature_set") != expected_feature_set
            or int(training_task.get("seed", -1)) != seed
            or tuple(training_task.get("drop_groups", ())) != expected_drops
            or training_task.get("accepted_group_gate") != gate_record
            or tuple(training_task.get("endpoints", ())) != ENDPOINTS
        ):
            raise ValueError(f"Chemprop training is not complete: {member}")
        ids_by_endpoint = _validation_prediction_ids(
            pd.read_csv(prediction_path),
            endpoints=ENDPOINTS,
            context=prediction_path,
        )
        for endpoint, ids in ids_by_endpoint.items():
            known = prediction_ids[endpoint]
            if known is None:
                prediction_ids[endpoint] = ids
            elif known != ids:
                raise ValueError(f"Chemprop validation IDs differ across seeds: {root}")
        descriptor_features = member / "descriptor_features.csv"
        if descriptor_features.is_file():
            feature_table = pd.read_csv(descriptor_features)
            if "feature_name" not in feature_table:
                raise ValueError(
                    f"invalid descriptor feature table: {descriptor_features}"
                )
            assert_shadow_free(feature_table["feature_name"].astype(str))
        if seed in records:
            raise ValueError(f"duplicate Chemprop seed member: {seed}")
        records[seed] = member
    expected = set(FINAL_ENSEMBLE_SEEDS)
    if set(records) != expected:
        raise ValueError(
            f"{variant} grid incomplete; missing={sorted(expected - set(records))}"
        )
    if len(assembly_hashes) != 1:
        raise ValueError(f"{variant} members use different assembly manifests")
    return {
        "model_family": "chemprop",
        "feature_set": expected_feature_set,
        "member_count": len(records),
        "assembly_manifest_sha256": next(iter(assembly_hashes)),
        "accepted_group_gate_sha256": gate_record["sha256"],
        "drop_groups": list(expected_drops),
        "prediction_id_sha256": {
            endpoint: _hash_ids(prediction_ids[endpoint] or set())
            for endpoint in ENDPOINTS
        },
    }


def _validation_prediction_ids(
    frame: pd.DataFrame,
    *,
    endpoints: Sequence[str],
    context: Path,
) -> dict[str, set[str]]:
    if frame.empty or "Molecule Name" not in frame:
        raise ValueError(f"validation predictions lack molecule IDs: {context}")
    requested = tuple(_endpoint(value) for value in endpoints)
    result: dict[str, set[str]] = {}
    if {"endpoint", "prediction"}.issubset(frame):
        observed_endpoints = set(frame["endpoint"].astype(str))
        if observed_endpoints != set(requested):
            raise ValueError(
                f"validation prediction endpoint coverage differs: {context}"
            )
        for endpoint in requested:
            rows = frame.loc[frame["endpoint"].astype(str).eq(endpoint)].copy()
            if "target_observed" in rows:
                rows = rows.loc[_boolean_mask(rows["target_observed"], context)]
            result[endpoint] = _validated_prediction_ids(
                rows,
                prediction_column="prediction",
                endpoint=endpoint,
                context=context,
            )
        return result
    for endpoint in requested:
        prediction_column = next(
            (
                value
                for value in (
                    f"{endpoint}_prediction",
                    f"prediction_{endpoint}",
                )
                if value in frame
            ),
            None,
        )
        if prediction_column is None:
            raise ValueError(
                f"validation predictions lack {endpoint} prediction column: {context}"
            )
        rows = frame.copy()
        observed_column = next(
            (
                value
                for value in (
                    f"{endpoint}_target_observed",
                    f"target_observed_{endpoint}",
                )
                if value in rows
            ),
            None,
        )
        if observed_column is not None:
            rows = rows.loc[_boolean_mask(rows[observed_column], context)]
        result[endpoint] = _validated_prediction_ids(
            rows,
            prediction_column=prediction_column,
            endpoint=endpoint,
            context=context,
        )
    return result


def _validated_prediction_ids(
    frame: pd.DataFrame,
    *,
    prediction_column: str,
    endpoint: str,
    context: Path,
) -> set[str]:
    expected_count = PUBLIC_VALIDATION_COUNTS[endpoint]
    ids = frame["Molecule Name"].astype(str)
    predictions = pd.to_numeric(frame[prediction_column], errors="coerce").to_numpy(
        dtype=float
    )
    if (
        len(frame) != expected_count
        or ids.str.len().eq(0).any()
        or ids.duplicated().any()
        or not np.isfinite(predictions).all()
    ):
        raise ValueError(
            f"{endpoint} public-validation prediction coverage must contain "
            f"{expected_count} unique finite predictions: {context}"
        )
    return set(ids)


def _boolean_mask(values: pd.Series, context: Path) -> np.ndarray:
    normalized = values.map(
        lambda value: (
            value
            if isinstance(value, (bool, np.bool_))
            else str(value).strip().lower() in {"1", "true", "yes"}
        )
    )
    invalid = values.map(
        lambda value: (
            str(value).strip().lower() not in {"0", "1", "false", "true", "no", "yes"}
            if not isinstance(value, (bool, np.bool_))
            else False
        )
    )
    if invalid.any():
        raise ValueError(f"target_observed contains invalid values: {context}")
    return normalized.to_numpy(dtype=bool)


def _hash_ids(values: set[str]) -> str:
    return sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()


def _find_shadow_features(root: Path) -> list[str]:
    names: set[str] = set()
    for path in root.rglob("*"):
        if not path.is_file() or path.stat().st_size > 16 * 1024 * 1024:
            continue
        try:
            if path.suffix.lower() == ".json":
                names.update(_json_feature_names(_read_json(path)))
            elif path.suffix.lower() in {".csv", ".tsv"}:
                frame = pd.read_csv(
                    path,
                    sep="\t" if path.suffix.lower() == ".tsv" else ",",
                    nrows=100_000,
                )
                names.update(str(column) for column in frame.columns)
                if "feature_name" in frame:
                    names.update(frame["feature_name"].dropna().astype(str))
            elif path.suffix.lower() == ".npz":
                with np.load(path, allow_pickle=False) as archive:
                    for key in archive.files:
                        if "feature" in key.lower() and archive[key].ndim == 1:
                            names.update(str(value) for value in archive[key].tolist())
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
            continue
    return sorted(name for name in names if _is_shadow_name(name))


def _json_feature_names(value: Any) -> set[str]:
    names: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized = str(key).lower().replace("-", "_")
            if normalized in {
                "feature_name",
                "feature_names",
                "features",
                "feature_columns",
                "selected_features",
                "input_features",
            }:
                if isinstance(child, str):
                    names.add(child)
                elif isinstance(child, (list, tuple)):
                    names.update(str(item) for item in child)
            names.update(_json_feature_names(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            names.update(_json_feature_names(child))
    return names


def _validate_folds_output(
    folds: pd.DataFrame,
    assembly: Any,
    *,
    strict_counts: bool,
) -> None:
    if not isinstance(folds, pd.DataFrame):
        raise TypeError("fold builder must return a pandas DataFrame")
    required = {"Molecule Name", "fold"}
    if not required.issubset(folds):
        raise ValueError(f"fold output lacks columns: {sorted(required - set(folds))}")
    ids = folds["Molecule Name"].astype(str)
    fold_values = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    expected_ids = set(
        np.asarray(assembly.model_ids, dtype=str)[assembly.train_mask].tolist()
    )
    if ids.duplicated().any() or set(ids) != expected_ids:
        raise ValueError(
            "fold output must contain official train molecule IDs exactly once"
        )
    if set(fold_values) != set(range(5)):
        raise ValueError("fold output must contain all and only folds 0..4")
    if strict_counts and len(folds) != 5326:
        raise ValueError("strict fold output must contain 5,326 official train rows")


def _endpoint(value: str) -> str:
    normalized = str(value).strip()
    lookup = {endpoint.lower(): endpoint for endpoint in ENDPOINTS}
    if normalized.lower() not in lookup:
        raise ValueError(f"endpoint must be one of {ENDPOINTS}")
    return lookup[normalized.lower()]


def _feature_set(value: str) -> str:
    normalized = str(value).strip().lower()
    if normalized not in {"full", "reduced"}:
        raise ValueError("feature_set must be full or reduced")
    return normalized


def _task_content(kind: str, **fields: Any) -> dict[str, Any]:
    execution_mode = fields.pop("execution_mode", None)
    if execution_mode not in {"production", "test_injected"}:
        raise ValueError(f"{kind} must declare execution_mode")
    return {
        "schema": TASK_SCHEMA,
        "kind": kind,
        "runner_implementation_sha256": _sha256_file(Path(__file__)),
        "execution_mode": execution_mode,
        **fields,
    }


def _content_hash(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return sha256(encoded).hexdigest()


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


def _payload_ledger(
    root: Path, *, excluded: set[str] | None = None
) -> list[dict[str, Any]]:
    excluded_names = excluded or set()
    records: list[dict[str, Any]] = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative in excluded_names or path.name in _DYNAMIC_FILES:
            continue
        records.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return records


def _callable_identity(value: Callable | None) -> str:
    if value is None:
        return "default"
    name = (
        f"{getattr(value, '__module__', '')}."
        f"{getattr(value, '__qualname__', repr(value))}"
    )
    try:
        source = inspect.getsource(value).encode("utf-8")
        source_hash = sha256(source).hexdigest()[:16]
    except (OSError, TypeError):
        source_hash = "source_unavailable"
    return f"{name}@{source_hash}"


def _execution_mode(*, strict_counts: bool, **injectables: Callable | None) -> str:
    """Classify test hooks before they can become provenance records.

    A production task has the strict public-count contract and no injected
    callable.  This intentionally treats a callable that happens to implement
    the official default identically to every other injection: callers must use
    the public CLI/default path to produce a freeze-eligible artifact.
    """

    return (
        "production"
        if strict_counts and all(value is None for value in injectables.values())
        else "test_injected"
    )


def _frozen_estimator_parameters(estimator: Any) -> Mapping[str, Any]:
    """Return a JSON-safe immutable parameter snapshot for a fitted estimator."""

    if not hasattr(estimator, "get_params"):
        return {}
    values = estimator.get_params(deep=False)
    if not isinstance(values, Mapping):
        return {}
    result: dict[str, Any] = {}
    for key, value in values.items():
        normalized = _json_scalar_or_sequence(value)
        if normalized is not _UNSERIALIZABLE:
            result[str(key)] = normalized
    return result


_UNSERIALIZABLE = object()


def _json_scalar_or_sequence(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    if isinstance(value, (tuple, list)):
        normalized = [_json_scalar_or_sequence(item) for item in value]
        return (
            normalized
            if all(item is not _UNSERIALIZABLE for item in normalized)
            else _UNSERIALIZABLE
        )
    return _UNSERIALIZABLE


def _development_path(value: str | Path) -> Path:
    path = Path(value)
    normalized = str(path).lower().replace("_", "-")
    if "inhouse" in normalized or "in-house" in normalized:
        raise ValueError("development task runner refuses in-house paths")
    return path


def _assert_no_private_labels(value: Any, *, context: str) -> None:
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
        if (
            "label" in normalized_key
            and ("path" in normalized_key or "file" in normalized_key)
        ) or (("inhouse" in text or "in-house" in text) and "label" in text):
            raise ValueError(f"{context} references a forbidden in-house label")

    walk(value)


def _is_shadow_name(value: object) -> bool:
    name = str(value).strip().lower()
    return name.startswith(("shadow__", "noise__")) or "__shadow_" in name


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"JSON root must be an object: {path}")
    return value


def _write_json_file(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="ascii",
    )


def _atomic_create_json(path: Path, value: Mapping[str, Any]) -> None:
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")
    _atomic_create_bytes(path, encoded)


def _atomic_create_dataframe(path: Path, frame: pd.DataFrame) -> None:
    _atomic_create_bytes(
        path, frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    )


def _atomic_create_bytes(path: Path, encoded: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_file() and path.read_bytes() == encoded:
            return
        raise FileExistsError(f"write-once artifact already exists: {path}")
    with NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    except FileExistsError:
        if path.read_bytes() != encoded:
            raise FileExistsError(
                f"write-once artifact appeared with different content: {path}"
            )
    finally:
        temporary.unlink(missing_ok=True)


def _heartbeat(task_dir: Path, content_hash: str, state: str, **progress: Any) -> None:
    value = {
        "schema": TASK_SCHEMA,
        "content_hash": content_hash,
        "state": state,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        **progress,
    }
    target = task_dir / "heartbeat.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    ).encode("ascii")
    with NamedTemporaryFile(
        mode="wb",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m expansionrx_gpu.training_tasks")
    subparsers = parser.add_subparsers(dest="command", required=True)

    folds = subparsers.add_parser("make-folds")
    _assembly_output_arguments(folds)

    screen = subparsers.add_parser("screen-endpoint")
    _assembly_output_arguments(screen)
    screen.add_argument("--folds-csv", required=True)
    screen.add_argument("--endpoint", choices=ENDPOINTS, required=True)

    morgan = subparsers.add_parser("morgan-endpoint")
    _assembly_output_arguments(morgan)
    morgan.add_argument("--endpoint", choices=ENDPOINTS, required=True)

    validate = subparsers.add_parser("validate-drop")
    _assembly_output_arguments(validate)
    validate.add_argument(
        "--screen-dir", action="append", required=True, dest="screen_dirs"
    )
    validate.add_argument("--n-bootstrap", type=int, default=2000)
    validate.add_argument("--confidence", type=float, default=0.95)

    xgb = subparsers.add_parser("xgb-development")
    _assembly_output_arguments(xgb)
    xgb.add_argument("--endpoint", choices=ENDPOINTS, required=True)
    xgb.add_argument("--feature-set", choices=("full", "reduced"), required=True)
    xgb.add_argument("--accepted-groups", required=True)

    chemprop = subparsers.add_parser("chemprop-prepare")
    _assembly_output_arguments(chemprop)
    chemprop.add_argument("--feature-set", choices=("full", "reduced"), required=True)
    chemprop.add_argument(
        "--seed", choices=FINAL_ENSEMBLE_SEEDS, type=int, required=True
    )
    chemprop.add_argument("--accepted-groups", required=True)

    freeze = subparsers.add_parser("freeze-development")
    freeze.add_argument(
        "--variant-dir",
        action="append",
        required=True,
        metavar="NAME=PATH",
        dest="variant_dirs",
    )
    freeze.add_argument("--accepted-groups", required=True)
    freeze.add_argument("--output-manifest", required=True)
    return parser


def _assembly_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--assembly-dir", required=True)
    parser.add_argument("--output-dir", required=True)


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
    args = build_parser().parse_args(argv)
    strict = True

    if args.command == "make-folds":
        result = make_folds_task(
            args.assembly_dir, args.output_dir, strict_counts=strict
        )
    elif args.command == "screen-endpoint":
        result = screen_endpoint_task(
            args.assembly_dir,
            args.folds_csv,
            args.output_dir,
            endpoint=args.endpoint,
            strict_counts=strict,
        )
    elif args.command == "morgan-endpoint":
        result = morgan_endpoint_task(
            args.assembly_dir,
            args.output_dir,
            endpoint=args.endpoint,
            strict_counts=strict,
        )
    elif args.command == "validate-drop":
        result = validate_drop_task(
            args.assembly_dir,
            args.screen_dirs,
            args.output_dir,
            strict_counts=strict,
            n_bootstrap=args.n_bootstrap,
            confidence=args.confidence,
        )
    elif args.command == "xgb-development":
        result = xgb_development_task(
            args.assembly_dir,
            args.output_dir,
            endpoint=args.endpoint,
            feature_set=args.feature_set,
            accepted_groups=args.accepted_groups,
            strict_counts=strict,
        )
    elif args.command == "chemprop-prepare":
        result = chemprop_prepare_task(
            args.assembly_dir,
            args.output_dir,
            feature_set=args.feature_set,
            seed=args.seed,
            accepted_groups=args.accepted_groups,
            strict_counts=strict,
        )
    elif args.command == "freeze-development":
        frozen = freeze_development_task(
            _variant_mapping(args.variant_dirs),
            args.accepted_groups,
            args.output_manifest,
        )
        print(
            json.dumps(
                {
                    "output_manifest": str(frozen.manifest),
                    "manifest_sha256": frozen.manifest_sha256,
                    "reused": frozen.reused,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    else:  # pragma: no cover - argparse enforces the command choices.
        raise AssertionError(f"unhandled command: {args.command}")

    print(
        json.dumps(
            {
                "output": str(result.output),
                "content_hash": result.content_hash,
                "reused": result.reused,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
