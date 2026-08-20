"""Strict post-freeze refit and feature-only inference boundary.

This module deliberately does not implement a trainer.  It verifies the
formal development freeze, the locked 7,608-row assembly, and the locked
69-row feature-only snapshot; then it produces an immutable adapter plan.
Callers may explicitly provide one adapter per frozen variant to
``run_frozen_route``.  An adapter must attest the exact fit population and
frozen iteration/epoch used, return a complete model-member ledger, and
produce predictions.  No adapter is discovered automatically and no training
is started at import or plan time.

Chemprop command-line details are intentionally kept behind the adapter
boundary.  The logical contract is unambiguous (all 7,608 rows, blank targets
masked, a freeze-selected epoch, and no selection validation), while an
installed Chemprop version must be translated and verified by the explicit
adapter rather than by guessed CLI flags.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from . import development as _development
from . import inhouse_features as _inhouse_features
from .models import (
    CHEMPROP_REQUIRED_VERSION,
    ENDPOINTS,
    FINAL_ENSEMBLE_SEEDS,
    XGBOOST_REQUIRED_VERSION,
    assert_shadow_free,
    chemprop_masked_multitask_config,
    xgboost_gpu_config,
)
from .training_tasks import FREEZE_SCHEMA

VARIANTS = (
    "xgboost_full",
    "xgboost_reduced",
    "chemprop_full",
    "chemprop_reduced",
)
XGBOOST_VARIANTS = VARIANTS[:2]
CHEMPROP_VARIANTS = VARIANTS[2:]
TARGET_COLUMNS = {"LogD": "LogD", "KSOL": "KSOL_log10_uM"}
EXPECTED_SPLIT_COUNTS = {"train": 5_326, "public_validation": 2_282}
EXPECTED_ASSEMBLY_ROWS = 7_608
EXPECTED_INHOUSE_ROWS = 69
EXPECTED_PREDICTION_ROWS = EXPECTED_INHOUSE_ROWS * len(ENDPOINTS) * len(VARIANTS)
LOCKED_INHOUSE_IDS_SHA256 = (
    "0acce047c019f147aded2f34c80a023293bd680f42492adf0d08a3e47268a678"
)
EXPECTED_TARGET_CONTRACT = {
    "LogD": "identity",
    "KSOL_log10_uM": ("log10(ExpansionRx KSOL micromolar); blank source remains NaN"),
}
PREDICTION_COLUMNS = ("molecule_id", "endpoint", "variant", "prediction")
PLAN_SCHEMA = "expansionrx_gpu.frozen_route_plan.v1"
RUN_SCHEMA = "expansionrx_gpu.frozen_route_run.v1"
SUCCESS_SCHEMA = "expansionrx_gpu.frozen_route_success.v1"
ADAPTER_RESULT_SCHEMA = "expansionrx_gpu.frozen_route_adapter_result.v1"

_SUCCESS_NAME = "success.json"
_RUN_NAME = "run.json"
_PLAN_NAME = "plan.json"
_PREDICTIONS_NAME = "predictions.csv"
_WIDE_PREDICTIONS_DIRECTORY = "predictions"
REVIEW_GATE_BASENAME = "independent_review_gate.json"
CONSUMPTION_MARKER_BASENAME = "inhouse_test_consumption.json"
_POST_ROUTE_SIDECARS = frozenset({REVIEW_GATE_BASENAME, CONSUMPTION_MARKER_BASENAME})
_CHEMPROP_CHECKPOINT_SAFE_GLOBALS = frozenset(
    {
        "chemprop.nn.agg.NormAggregation",
        "chemprop.nn.message_passing.base.BondMessagePassing",
        "chemprop.nn.metrics.MAE",
        "chemprop.nn.predictors.RegressionFFN",
        "chemprop.nn.transforms.GraphTransform",
        "chemprop.nn.transforms.UnscaleTransform",
        "lightning.fabric.utilities.data.AttributeDict",
        "torch.nn.modules.activation.ReLU",
        "torch.nn.modules.linear.Identity",
        "torchmetrics.metric.jit_distributed_available",
        "torchmetrics.utilities.data.dim_zero_sum",
    }
)
_RESERVED_MARKER_NAMES = frozenset(
    {
        _SUCCESS_NAME,
        "runner_success.json",
        "training_success.json",
        "_SUCCESS",
        "SUCCESS",
        "complete.json",
        "completed.json",
    }
)
_SELECTION_KEYS = (
    "frozen_epoch_count",
    "selected_epoch_count",
    "frozen_epochs",
    "selected_epoch",
)


class FrozenRouteError(RuntimeError):
    """Raised when a frozen-route input or output fails closed."""


@dataclass(frozen=True)
class VerifiedDevelopmentFreeze:
    """A content- and payload-verified formal development freeze."""

    path: Path
    manifest_sha256: str
    assembly_manifest_sha256: str
    gate_sha256: str
    manifest: Mapping[str, Any]
    selections: Mapping[str, tuple[Mapping[str, Any], ...]]


@dataclass(frozen=True)
class FrozenRoutePlan:
    """Immutable logical plan passed to explicit training adapters."""

    content: Mapping[str, Any]
    content_hash: str
    freeze: VerifiedDevelopmentFreeze
    assembly_root: Path
    feature_snapshot_root: Path

    def members_for(self, variant: str) -> tuple[Mapping[str, Any], ...]:
        """Return the exact member contracts for one frozen variant."""

        if variant not in VARIANTS:
            raise FrozenRouteError(f"Unknown frozen variant: {variant}")
        members = self.content["members"]
        assert isinstance(members, Mapping)
        return tuple(members[variant])


@dataclass(frozen=True)
class FrozenRouteRun:
    """One newly completed or exactly reused frozen-route output."""

    output_dir: Path
    content_hash: str
    predictions_path: Path
    success_path: Path
    reused: bool


def verify_development_freeze(
    freeze_manifest_path: str | Path,
) -> VerifiedDevelopmentFreeze:
    """Verify a formal freeze, every payload hash, and frozen selections.

    XGBoost tree counts are read only from hash-bound development member
    metadata.  The persisted ``best_iteration`` is zero based, so the refit
    contract uses ``n_estimators = best_iteration + 1``.  Chemprop requires an
    explicit positive frozen epoch count.  It is never inferred from the
    project's maximum/default epoch setting.
    """

    path = _strict_existing_file(
        freeze_manifest_path, context="development freeze manifest"
    )
    manifest = _read_json(path, context="development freeze manifest")
    if manifest.get("schema") != FREEZE_SCHEMA:
        raise FrozenRouteError("Development freeze manifest schema is invalid")
    recorded_hash = manifest.get("manifest_sha256")
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    actual_hash = _canonical_sha256(unsigned)
    if not _is_sha256(recorded_hash) or recorded_hash != actual_hash:
        raise FrozenRouteError("Development freeze manifest content hash is invalid")

    variants = manifest.get("variants")
    if not isinstance(variants, Mapping) or set(variants) != set(VARIANTS):
        raise FrozenRouteError(
            f"Development freeze must contain exactly the four variants {VARIANTS}"
        )
    if tuple(manifest.get("required_endpoints", ())) != ENDPOINTS:
        raise FrozenRouteError(
            f"Development freeze endpoints must be exactly {ENDPOINTS}"
        )
    if tuple(manifest.get("required_seeds", ())) != FINAL_ENSEMBLE_SEEDS:
        raise FrozenRouteError("Development freeze seed grid is invalid")
    if manifest.get("shadow_features_allowed") is not False:
        raise FrozenRouteError("Development freeze must prohibit shadow features")

    gate = manifest.get("accepted_drop_gate")
    if not isinstance(gate, Mapping):
        raise FrozenRouteError("Development freeze lacks the accepted-group gate")
    gate_sha256 = gate.get("sha256")
    assembly_sha256 = gate.get("assembly_manifest_sha256")
    if (
        gate.get("gate_complete") is not True
        or not _is_sha256(gate_sha256)
        or not _is_sha256(assembly_sha256)
    ):
        raise FrozenRouteError("Development freeze accepted-group gate is invalid")
    groups = manifest.get("accepted_drop_groups")
    if not isinstance(groups, list) or len(groups) != len(set(map(str, groups))):
        raise FrozenRouteError("Development freeze drop-group list is invalid")

    selections: dict[str, tuple[Mapping[str, Any], ...]] = {}
    for variant in VARIANTS:
        record = variants[variant]
        if not isinstance(record, Mapping):
            raise FrozenRouteError(f"Freeze record is invalid for {variant}")
        root = _frozen_variant_root(record.get("root"), variant=variant)
        _verify_payload_ledger(root, record.get("files"), context=variant)
        completion = record.get("completion")
        if not isinstance(completion, Mapping):
            raise FrozenRouteError(f"Freeze completion is invalid for {variant}")
        expected_family = "xgboost" if variant in XGBOOST_VARIANTS else "chemprop"
        expected_feature_set = variant.rsplit("_", 1)[1]
        expected_members = 10 if expected_family == "xgboost" else 5
        if (
            completion.get("model_family") != expected_family
            or completion.get("feature_set") != expected_feature_set
            or completion.get("member_count") != expected_members
            or completion.get("assembly_manifest_sha256") != assembly_sha256
            or completion.get("accepted_group_gate_sha256") != gate_sha256
        ):
            raise FrozenRouteError(f"Freeze completion contract differs for {variant}")
        endpoint_hashes = completion.get("prediction_id_sha256")
        if (
            not isinstance(endpoint_hashes, Mapping)
            or set(endpoint_hashes) != set(ENDPOINTS)
            or any(not _is_sha256(endpoint_hashes[item]) for item in ENDPOINTS)
        ):
            raise FrozenRouteError(f"Freeze endpoint grid is incomplete for {variant}")
        if variant in XGBOOST_VARIANTS:
            selections[variant] = _xgboost_selections(root, variant)
        else:
            selections[variant] = _chemprop_selections(root, record, variant)

    # The public validation molecule set must be common across the four
    # variants for each endpoint.  It is provenance only here and is never
    # reused for post-freeze selection.
    for endpoint in ENDPOINTS:
        values = {
            str(variants[variant]["completion"]["prediction_id_sha256"][endpoint])
            for variant in VARIANTS
        }
        if len(values) != 1:
            raise FrozenRouteError(
                f"Frozen variants do not share public-validation IDs for {endpoint}"
            )

    return VerifiedDevelopmentFreeze(
        path=path,
        manifest_sha256=str(recorded_hash),
        assembly_manifest_sha256=str(assembly_sha256),
        gate_sha256=str(gate_sha256),
        manifest=MappingProxyType(dict(manifest)),
        selections=MappingProxyType(selections),
    )


def build_frozen_route_plan(
    freeze_manifest_path: str | Path,
    assembly_dir: str | Path,
    feature_snapshot_dir: str | Path,
) -> FrozenRoutePlan:
    """Verify all inputs and construct a no-reselection refit/inference plan."""

    frozen = verify_development_freeze(freeze_manifest_path)
    assembly_root = _strict_existing_directory(
        assembly_dir, context="formal development assembly"
    )
    assembly = _development.load_development_assembly(assembly_root, strict_counts=True)
    if assembly.manifest_sha256 != frozen.assembly_manifest_sha256:
        raise FrozenRouteError("Formal assembly does not match the development freeze")
    split_counts = pd.Series(assembly.split).value_counts().to_dict()
    if split_counts != EXPECTED_SPLIT_COUNTS or len(assembly.model_ids) != 7_608:
        raise FrozenRouteError(
            "Formal assembly must be train5326 + public_validation2282 = 7608"
        )
    metadata = _read_json(assembly_root / "metadata.json", context="assembly metadata")
    if metadata.get("target_contract") != EXPECTED_TARGET_CONTRACT:
        raise FrozenRouteError(
            "Assembly target scale must keep LogD unchanged and use KSOL log10_uM"
        )
    counts = metadata.get("counts")
    if not isinstance(counts, Mapping) or {
        "model": counts.get("model"),
        "train": counts.get("train"),
        "public_validation": counts.get("public_validation"),
    } != {
        "model": EXPECTED_ASSEMBLY_ROWS,
        **EXPECTED_SPLIT_COUNTS,
    }:
        raise FrozenRouteError("Assembly metadata count contract is invalid")

    target_counts: dict[str, int] = {}
    fit_ids_by_endpoint: dict[str, tuple[str, ...]] = {}
    observed_by_endpoint: list[np.ndarray] = []
    for endpoint, target_column in TARGET_COLUMNS.items():
        values = assembly.targets[target_column].to_numpy(dtype=float)
        if np.isinf(values).any():
            raise FrozenRouteError(f"Assembly {target_column} contains infinite labels")
        observed = np.isfinite(values)
        if not observed.any():
            raise FrozenRouteError(f"Assembly contains no observed {endpoint} labels")
        ids = tuple(np.asarray(assembly.model_ids, dtype=str)[observed])
        target_counts[endpoint] = int(observed.sum())
        fit_ids_by_endpoint[endpoint] = ids
        observed_by_endpoint.append(observed)
    if not np.logical_or.reduce(observed_by_endpoint).all():
        raise FrozenRouteError(
            "Every one of the 7,608 assembly rows must have at least one "
            "observed endpoint for masked refit"
        )

    snapshot_root = _strict_existing_directory(
        feature_snapshot_dir, context="feature-only in-house snapshot"
    )
    snapshot = _inhouse_features.verify_inhouse_feature_snapshot(
        snapshot_root, verify_sources=False
    )
    metadata_snapshot = _read_json(
        snapshot_root / "metadata.json", context="feature-only snapshot metadata"
    )
    ids = _inhouse_features.validate_inhouse_ids(metadata_snapshot.get("IHM_ID", ()))
    if (
        snapshot.molecule_count != EXPECTED_INHOUSE_ROWS
        or len(ids) != EXPECTED_INHOUSE_ROWS
        or _newline_id_sha256(ids) != LOCKED_INHOUSE_IDS_SHA256
    ):
        raise FrozenRouteError(
            "Feature-only snapshot does not match the exact locked 69-ID set"
        )

    all_ids_hash = _canonical_sha256({"molecule_id": list(assembly.model_ids)})
    members: dict[str, list[dict[str, Any]]] = {}
    for variant in VARIANTS:
        member_contracts: list[dict[str, Any]] = []
        for selection in frozen.selections[variant]:
            seed = int(selection["seed"])
            if variant in XGBOOST_VARIANTS:
                endpoint = str(selection["endpoint"])
                target_column = TARGET_COLUMNS[endpoint]
                best_iteration = int(selection["best_iteration"])
                config = xgboost_gpu_config(seed)
                config["n_estimators"] = best_iteration + 1
                config["early_stopping_rounds"] = None
                fit_ids = fit_ids_by_endpoint[endpoint]
                member_contracts.append(
                    {
                        "member_key": f"{endpoint}__seed_{seed}",
                        "model_family": "xgboost",
                        "variant": variant,
                        "endpoint": endpoint,
                        "seed": seed,
                        "frozen_parameter": {
                            "best_iteration": best_iteration,
                            "n_estimators": best_iteration + 1,
                        },
                        "model_config": config,
                        "preprocessing_contract": {
                            "source": "official_train_frozen",
                            "fit_row_count": EXPECTED_SPLIT_COUNTS["train"],
                            "refit_on_public_validation_permitted": False,
                            "public_validation_role": "transform_only_then_estimator_fit",
                            "inhouse_role": "transform_only",
                            "e3fp_filter_reselection": False,
                            "constant_filter_reselection": False,
                            "soap_component_reselection": False,
                            "spearman_group_reselection": False,
                            "drop_group_reselection": False,
                            "artifact_path": selection["preprocessor_path"],
                            "artifact_sha256": selection["preprocessor_sha256"],
                            "feature_contract_path": selection["feature_contract_path"],
                            "feature_contract_sha256": selection[
                                "feature_contract_sha256"
                            ],
                            "feature_names": list(selection["feature_names"]),
                        },
                        "fit_contract": {
                            "assembly_row_count": EXPECTED_ASSEMBLY_ROWS,
                            "fit_row_count": len(fit_ids),
                            "fit_molecule_ids_sha256": _canonical_sha256(
                                {"molecule_id": list(fit_ids)}
                            ),
                            "target_column": target_column,
                            "missing_target_policy": "mask_then_fit_observed",
                            "selection_source": "development_freeze",
                            "public_validation_early_stopping": False,
                            "fit_splits": ["train", "public_validation"],
                        },
                    }
                )
            else:
                epochs = int(selection["epochs"])
                config = chemprop_masked_multitask_config(seed)
                config["epochs"] = epochs
                # Patience would constitute post-freeze epoch selection.
                config["patience"] = None
                member_contracts.append(
                    {
                        "member_key": f"seed_{seed}",
                        "model_family": "chemprop",
                        "variant": variant,
                        "endpoints": list(ENDPOINTS),
                        "seed": seed,
                        "frozen_parameter": {"epochs": epochs},
                        "logical_model_config": config,
                        "preprocessing_contract": {
                            "source": "official_train_frozen",
                            "fit_row_count": EXPECTED_SPLIT_COUNTS["train"],
                            "refit_on_public_validation_permitted": False,
                            "public_validation_role": "transform_only_then_graph_fit",
                            "inhouse_role": "transform_only",
                            "e3fp_filter_reselection": False,
                            "constant_filter_reselection": False,
                            "soap_component_reselection": False,
                            "spearman_group_reselection": False,
                            "drop_group_reselection": False,
                            "artifact_path": selection["preprocessor_path"],
                            "artifact_sha256": selection["preprocessor_sha256"],
                            "feature_contract_path": selection["feature_contract_path"],
                            "feature_contract_sha256": selection[
                                "feature_contract_sha256"
                            ],
                            "feature_names": list(selection["feature_names"]),
                        },
                        "adapter_required": {
                            "chemprop_version": CHEMPROP_REQUIRED_VERSION,
                            "status": "plan_only_until_explicit_adapter_verifies_cli",
                            "selection_validation_generated": False,
                        },
                        "fit_contract": {
                            "assembly_row_count": EXPECTED_ASSEMBLY_ROWS,
                            "fit_row_count": EXPECTED_ASSEMBLY_ROWS,
                            "fit_molecule_ids_sha256": all_ids_hash,
                            "target_columns": [
                                TARGET_COLUMNS[item] for item in ENDPOINTS
                            ],
                            "observed_target_counts": target_counts,
                            "missing_target_policy": "blank_cells_masked",
                            "selection_source": "development_freeze",
                            "selection_validation_generated": False,
                            "fit_splits": ["train", "public_validation"],
                        },
                    }
                )
        members[variant] = member_contracts

    content: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "freeze_manifest_sha256": frozen.manifest_sha256,
        "assembly_manifest_sha256": assembly.manifest_sha256,
        "feature_snapshot_manifest_sha256": snapshot.manifest_sha256,
        "assembly": {
            "row_count": EXPECTED_ASSEMBLY_ROWS,
            "split_counts": EXPECTED_SPLIT_COUNTS,
            "target_contract": EXPECTED_TARGET_CONTRACT,
            "target_columns": TARGET_COLUMNS,
            "observed_target_counts": target_counts,
            "missing_target_policy": "mask",
        },
        "inhouse": {
            "feature_only": True,
            "row_count": EXPECTED_INHOUSE_ROWS,
            "molecule_ids": list(ids),
            "molecule_ids_sha256": LOCKED_INHOUSE_IDS_SHA256,
            "labels_permitted": False,
        },
        "variants": list(VARIANTS),
        "endpoints": list(ENDPOINTS),
        "seeds": list(FINAL_ENSEMBLE_SEEDS),
        "members": members,
        "prediction_contract": {
            "columns": list(PREDICTION_COLUMNS),
            "row_count": EXPECTED_PREDICTION_ROWS,
            "finite": True,
            "evaluation_wide_files": {
                variant: {
                    "path": f"{_WIDE_PREDICTIONS_DIRECTORY}/{variant}.csv",
                    "columns": [
                        "IHM_ID",
                        "LogD_prediction",
                        "KSOL_prediction",
                    ],
                    "row_count": EXPECTED_INHOUSE_ROWS,
                    "derivation": "deterministic_pivot_from_canonical_long",
                }
                for variant in VARIANTS
            },
        },
        "selection_policy": {
            "source": "development_freeze_only",
            "reselection_permitted": False,
            "public_validation_early_stopping": False,
            "inhouse_labels_permitted": False,
        },
        "required_versions": {
            "xgboost": XGBOOST_REQUIRED_VERSION,
            "chemprop": CHEMPROP_REQUIRED_VERSION,
        },
    }
    content_hash = _canonical_sha256(content)
    return FrozenRoutePlan(
        content=MappingProxyType(content),
        content_hash=content_hash,
        freeze=frozen,
        assembly_root=assembly.root,
        feature_snapshot_root=snapshot.output_dir.resolve(),
    )


def chemprop_adapter_plan(
    plan: FrozenRoutePlan, *, variant: str, seed: int
) -> Mapping[str, Any]:
    """Return one explicit logical Chemprop adapter contract.

    This is not a command renderer and never claims that an installed CLI
    accepted any option.  An execution adapter must translate this contract,
    verify Chemprop 2.2.4, and return the exact member audit.
    """

    if variant not in CHEMPROP_VARIANTS:
        raise FrozenRouteError("Chemprop adapter plans require a Chemprop variant")
    matches = [
        member
        for member in plan.members_for(variant)
        if int(member["seed"]) == int(seed)
    ]
    if len(matches) != 1:
        raise FrozenRouteError(f"No unique frozen Chemprop member for seed {seed}")
    return MappingProxyType(dict(matches[0]))


def run_frozen_route(
    freeze_manifest_path: str | Path,
    assembly_dir: str | Path,
    feature_snapshot_dir: str | Path,
    output_dir: str | Path,
    *,
    adapters: Mapping[str, Callable[..., Mapping[str, Any]]],
) -> FrozenRouteRun:
    """Run four explicit adapters atomically, or exactly reuse verified output.

    An adapter is called with keyword arguments ``plan``, ``variant``,
    ``assembly_dir``, ``feature_snapshot_dir``, and ``output_dir``.  It must
    return:

    - ``schema == ADAPTER_RESULT_SCHEMA``;
    - ``members`` matching ``plan.members_for(variant)`` exactly, augmented
      only by ``model_files`` (relative paths), one parseable
      ``model_artifact`` with the family-specific ``model_format``, and
      ``model_validated=True``;
    - ``predictions`` as a DataFrame, or ``predictions_path`` as a relative
      path, with the fixed prediction schema.

    No success marker from an adapter is accepted.  The sole route success
    marker is created only after all model ledgers and all 552 finite
    predictions have been verified.
    """

    plan = build_frozen_route_plan(
        freeze_manifest_path, assembly_dir, feature_snapshot_dir
    )
    if not isinstance(adapters, Mapping) or set(adapters) != set(VARIANTS):
        raise FrozenRouteError(f"Adapters must be supplied exactly for {VARIANTS}")
    if any(not callable(adapters[item]) for item in VARIANTS):
        raise TypeError("Every frozen-route adapter must be callable")
    adapter_identities = {
        variant: _callable_identity(adapters[variant]) for variant in VARIANTS
    }
    run_content = {
        "schema": RUN_SCHEMA,
        "plan_content_hash": plan.content_hash,
        "adapter_identities": adapter_identities,
    }
    run_hash = _canonical_sha256(run_content)

    destination = _strict_output_path(output_dir)
    if destination.exists():
        verified = verify_frozen_route_output(destination)
        if verified.content_hash != run_hash:
            raise FileExistsError(
                "Frozen-route output exists with a different content hash"
            )
        return FrozenRouteRun(
            output_dir=verified.output_dir,
            content_hash=verified.content_hash,
            predictions_path=verified.predictions_path,
            success_path=verified.success_path,
            reused=True,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_components(destination.parent, context="output parent")
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        _write_json(
            temporary / _PLAN_NAME,
            {**dict(plan.content), "content_hash": plan.content_hash},
        )
        _write_json(temporary / _RUN_NAME, {**run_content, "content_hash": run_hash})
        prediction_parts: list[pd.DataFrame] = []
        expected_members_by_variant = {
            variant: tuple(
                json.loads(json.dumps(item, sort_keys=True))
                for item in plan.members_for(variant)
            )
            for variant in VARIANTS
        }
        expected_ids = tuple(plan.content["inhouse"]["molecule_ids"])
        for variant in VARIANTS:
            variant_root = temporary / "variants" / variant
            variant_root.mkdir(parents=True)
            adapter_result = adapters[variant](
                plan=plan,
                variant=variant,
                assembly_dir=plan.assembly_root,
                feature_snapshot_dir=plan.feature_snapshot_root,
                output_dir=variant_root,
            )
            prediction_parts.append(
                _validate_adapter_result(
                    adapter_result,
                    variant=variant,
                    variant_root=variant_root,
                    expected_members=expected_members_by_variant[variant],
                    expected_ids=expected_ids,
                )
            )
            if _canonical_sha256(dict(plan.content)) != plan.content_hash:
                raise FrozenRouteError(
                    f"{variant} adapter mutated the immutable frozen-route plan"
                )

        predictions = pd.concat(prediction_parts, ignore_index=True)
        predictions = _validate_predictions(
            predictions,
            expected_ids=expected_ids,
            expected_variants=VARIANTS,
        ).sort_values(["molecule_id", "endpoint", "variant"], kind="mergesort")
        predictions.to_csv(
            temporary / _PREDICTIONS_NAME, index=False, lineterminator="\n"
        )
        wide_hashes: dict[str, str] = {}
        wide_root = temporary / _WIDE_PREDICTIONS_DIRECTORY
        wide_root.mkdir()
        for variant in VARIANTS:
            wide = _wide_predictions_from_long(
                predictions,
                variant=variant,
                expected_ids=expected_ids,
            )
            path = wide_root / f"{variant}.csv"
            wide.to_csv(path, index=False, lineterminator="\n")
            wide_hashes[variant] = _sha256_file(path)

        # Re-verify all adapter payloads after final prediction assembly.  A
        # marker is still absent at this point.
        for variant in VARIANTS:
            _verify_adapter_directory(
                temporary / "variants" / variant,
                expected_members=expected_members_by_variant[variant],
            )
        _validate_predictions(
            pd.read_csv(temporary / _PREDICTIONS_NAME, keep_default_na=False),
            expected_ids=expected_ids,
            expected_variants=VARIANTS,
        )

        ledger = _directory_ledger(
            temporary,
            excluded_paths={_SUCCESS_NAME, *_POST_ROUTE_SIDECARS},
        )
        success = {
            "schema": SUCCESS_SCHEMA,
            "status": "success",
            "content_hash": run_hash,
            "plan_content_hash": plan.content_hash,
            "prediction_rows": EXPECTED_PREDICTION_ROWS,
            "prediction_sha256": wide_hashes,
            "files": ledger,
        }
        _write_json(temporary / _SUCCESS_NAME, success)
        if destination.exists():
            raise FileExistsError(
                f"Frozen-route output appeared during execution: {destination}"
            )
        os.rename(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise

    verified = verify_frozen_route_output(destination)
    if verified.content_hash != run_hash:
        raise FrozenRouteError("Committed frozen-route content hash changed")
    return verified


def verify_frozen_route_output(output_dir: str | Path) -> FrozenRouteRun:
    """Verify a completed write-once route before reuse."""

    root = _strict_existing_directory(output_dir, context="frozen-route output")
    success = _read_json(root / _SUCCESS_NAME, context="frozen-route success marker")
    if (
        success.get("schema") != SUCCESS_SCHEMA
        or success.get("status") != "success"
        or success.get("prediction_rows") != EXPECTED_PREDICTION_ROWS
    ):
        raise FrozenRouteError("Frozen-route success marker is incomplete")
    run = _read_json(root / _RUN_NAME, context="frozen-route run contract")
    run_recorded = run.get("content_hash")
    run_unsigned = dict(run)
    run_unsigned.pop("content_hash", None)
    if (
        run.get("schema") != RUN_SCHEMA
        or not _is_sha256(run_recorded)
        or _canonical_sha256(run_unsigned) != run_recorded
        or success.get("content_hash") != run_recorded
    ):
        raise FrozenRouteError("Frozen-route run content hash is invalid")
    plan = _read_json(root / _PLAN_NAME, context="frozen-route plan")
    plan_recorded = plan.get("content_hash")
    plan_unsigned = dict(plan)
    plan_unsigned.pop("content_hash", None)
    if (
        plan.get("schema") != PLAN_SCHEMA
        or not _is_sha256(plan_recorded)
        or _canonical_sha256(plan_unsigned) != plan_recorded
        or run.get("plan_content_hash") != plan_recorded
        or success.get("plan_content_hash") != plan_recorded
    ):
        raise FrozenRouteError("Frozen-route plan content hash is invalid")
    _verify_ledger_exact(
        root,
        success.get("files"),
        excluded_paths={_SUCCESS_NAME, *_POST_ROUTE_SIDECARS},
    )

    inhouse = plan.get("inhouse")
    members = plan.get("members")
    if (
        not isinstance(inhouse, Mapping)
        or inhouse.get("molecule_ids_sha256") != LOCKED_INHOUSE_IDS_SHA256
        or not isinstance(members, Mapping)
        or set(members) != set(VARIANTS)
    ):
        raise FrozenRouteError("Frozen-route plan identity grid is invalid")
    expected_ids = tuple(inhouse.get("molecule_ids", ()))
    _inhouse_features.validate_inhouse_ids(expected_ids)
    predictions_path = root / _PREDICTIONS_NAME
    long_predictions = _validate_predictions(
        pd.read_csv(predictions_path, keep_default_na=False),
        expected_ids=expected_ids,
        expected_variants=VARIANTS,
    )
    frozen_hashes = success.get("prediction_sha256")
    if not isinstance(frozen_hashes, Mapping) or set(frozen_hashes) != set(VARIANTS):
        raise FrozenRouteError("Frozen-route success lacks four wide prediction hashes")
    for variant in VARIANTS:
        path = root / _WIDE_PREDICTIONS_DIRECTORY / f"{variant}.csv"
        if frozen_hashes.get(variant) != _sha256_file(path):
            raise FrozenRouteError(f"Wide prediction hash changed for {variant}")
        actual_wide = pd.read_csv(path, keep_default_na=False)
        expected_wide = _wide_predictions_from_long(
            long_predictions, variant=variant, expected_ids=expected_ids
        )
        if (
            tuple(actual_wide.columns) != tuple(expected_wide.columns)
            or actual_wide.shape != expected_wide.shape
            or not actual_wide["IHM_ID"]
            .astype(str)
            .equals(expected_wide["IHM_ID"].astype(str))
            or not np.array_equal(
                actual_wide.loc[:, ["LogD_prediction", "KSOL_prediction"]].to_numpy(
                    dtype=float
                ),
                expected_wide.loc[:, ["LogD_prediction", "KSOL_prediction"]].to_numpy(
                    dtype=float
                ),
            )
        ):
            raise FrozenRouteError(
                f"Wide prediction is not the deterministic long-table pivot: {variant}"
            )
    for variant in VARIANTS:
        _verify_adapter_directory(
            root / "variants" / variant,
            expected_members=tuple(members[variant]),
        )
    return FrozenRouteRun(
        output_dir=root,
        content_hash=str(run_recorded),
        predictions_path=predictions_path,
        success_path=root / _SUCCESS_NAME,
        reused=False,
    )


def _xgboost_selections(root: Path, variant: str) -> tuple[Mapping[str, Any], ...]:
    selected: dict[tuple[str, int], int] = {}
    for path in sorted(root.rglob("metadata.json")):
        value = _read_json(path, context=f"{variant} XGBoost metadata")
        if (
            value.get("kind") != "xgboost_development_member"
            or value.get("model_kind") != variant
        ):
            continue
        endpoint = str(value.get("endpoint", ""))
        seed = _strict_seed(value.get("seed"), context=path)
        if endpoint not in ENDPOINTS:
            raise FrozenRouteError(f"Invalid frozen endpoint in {path}")
        best_iteration = _nonnegative_int(
            value.get("best_iteration"), context=f"{path} best_iteration"
        )
        feature_names = value.get("feature_names")
        if not isinstance(feature_names, list) or not feature_names:
            raise FrozenRouteError(
                f"Frozen XGBoost feature-name contract is absent: {path}"
            )
        try:
            assert_shadow_free(feature_names)
        except (TypeError, ValueError) as exc:
            raise FrozenRouteError(
                f"Frozen XGBoost feature-name contract is invalid: {path}"
            ) from exc
        _strict_existing_file(
            path.parent / "preprocessor.joblib",
            context=f"{variant} frozen preprocessor",
        )
        success = _read_json(
            path.parent / "success.json", context="XGBoost member success"
        )
        if (
            success.get("status") != "success"
            or success.get("best_iteration") != best_iteration
        ):
            raise FrozenRouteError(
                f"XGBoost frozen iteration differs between metadata and success: {path}"
            )
        key = (endpoint, seed)
        if key in selected:
            raise FrozenRouteError(f"Duplicate frozen XGBoost member: {key}")
        selected[key] = best_iteration
    expected = {
        (endpoint, seed) for endpoint in ENDPOINTS for seed in FINAL_ENSEMBLE_SEEDS
    }
    if set(selected) != expected:
        raise FrozenRouteError(
            f"{variant} lacks a complete frozen endpoint/seed iteration grid"
        )
    return tuple(
        MappingProxyType(
            {
                "endpoint": endpoint,
                "seed": seed,
                "best_iteration": selected[(endpoint, seed)],
                "preprocessor_path": str(
                    (root / endpoint / f"seed_{seed}" / "preprocessor.joblib").resolve()
                ),
                "preprocessor_sha256": _sha256_file(
                    root / endpoint / f"seed_{seed}" / "preprocessor.joblib"
                ),
                "feature_contract_path": str(
                    (root / endpoint / f"seed_{seed}" / "metadata.json").resolve()
                ),
                "feature_contract_sha256": _sha256_file(
                    root / endpoint / f"seed_{seed}" / "metadata.json"
                ),
                "feature_names": list(
                    assert_shadow_free(
                        _read_json(
                            root / endpoint / f"seed_{seed}" / "metadata.json",
                            context=f"{variant} XGBoost metadata",
                        )["feature_names"]
                    )
                ),
            }
        )
        for endpoint in ENDPOINTS
        for seed in FINAL_ENSEMBLE_SEEDS
    )


def _chemprop_selections(
    root: Path, record: Mapping[str, Any], variant: str
) -> tuple[Mapping[str, Any], ...]:
    selected: dict[int, int] = {}
    preprocessing: dict[int, dict[str, Any]] = {}
    completion = record.get("completion")
    assert isinstance(completion, Mapping)
    explicit = completion.get("selected_epochs")
    if explicit is not None:
        if not isinstance(explicit, Mapping):
            raise FrozenRouteError(f"{variant} selected_epochs must be a mapping")
        for seed_text, value in explicit.items():
            seed = _strict_seed(seed_text, context=f"{variant} selected_epochs")
            selected[seed] = _positive_int(
                value, context=f"{variant} seed {seed} frozen epochs"
            )

    for path in sorted(root.rglob("training_success.json")):
        success = _read_json(path, context=f"{variant} Chemprop training success")
        task = _read_json(
            path.parent / "training_task.json",
            context=f"{variant} Chemprop training task",
        )
        if task.get("kind") != "chemprop_development_member":
            continue
        seed = _strict_seed(task.get("seed"), context=path.parent)
        preprocessor = _strict_existing_file(
            path.parent / "preprocessor.joblib",
            context=f"{variant} frozen preprocessor",
        )
        descriptor_features = _strict_existing_file(
            path.parent / "descriptor_features.csv",
            context=f"{variant} frozen descriptor feature contract",
        )
        feature_table = pd.read_csv(descriptor_features, keep_default_na=False)
        if tuple(feature_table.columns) != ("feature_name", "family"):
            raise FrozenRouteError(
                f"{variant} descriptor feature schema is invalid: {descriptor_features}"
            )
        try:
            feature_names = assert_shadow_free(
                feature_table["feature_name"].astype(str)
            )
        except (TypeError, ValueError) as exc:
            raise FrozenRouteError(
                f"{variant} descriptor features are invalid: {descriptor_features}"
            ) from exc
        if not feature_names:
            raise FrozenRouteError(f"{variant} descriptor feature contract is empty")
        preprocessing[seed] = {
            "preprocessor_path": str(preprocessor),
            "preprocessor_sha256": _sha256_file(preprocessor),
            "feature_contract_path": str(descriptor_features),
            "feature_contract_sha256": _sha256_file(descriptor_features),
            "feature_names": list(feature_names),
        }
        candidates: list[int] = []
        for source in (task, success):
            for key in _SELECTION_KEYS:
                if key in source:
                    candidates.append(
                        _positive_int(
                            source[key],
                            context=f"{path.parent} {key}",
                        )
                    )
        if candidates and len(set(candidates)) != 1:
            raise FrozenRouteError(
                f"Conflicting frozen Chemprop epochs for seed {seed}"
            )
        if candidates:
            epoch = candidates[0]
            if seed in selected and selected[seed] != epoch:
                raise FrozenRouteError(
                    f"Manifest/file Chemprop epoch mismatch for seed {seed}"
                )
            selected[seed] = epoch

    expected = set(FINAL_ENSEMBLE_SEEDS)
    if set(selected) != expected:
        raise FrozenRouteError(
            f"{variant} lacks an explicit frozen epoch for every seed; "
            "the default/max epoch is not a valid substitute"
        )
    if set(preprocessing) != expected:
        raise FrozenRouteError(
            f"{variant} lacks the official-train-frozen preprocessor contract"
        )
    return tuple(
        MappingProxyType(
            {
                "seed": seed,
                "epochs": selected[seed],
                **preprocessing[seed],
            }
        )
        for seed in FINAL_ENSEMBLE_SEEDS
    )


def _validate_adapter_result(
    result: Mapping[str, Any],
    *,
    variant: str,
    variant_root: Path,
    expected_members: Sequence[Mapping[str, Any]],
    expected_ids: Sequence[str],
) -> pd.DataFrame:
    if not isinstance(result, Mapping):
        raise TypeError(f"{variant} adapter result must be a mapping")
    if result.get("schema") != ADAPTER_RESULT_SCHEMA:
        raise FrozenRouteError(f"{variant} adapter result schema is invalid")
    for path in variant_root.rglob("*"):
        if path.is_file() and path.name in _RESERVED_MARKER_NAMES:
            raise FrozenRouteError(
                f"Adapter must not write a success/completion marker: {path}"
            )
    members = result.get("members")
    if not isinstance(members, list):
        raise FrozenRouteError(f"{variant} adapter lacks member audits")
    _validate_member_results(
        members,
        expected_members=expected_members,
        variant_root=variant_root,
    )
    if "predictions" in result and "predictions_path" in result:
        raise FrozenRouteError(
            f"{variant} adapter must return predictions or predictions_path, not both"
        )
    if "predictions" in result:
        predictions = result["predictions"]
        if not isinstance(predictions, pd.DataFrame):
            raise TypeError(f"{variant} predictions must be a pandas DataFrame")
        frame = predictions.copy()
    else:
        path = _safe_relative_file(
            variant_root,
            result.get("predictions_path"),
            context=f"{variant} predictions_path",
        )
        frame = pd.read_csv(path, keep_default_na=False)
    frame = _validate_predictions(
        frame, expected_ids=expected_ids, expected_variants=(variant,)
    )
    frame.to_csv(variant_root / "predictions.csv", index=False, lineterminator="\n")
    normalized_members: list[dict[str, Any]] = []
    for member in members:
        normalized_members.append(dict(member))
    _write_json(
        variant_root / "adapter_result.json",
        {
            "schema": ADAPTER_RESULT_SCHEMA,
            "variant": variant,
            "members": normalized_members,
            "prediction_sha256": _sha256_file(variant_root / "predictions.csv"),
        },
    )
    _verify_adapter_directory(variant_root, expected_members=expected_members)
    return frame


def _validate_member_results(
    members: Sequence[Any],
    *,
    expected_members: Sequence[Mapping[str, Any]],
    variant_root: Path,
) -> None:
    expected = {str(item["member_key"]): dict(item) for item in expected_members}
    if len(expected) != len(expected_members):
        raise FrozenRouteError("Expected member keys are not unique")
    observed: dict[str, Mapping[str, Any]] = {}
    accounted_files: set[str] = set()
    for item in members:
        if not isinstance(item, Mapping):
            raise TypeError("Adapter member audit must be a mapping")
        key = str(item.get("member_key", ""))
        if key not in expected or key in observed:
            raise FrozenRouteError(f"Unexpected or duplicate adapter member: {key}")
        allowed_keys = {
            *expected[key],
            "model_files",
            "model_artifact",
            "model_format",
            "model_validated",
        }
        if set(item) != allowed_keys:
            raise FrozenRouteError(
                f"Adapter member {key} must contain only the frozen contract plus "
                "model_files/model_artifact/model_format/model_validated"
            )
        if {name: item[name] for name in expected[key]} != expected[key]:
            raise FrozenRouteError(
                f"Adapter member {key} changed a freeze-selected parameter or fit contract"
            )
        if item.get("model_validated") is not True:
            raise FrozenRouteError(f"Adapter did not validate model member {key}")
        model_files = item.get("model_files")
        if not isinstance(model_files, list) or not model_files:
            raise FrozenRouteError(f"Adapter model member {key} lacks model files")
        artifact_value = item.get("model_artifact")
        if artifact_value not in model_files:
            raise FrozenRouteError(
                f"Adapter model member {key} must identify one model_artifact "
                "from model_files"
            )
        for value in model_files:
            path = _safe_relative_file(
                variant_root, value, context=f"model file for {key}"
            )
            relative = path.relative_to(variant_root).as_posix()
            if relative in accounted_files:
                raise FrozenRouteError(f"Model file is shared/duplicated: {relative}")
            if path.stat().st_size < 1:
                raise FrozenRouteError(f"Model file is empty: {path}")
            accounted_files.add(relative)
        artifact = _safe_relative_file(
            variant_root, artifact_value, context=f"model artifact for {key}"
        )
        _verify_model_artifact(
            artifact,
            model_format=item.get("model_format"),
            expected=expected[key],
        )
        observed[key] = item
    if set(observed) != set(expected):
        raise FrozenRouteError("Adapter model-member grid is incomplete")
    actual = {
        path.relative_to(variant_root).as_posix()
        for path in variant_root.rglob("*")
        if path.is_file()
        and path.name not in {"predictions.csv", "adapter_result.json"}
    }
    if actual != accounted_files:
        raise FrozenRouteError(
            "Adapter directory contains untracked or missing model payloads"
        )


def _verify_model_artifact(
    path: Path, *, model_format: Any, expected: Mapping[str, Any]
) -> None:
    """Parse the declared primary model with the family-native safe loader.

    A boolean adapter attestation and arbitrary non-empty bytes are not model
    evidence.  This check is intentionally modest: it verifies the persisted
    artifact format and the freeze-selected iteration/epoch contract.  The
    explicit adapter remains responsible for translating the verified
    feature snapshot into family-native inference inputs.
    """

    family = expected.get("model_family")
    frozen_parameter = expected.get("frozen_parameter")
    if not isinstance(frozen_parameter, Mapping):
        raise FrozenRouteError("Frozen member lacks a model-parameter contract")
    if family == "xgboost":
        if model_format != "xgboost_booster" or path.suffix.lower() not in {
            ".json",
            ".ubj",
        }:
            raise FrozenRouteError(
                "XGBoost model_artifact must be a .json/.ubj xgboost_booster"
            )
        try:
            import xgboost as xgb
        except ImportError as exc:
            raise FrozenRouteError(
                "xgboost is required to validate a frozen XGBoost model artifact"
            ) from exc
        if str(getattr(xgb, "__version__", "")) != XGBOOST_REQUIRED_VERSION:
            raise FrozenRouteError(
                f"Expected xgboost=={XGBOOST_REQUIRED_VERSION} for model validation"
            )
        try:
            booster = xgb.Booster()
            booster.load_model(str(path))
            rounds = int(booster.num_boosted_rounds())
            features = int(booster.num_features())
        except Exception as exc:
            raise FrozenRouteError(
                f"XGBoost model artifact is not loadable: {path}"
            ) from exc
        expected_rounds = frozen_parameter.get("n_estimators")
        expected_features = len(
            tuple(expected.get("preprocessing_contract", {}).get("feature_names", ()))
        )
        if (
            rounds != expected_rounds
            or expected_features < 1
            or features != expected_features
        ):
            raise FrozenRouteError(
                "XGBoost model artifact differs from the frozen tree/feature contract"
            )
        return
    if family == "chemprop":
        if (
            model_format != "chemprop_lightning_checkpoint"
            or path.suffix.lower() != ".ckpt"
        ):
            raise FrozenRouteError(
                "Chemprop model_artifact must be a .ckpt chemprop_lightning_checkpoint"
            )
        try:
            import torch
        except ImportError as exc:
            raise FrozenRouteError(
                "torch is required to validate a frozen Chemprop checkpoint"
            ) from exc
        try:
            import chemprop
        except ImportError as exc:
            raise FrozenRouteError(
                "chemprop is required to validate a frozen Chemprop checkpoint"
            ) from exc
        if str(getattr(chemprop, "__version__", "")) != CHEMPROP_REQUIRED_VERSION:
            raise FrozenRouteError(
                f"Expected chemprop=={CHEMPROP_REQUIRED_VERSION} for model validation"
            )
        try:
            unsafe_globals = set(
                torch.serialization.get_unsafe_globals_in_checkpoint(path)
            )
            unexpected_globals = unsafe_globals - _CHEMPROP_CHECKPOINT_SAFE_GLOBALS
            if unexpected_globals:
                raise FrozenRouteError(
                    "Chemprop checkpoint contains unapproved serialized globals: "
                    f"{sorted(unexpected_globals)}"
                )
            safe_globals = []
            for qualified_name in sorted(unsafe_globals):
                module_name, attribute_name = qualified_name.rsplit(".", 1)
                safe_globals.append(
                    getattr(importlib.import_module(module_name), attribute_name)
                )
            with torch.serialization.safe_globals(safe_globals):
                checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            if isinstance(exc, FrozenRouteError):
                raise
            raise FrozenRouteError(
                f"Chemprop model artifact is not a safely loadable checkpoint: {path}"
            ) from exc
        if not isinstance(checkpoint, Mapping):
            raise FrozenRouteError("Chemprop checkpoint root must be a mapping")
        state_dict = checkpoint.get("state_dict")
        epoch = checkpoint.get("epoch")
        state_keys = (
            tuple(str(value) for value in state_dict)
            if isinstance(state_dict, Mapping)
            else ()
        )
        if (
            not isinstance(state_dict, Mapping)
            or not state_dict
            or not any("message_passing" in value for value in state_keys)
            or not any("predictor" in value for value in state_keys)
            or isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch + 1 != frozen_parameter.get("epochs")
        ):
            raise FrozenRouteError(
                "Chemprop checkpoint lacks a non-empty state_dict or the "
                "freeze-selected final epoch"
            )
        return
    raise FrozenRouteError(f"Unsupported frozen model family: {family}")


def _verify_adapter_directory(
    root: Path, *, expected_members: Sequence[Mapping[str, Any]]
) -> None:
    _strict_existing_directory(root, context="variant adapter output")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise FrozenRouteError(f"Symlink is forbidden in adapter output: {path}")
        if path.is_file() and path.name in _RESERVED_MARKER_NAMES:
            raise FrozenRouteError(
                f"Adapter must not write a success/completion marker: {path}"
            )
    record = _read_json(root / "adapter_result.json", context="adapter result ledger")
    if record.get("schema") != ADAPTER_RESULT_SCHEMA:
        raise FrozenRouteError("Adapter result ledger schema is invalid")
    members = record.get("members")
    if not isinstance(members, list):
        raise FrozenRouteError("Adapter result ledger lacks members")
    _validate_member_results(
        members, expected_members=expected_members, variant_root=root
    )
    predictions = root / "predictions.csv"
    if record.get("prediction_sha256") != _sha256_file(predictions):
        raise FrozenRouteError("Adapter prediction hash changed")


def _validate_predictions(
    frame: pd.DataFrame,
    *,
    expected_ids: Sequence[str],
    expected_variants: Sequence[str],
) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Predictions must be a pandas DataFrame")
    if tuple(frame.columns) != PREDICTION_COLUMNS:
        raise FrozenRouteError(
            f"Prediction columns must be exactly {PREDICTION_COLUMNS}"
        )
    result = frame.copy()
    for column in ("molecule_id", "endpoint", "variant"):
        result[column] = result[column].astype(str)
        if result[column].str.strip().eq("").any():
            raise FrozenRouteError(f"Prediction {column} contains a blank value")
    values = pd.to_numeric(result["prediction"], errors="coerce")
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
        raise FrozenRouteError("Predictions must all be finite numeric values")
    result["prediction"] = values.astype(float)
    expected_grid = {
        (molecule_id, endpoint, variant)
        for molecule_id in expected_ids
        for endpoint in ENDPOINTS
        for variant in expected_variants
    }
    observed_grid = set(
        result.loc[:, ["molecule_id", "endpoint", "variant"]].itertuples(
            index=False, name=None
        )
    )
    if (
        len(result) != len(expected_grid)
        or result.duplicated(["molecule_id", "endpoint", "variant"]).any()
        or observed_grid != expected_grid
    ):
        raise FrozenRouteError(
            "Predictions have missing, duplicate, extra, or misidentified rows"
        )
    return result


def _wide_predictions_from_long(
    frame: pd.DataFrame,
    *,
    variant: str,
    expected_ids: Sequence[str],
) -> pd.DataFrame:
    """Deterministically pivot one verified long variant for evaluation.py."""

    if variant not in VARIANTS:
        raise FrozenRouteError(f"Unknown prediction variant: {variant}")
    subset = frame.loc[frame["variant"] == variant].copy()
    subset = _validate_predictions(
        subset, expected_ids=expected_ids, expected_variants=(variant,)
    )
    pivot = subset.pivot(index="molecule_id", columns="endpoint", values="prediction")
    pivot = pivot.reindex(index=list(expected_ids), columns=list(ENDPOINTS))
    if pivot.isna().any().any():
        raise FrozenRouteError(f"Cannot pivot incomplete predictions for {variant}")
    return pd.DataFrame(
        {
            "IHM_ID": list(expected_ids),
            "LogD_prediction": pivot["LogD"].to_numpy(dtype=float),
            "KSOL_prediction": pivot["KSOL"].to_numpy(dtype=float),
        }
    )


def _verify_payload_ledger(root: Path, value: Any, *, context: str) -> None:
    _verify_ledger_exact(root, value, excluded_basenames={"heartbeat.json"})


def _verify_ledger_exact(
    root: Path,
    value: Any,
    *,
    excluded_paths: set[str] | frozenset[str] = frozenset(),
    excluded_basenames: set[str] | frozenset[str] = frozenset(),
) -> None:
    if not isinstance(value, list):
        raise FrozenRouteError(f"File ledger is absent for {root}")
    recorded: set[str] = set()
    for item in value:
        if not isinstance(item, Mapping):
            raise FrozenRouteError(f"Malformed file ledger for {root}")
        path = _safe_relative_file(root, item.get("path"), context=f"ledger {root}")
        relative = path.relative_to(root).as_posix()
        if relative in recorded:
            raise FrozenRouteError(f"Duplicate ledger path: {relative}")
        if (
            item.get("sha256") != _sha256_file(path)
            or item.get("size_bytes") != path.stat().st_size
        ):
            raise FrozenRouteError(f"File ledger hash/size mismatch: {path}")
        recorded.add(relative)
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path.name not in excluded_basenames
        and path.relative_to(root).as_posix() not in excluded_paths
    }
    if recorded != actual:
        raise FrozenRouteError(f"File ledger is incomplete or has extra paths: {root}")


def _directory_ledger(
    root: Path,
    *,
    excluded_paths: set[str] | frozenset[str] = frozenset(),
    excluded_basenames: set[str] | frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise FrozenRouteError(f"Symlink is forbidden in output: {path}")
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if path.name in excluded_basenames or relative in excluded_paths:
            continue
        records.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return records


def _frozen_variant_root(value: Any, *, variant: str) -> Path:
    if not isinstance(value, str) or not value:
        raise FrozenRouteError(f"Freeze root is absent for {variant}")
    path = Path(value)
    if not path.is_absolute():
        raise FrozenRouteError(f"Freeze root must be absolute for {variant}")
    canonical = path.resolve(strict=False)
    if path != canonical:
        raise FrozenRouteError(
            f"Freeze root must already be canonical for {variant}: {path}"
        )
    return _strict_existing_directory(path, context=f"{variant} freeze root")


def _safe_relative_file(root: Path, value: Any, *, context: str) -> Path:
    if not isinstance(value, str) or not value:
        raise FrozenRouteError(f"{context} must be a non-empty relative path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or relative.as_posix() != value:
        raise FrozenRouteError(f"{context} contains path escape/non-canonical syntax")
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise FrozenRouteError(f"{context} is missing or is a symlink: {path}")
    resolved_root = root.resolve()
    resolved = path.resolve()
    if not resolved.is_relative_to(resolved_root):
        raise FrozenRouteError(f"{context} escapes its declared root")
    _reject_symlink_components(path, stop=resolved_root, context=context)
    return path


def _strict_existing_file(value: str | Path, *, context: str) -> Path:
    path = Path(value)
    if path.is_symlink() or not path.is_file():
        raise FrozenRouteError(f"{context} is missing or is a symlink: {path}")
    _reject_symlink_components(path, context=context)
    return path.resolve()


def _strict_existing_directory(value: str | Path, *, context: str) -> Path:
    path = Path(value)
    if path.is_symlink() or not path.is_dir():
        raise FrozenRouteError(f"{context} is missing or is a symlink: {path}")
    _reject_symlink_components(path, context=context)
    return path.resolve()


def _strict_output_path(value: str | Path) -> Path:
    path = Path(value)
    if path.name in {"", ".", ".."}:
        raise FrozenRouteError("Frozen-route output path is too broad")
    if path.is_symlink():
        raise FrozenRouteError("Frozen-route output path must not be a symlink")
    if path.exists():
        _reject_symlink_components(path, context="frozen-route output")
        return path.resolve()
    _reject_symlink_components(path.parent, context="frozen-route output parent")
    parent = path.parent.resolve()
    _reject_symlink_components(parent, context="frozen-route output parent")
    return parent / path.name


def _reject_symlink_components(
    path: Path, *, context: str, stop: Path | None = None
) -> None:
    current = path
    boundary = stop.resolve() if stop is not None else None
    while True:
        if current.exists() and current.is_symlink():
            raise FrozenRouteError(f"{context} contains a symlink component: {current}")
        if boundary is not None and current.resolve() == boundary:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent


def _read_json(path: Path, *, context: str) -> dict[str, Any]:
    _strict_existing_file(path, context=context)
    try:
        value = json.loads(path.read_text(encoding="ascii"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise FrozenRouteError(f"{context} is unreadable or invalid") from exc
    if not isinstance(value, dict):
        raise FrozenRouteError(f"{context} root must be a JSON object")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"Write-once artifact already exists: {path}")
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
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    return sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _newline_id_sha256(values: Sequence[str]) -> str:
    return sha256(
        "".join(f"{value}\n" for value in sorted(values)).encode("ascii")
    ).hexdigest()


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _strict_seed(value: Any, *, context: object) -> int:
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise FrozenRouteError(f"Invalid frozen seed in {context}") from exc
    if seed not in FINAL_ENSEMBLE_SEEDS:
        raise FrozenRouteError(f"Unexpected frozen seed {seed} in {context}")
    return seed


def _positive_int(value: Any, *, context: str) -> int:
    result = _nonnegative_int(value, context=context)
    if result < 1:
        raise FrozenRouteError(f"{context} must be positive")
    return result


def _nonnegative_int(value: Any, *, context: str) -> int:
    if isinstance(value, bool):
        raise FrozenRouteError(f"{context} must be an integer")
    try:
        result = int(value)
    except (TypeError, ValueError) as exc:
        raise FrozenRouteError(f"{context} must be an integer") from exc
    if result < 0 or str(value).strip() != str(result):
        raise FrozenRouteError(f"{context} must be a canonical nonnegative integer")
    return result


def _callable_identity(value: Callable[..., Any]) -> str:
    name = (
        f"{getattr(value, '__module__', '')}."
        f"{getattr(value, '__qualname__', type(value).__qualname__)}"
    )
    try:
        source_hash = sha256(inspect.getsource(value).encode("utf-8")).hexdigest()
    except (OSError, TypeError):
        call = value.__call__
        try:
            source_hash = sha256(inspect.getsource(call).encode("utf-8")).hexdigest()
        except (OSError, TypeError):
            source_hash = "source_unavailable"
    return f"{name}@{source_hash}"


# Intent-revealing aliases for callers that use refit terminology.
prepare_frozen_route = build_frozen_route_plan
run_frozen_refit_and_inference = run_frozen_route
