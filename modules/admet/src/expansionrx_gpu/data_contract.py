"""Hard data-boundary checks for the ExpansionRx Pass1 training workflow.

This module deliberately uses plain mappings rather than reading CSV files.
Callers decide which approved, non-test source to read; these checks then make
the split, endpoint-scale, and compute-to-model identities explicit.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import math
from typing import Any, Iterable, Mapping


class Split(str, Enum):
    """The only dataset roles allowed in the ExpansionRx workflow."""

    EXPANSIONRX_TRAIN = "train"
    EXPANSIONRX_VALIDATION = "public_validation"
    INHOUSE_TEST = "inhouse_test"
    RAW_ONLY = "raw_only"
    # Short names are aliases, not additional roles.
    TRAIN = "train"
    VALIDATION = "public_validation"
    PUBLIC_VALIDATION = "public_validation"
    IN_HOUSE_TEST = "inhouse_test"


# Compatibility-friendly aliases for callers that prefer the dataset names.
DatasetSplit = Split


class Endpoint(str, Enum):
    LOGD = "LogD"
    KSOL = "KSOL"


EXPANSIONRX_TRAIN_COUNT = 5_326
EXPANSIONRX_VALIDATION_COUNT = 2_282
INHOUSE_TEST_COUNT = 69
COMPUTE_MOLECULE_COUNT = 7_617
MODEL_MOLECULE_COUNT = 7_608
COMPUTE_ONLY_MOLECULE_COUNT = COMPUTE_MOLECULE_COUNT - MODEL_MOLECULE_COUNT

SOAP_SPECIES = ("H", "C", "N", "O", "F", "S", "Cl", "Br", "I")
SOAP_DIMENSION = 2_664
PASS1_INDEX = 1

# E-0001829 is a raw-only duplicate measurement.  EXR00004 is computed once,
# but modelling must resolve it only to the ML-ready E-0014119 record.
EXR00004_COMPUTE_ID = "EXR00004"
EXR00004_MODEL_RECORD_ID = "E-0014119"
RAW_ONLY_RECORD_IDS = frozenset({"E-0001829"})
COMPUTE_TO_MODEL_OVERRIDES = {EXR00004_COMPUTE_ID: EXR00004_MODEL_RECORD_ID}

# Canonical sorted-ID digests from the reviewed official ExpansionRx sources.
# They prevent a self-consistent 5,326/2,282 replacement cohort from being
# accepted merely because its cardinalities match.
OFFICIAL_TRAIN_MODEL_IDS_SHA256 = (
    "dc6207014b4d7d6afb6e78ed9ae478bbe34c4174bce0f2d00eec2dcccf8105d2"
)
OFFICIAL_VALIDATION_MODEL_IDS_SHA256 = (
    "08b49ad11143d5378880dd7d7086f82a418a22abd482418e85c638453e1eb70c"
)
OFFICIAL_MODEL_COMPUTE_BRIDGE_SHA256 = (
    "166f4eaca4165ef85481e5c9f766ff9d46f8d9d080a38277e9ace1e06f72232f"
)


@dataclass(frozen=True)
class BridgeValidation:
    """Auditable result of a compute-manifest to model-table reconciliation."""

    compute_count: int
    model_count: int
    compute_only_count: int
    resolved_model_ids: tuple[str, ...]


def coerce_split(value: Split | str) -> Split:
    """Return an explicit split enum, rejecting unknown aliases."""
    if isinstance(value, Split):
        return value
    try:
        return Split(str(value))
    except ValueError as exc:
        raise ValueError(f"Unsupported dataset split: {value!r}") from exc


def is_training_split(value: Split | str) -> bool:
    return coerce_split(value) in {
        Split.EXPANSIONRX_TRAIN,
        Split.EXPANSIONRX_VALIDATION,
    }


def validate_split_counts(counts: Mapping[Split | str, int], *, strict: bool = True) -> None:
    """Validate the locked official split cardinalities.

    ``strict=False`` is useful for synthetic fixtures.  It still rejects an
    in-house count other than 69 when that split is supplied, because that role
    is a locked test cohort rather than a development split.
    """
    normalized = {coerce_split(key): int(value) for key, value in counts.items()}
    if any(value < 0 for value in normalized.values()):
        raise ValueError("Split counts cannot be negative")
    expected = {
        Split.EXPANSIONRX_TRAIN: EXPANSIONRX_TRAIN_COUNT,
        Split.EXPANSIONRX_VALIDATION: EXPANSIONRX_VALIDATION_COUNT,
        Split.INHOUSE_TEST: INHOUSE_TEST_COUNT,
    }
    if strict:
        missing = set(expected).difference(normalized)
        if missing:
            raise ValueError(f"Missing locked split counts: {sorted(item.value for item in missing)}")
        for split, required in expected.items():
            if normalized[split] != required:
                raise ValueError(f"{split.value} must contain {required} records")
    elif Split.INHOUSE_TEST in normalized and normalized[Split.INHOUSE_TEST] != INHOUSE_TEST_COUNT:
        raise ValueError(f"inhouse_test must contain {INHOUSE_TEST_COUNT} records")


def validate_development_split_counts(counts: Mapping[Split | str, int], *, strict: bool = True) -> None:
    """Validate only the two official development roles.

    A training snapshot must not carry in-house rows merely to satisfy a count
    check; the test cohort's locked cardinality is validated separately by
    ``validate_split_counts`` when its metadata is reviewed.
    """
    normalized = {coerce_split(key): int(value) for key, value in counts.items()}
    forbidden = set(normalized).difference({Split.EXPANSIONRX_TRAIN, Split.EXPANSIONRX_VALIDATION})
    if forbidden:
        raise ValueError(f"Development counts cannot include: {sorted(item.value for item in forbidden)}")
    if strict:
        expected = {
            Split.EXPANSIONRX_TRAIN: EXPANSIONRX_TRAIN_COUNT,
            Split.EXPANSIONRX_VALIDATION: EXPANSIONRX_VALIDATION_COUNT,
        }
        if normalized != expected:
            raise ValueError(
                "Official development splits must be exactly "
                f"train={EXPANSIONRX_TRAIN_COUNT}, public_validation={EXPANSIONRX_VALIDATION_COUNT}"
            )


def validate_official_development_ids(
    model_ids: Iterable[object],
    compute_ids: Iterable[object],
    splits: Iterable[Split | str],
    *,
    strict: bool = True,
) -> None:
    """Bind strict development snapshots to the reviewed official ID sets."""

    model = tuple(str(value) for value in model_ids)
    compute = tuple(str(value) for value in compute_ids)
    roles = tuple(coerce_split(value).value for value in splits)
    if not (len(model) == len(compute) == len(roles)):
        raise ValueError("Development ID, compute ID, and split arrays differ in length")
    if len(set(model)) != len(model):
        raise ValueError("Development model IDs are not unique")
    if not strict:
        return

    def digest(lines: Iterable[str]) -> str:
        return sha256("".join(lines).encode("ascii")).hexdigest()

    train_ids = sorted(
        identifier
        for identifier, role in zip(model, roles, strict=True)
        if role == Split.EXPANSIONRX_TRAIN.value
    )
    validation_ids = sorted(
        identifier
        for identifier, role in zip(model, roles, strict=True)
        if role == Split.EXPANSIONRX_VALIDATION.value
    )
    observed = {
        "train": digest(f"{value}\n" for value in train_ids),
        "public_validation": digest(f"{value}\n" for value in validation_ids),
        "model_compute": digest(
            f"{model_id}\t{compute_id}\n"
            for model_id, compute_id in sorted(zip(model, compute, strict=True))
        ),
    }
    expected = {
        "train": OFFICIAL_TRAIN_MODEL_IDS_SHA256,
        "public_validation": OFFICIAL_VALIDATION_MODEL_IDS_SHA256,
        "model_compute": OFFICIAL_MODEL_COMPUTE_BRIDGE_SHA256,
    }
    if observed != expected:
        raise ValueError(
            "Development identities do not match the reviewed official "
            f"ExpansionRx contract: observed={observed}"
        )


def assert_training_records(records: Iterable[Mapping[str, Any]], *, split_key: str = "split") -> tuple[Mapping[str, Any], ...]:
    """Freeze a training input after refusing any test or raw-only record.

    This is the guard training entry points must call *after* loading an
    approved development source and before targets/features are selected.  It
    never reads a path and therefore cannot load in-house labels itself.
    """
    frozen = tuple(records)
    for position, row in enumerate(frozen):
        if split_key not in row:
            raise ValueError(f"Training record {position} lacks {split_key!r}")
        split = coerce_split(row[split_key])
        if not is_training_split(split):
            raise ValueError(
                f"Training input cannot contain {split.value} records; "
                "in-house labels are test-only"
            )
    return frozen


def transform_endpoint_value(
    endpoint: Endpoint | str,
    value: float,
    split: Split | str,
    *,
    ksol_already_log10: bool | None = None,
) -> float:
    """Apply the sole permitted endpoint scale conversion.

    LogD is an identity transform.  ExpansionRx KSOL is input in micromolar
    and becomes ``log10(uM)``.  In-house KSOL is already ``log10(uM)`` and
    callers must explicitly state that fact so an accidental second logarithm
    cannot silently pass.
    """
    if isinstance(endpoint, Endpoint):
        endpoint_value = endpoint
    else:
        try:
            endpoint_value = Endpoint(str(endpoint))
        except ValueError as exc:
            raise ValueError(f"Unsupported endpoint: {endpoint!r}") from exc
    split_value = coerce_split(split)
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{endpoint_value.value} must be numeric") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{endpoint_value.value} must be finite")
    if endpoint_value is Endpoint.LOGD:
        return numeric
    if split_value is Split.INHOUSE_TEST:
        if ksol_already_log10 is not True:
            raise ValueError("In-house KSOL requires ksol_already_log10=True")
        return numeric
    if split_value not in {Split.EXPANSIONRX_TRAIN, Split.EXPANSIONRX_VALIDATION}:
        raise ValueError("KSOL conversion is defined only for ExpansionRx model splits")
    if ksol_already_log10 is True:
        raise ValueError("ExpansionRx KSOL is micromolar and must not be marked already-log10")
    if numeric <= 0:
        raise ValueError("ExpansionRx KSOL in micromolar must be strictly positive")
    return math.log10(numeric)


def normalize_targets(
    record: Mapping[str, Any], *, split_key: str = "split", logd_key: str = "LogD", ksol_key: str = "KSOL", ksol_already_log10_key: str = "ksol_already_log10",
) -> dict[str, float]:
    """Return LogD and KSOL in their model scale, with explicit KSOL provenance."""
    for key in (split_key, logd_key, ksol_key):
        if key not in record:
            raise ValueError(f"Target record lacks {key!r}")
    split = coerce_split(record[split_key])
    return {
        Endpoint.LOGD.value: transform_endpoint_value(Endpoint.LOGD, record[logd_key], split),
        Endpoint.KSOL.value: transform_endpoint_value(
            Endpoint.KSOL,
            record[ksol_key],
            split,
            ksol_already_log10=record.get(ksol_already_log10_key),
        ),
    }


def validate_soap_contract(species: Iterable[str], dimension: int) -> None:
    observed = tuple(str(item) for item in species)
    if observed != SOAP_SPECIES:
        raise ValueError(f"SOAP species must be {SOAP_SPECIES}, got {observed}")
    if int(dimension) != SOAP_DIMENSION:
        raise ValueError(f"SOAP dimension must be {SOAP_DIMENSION}, got {dimension}")


def _row_id(row: Mapping[str, Any], keys: tuple[str, ...], label: str) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    raise ValueError(f"{label} lacks one of {keys}")


def _source_ids(row: Mapping[str, Any]) -> set[str]:
    raw = row.get("source_record_ids", row.get("source_ids", ""))
    if raw is None:
        return set()
    if isinstance(raw, str):
        return {item.strip() for item in raw.replace(",", ";").split(";") if item.strip()}
    return {str(item).strip() for item in raw if str(item).strip()}


def validate_compute_to_model_bridge(
    compute_rows: Iterable[Mapping[str, Any]],
    model_rows: Iterable[Mapping[str, Any]],
    *,
    strict_counts: bool = False,
) -> BridgeValidation:
    """Validate the 7,617-compute to 7,608-model identity bridge.

    Compute IDs are accepted as ``IHM_ID``/``compute_id`` and model IDs as
    ``Molecule Name``/``model_record_id``.  The production compute manifest
    intentionally keeps the raw-only ``E-0001829`` row as EXR00004's primary
    row while retaining ``E-0014119`` in ``source_record_ids``.  Therefore the
    bridge is resolved from the intersection of source IDs and the approved
    model table, rather than by blindly trusting that primary row.  Every
    approved model row must resolve exactly once in strict mode.
    """
    compute = tuple(compute_rows)
    model = tuple(model_rows)
    compute_ids = [_row_id(row, ("IHM_ID", "compute_id", "id"), "compute row") for row in compute]
    model_ids = [_row_id(row, ("Molecule Name", "model_record_id", "id"), "model row") for row in model]
    if len(set(compute_ids)) != len(compute_ids):
        raise ValueError("Compute bridge contains duplicate compute IDs")
    if len(set(model_ids)) != len(model_ids):
        raise ValueError("Compute bridge contains duplicate model IDs")
    forbidden = sorted(set(model_ids).intersection(RAW_ONLY_RECORD_IDS))
    if forbidden:
        raise ValueError(f"Raw-only records cannot enter the model table: {forbidden}")
    for position, row in enumerate(model):
        role = row.get("model_split", row.get("split"))
        if role is not None and str(role).strip() not in {
            Split.EXPANSIONRX_TRAIN.value,
            Split.EXPANSIONRX_VALIDATION.value,
        }:
            raise ValueError(
                f"Model row {position} has a non-development split: {role!r}"
            )

    model_id_set = set(model_ids)
    resolved: list[str] = []
    for compute_id, row in zip(compute_ids, compute):
        explicit = row.get("model_record_id", row.get("Molecule Name"))
        sources = _source_ids(row)
        candidates = sources.intersection(model_id_set)
        if explicit is not None and str(explicit).strip() in model_id_set:
            candidates.add(str(explicit).strip())
        if compute_id == EXR00004_COMPUTE_ID:
            if EXR00004_MODEL_RECORD_ID not in model_id_set:
                raise ValueError("EXR00004 requires model record E-0014119")
            if not {EXR00004_MODEL_RECORD_ID, "E-0001829"}.issubset(sources):
                raise ValueError(
                    "EXR00004 source_record_ids must retain both E-0001829 and E-0014119"
                )
            if candidates != {EXR00004_MODEL_RECORD_ID}:
                raise ValueError("EXR00004 may resolve only to E-0014119")
        elif len(candidates) > 1:
            raise ValueError(
                f"Compute row {compute_id} resolves to multiple model records: "
                f"{sorted(candidates)}"
            )
        if candidates:
            resolved.extend(sorted(candidates))

    if strict_counts:
        if len(compute) != COMPUTE_MOLECULE_COUNT:
            raise ValueError(f"Compute manifest must contain {COMPUTE_MOLECULE_COUNT} molecules")
        if len(model) != MODEL_MOLECULE_COUNT:
            raise ValueError(f"Model table must contain {MODEL_MOLECULE_COUNT} molecules")
        if len(compute) - len(model) != COMPUTE_ONLY_MOLECULE_COUNT:
            raise ValueError("Compute-to-model bridge cardinality is inconsistent")
        if EXR00004_COMPUTE_ID not in compute_ids or EXR00004_MODEL_RECORD_ID not in model_id_set:
            raise ValueError("Locked bridge must contain EXR00004 -> E-0014119")
        duplicates = sorted(
            model_id for model_id in set(resolved) if resolved.count(model_id) != 1
        )
        if duplicates:
            raise ValueError(
                f"Model records must resolve exactly once; duplicates: {duplicates[:5]}"
            )
        missing = sorted(model_id_set.difference(resolved))
        extra = sorted(set(resolved).difference(model_id_set))
        if missing or extra or len(resolved) != MODEL_MOLECULE_COUNT:
            raise ValueError(
                "Compute bridge does not cover the approved model table exactly: "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
    return BridgeValidation(
        compute_count=len(compute),
        model_count=len(model),
        compute_only_count=len(compute) - len(resolved),
        resolved_model_ids=tuple(resolved),
    )


# Short aliases kept intentionally obvious for training code.
assert_no_test_labels = assert_training_records
validate_compute_model_bridge = validate_compute_to_model_bridge
