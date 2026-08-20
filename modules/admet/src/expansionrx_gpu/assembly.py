"""Assemble a write-once, development-only ExpansionRx Pass1 entity snapshot.

The public function accepts exactly three approved ExpansionRx sources: the
unique compute manifest, ML-ready fast-descriptor CSV, and a Pass1 run root.
It has no in-house input, path, or label parameter by design.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterable, Mapping, Sequence

try:
    import numpy as np
except ModuleNotFoundError:  # Keep pure identity checks importable without extras.
    np = None  # type: ignore[assignment]

from .data_contract import (
    COMPUTE_MOLECULE_COUNT,
    COMPUTE_ONLY_MOLECULE_COUNT,
    EXPANSIONRX_TRAIN_COUNT,
    EXPANSIONRX_VALIDATION_COUNT,
    EXR00004_COMPUTE_ID,
    EXR00004_MODEL_RECORD_ID,
    MODEL_MOLECULE_COUNT,
    OFFICIAL_MODEL_COMPUTE_BRIDGE_SHA256,
    OFFICIAL_TRAIN_MODEL_IDS_SHA256,
    OFFICIAL_VALIDATION_MODEL_IDS_SHA256,
    PASS1_INDEX,
    RAW_ONLY_RECORD_IDS,
    SOAP_DIMENSION,
    Split,
    validate_compute_to_model_bridge,
    validate_development_split_counts,
    validate_official_development_ids,
)


ASSEMBLY_SCHEMA = "expansionrx_gpu.pass1_development_assembly.v1"
FAST_FEATURE_PREFIXES = ("rdkit__", "recon6__")
ASSEMBLY_ARTIFACT_FILES = (
    "fast_descriptors.npz",
    "e3fp_1024.npz",
    "soap_global.npz",
    "qm_stable.npz",
    "targets.npz",
    "development_table.csv",
    "metadata.json",
)
STABLE_QM_COLUMNS = (
    "formal_charge",
    "atom_count",
    "gas_energy_hartree",
    "gas_homo_hartree",
    "gas_lumo_hartree",
    "gas_gap_hartree",
    "gas_gap_ev",
    "gas_dipole_x_debye",
    "gas_dipole_y_debye",
    "gas_dipole_z_debye",
    "gas_dipole_magnitude_debye",
    "gas_polarizability_xx_au",
    "gas_polarizability_xy_au",
    "gas_polarizability_yy_au",
    "gas_polarizability_xz_au",
    "gas_polarizability_yz_au",
    "gas_polarizability_zz_au",
    "gas_polarizability_isotropic_au",
    "gas_mulliken_charge_sum_e",
    "gas_hirshfeld_charge_sum_e",
    "gas_cm5_charge_sum_e",
    "water_energy_hartree",
    "water_homo_hartree",
    "water_lumo_hartree",
    "water_gap_hartree",
    "water_gap_ev",
    "water_dipole_x_debye",
    "water_dipole_y_debye",
    "water_dipole_z_debye",
    "water_dipole_magnitude_debye",
    "water_polarizability_xx_au",
    "water_polarizability_xy_au",
    "water_polarizability_yy_au",
    "water_polarizability_xz_au",
    "water_polarizability_yz_au",
    "water_polarizability_zz_au",
    "water_polarizability_isotropic_au",
    "water_mulliken_charge_sum_e",
    "water_hirshfeld_charge_sum_e",
    "water_cm5_charge_sum_e",
    "octanol_energy_hartree",
    "octanol_homo_hartree",
    "octanol_lumo_hartree",
    "octanol_gap_hartree",
    "octanol_gap_ev",
    "octanol_dipole_x_debye",
    "octanol_dipole_y_debye",
    "octanol_dipole_z_debye",
    "octanol_dipole_magnitude_debye",
    "octanol_polarizability_xx_au",
    "octanol_polarizability_xy_au",
    "octanol_polarizability_yy_au",
    "octanol_polarizability_xz_au",
    "octanol_polarizability_yz_au",
    "octanol_polarizability_zz_au",
    "octanol_polarizability_isotropic_au",
    "octanol_mulliken_charge_sum_e",
    "octanol_hirshfeld_charge_sum_e",
    "octanol_cm5_charge_sum_e",
    "fixed_geometry_smd_water_delta_e_hartree",
    "fixed_geometry_smd_octanol_delta_e_hartree",
    "fixed_geometry_smd_water_to_octanol_delta_e_hartree",
    "fixed_geometry_smd_water_delta_e_kcal_mol",
    "fixed_geometry_smd_octanol_delta_e_kcal_mol",
    "fixed_geometry_smd_water_to_octanol_delta_e_kcal_mol",
)


@dataclass(frozen=True)
class AssemblyResult:
    output_dir: Path
    manifest_sha256: str
    compute_count: int
    model_count: int
    compute_only_count: int


def verify_pass1_development_snapshot(
    output_dir: str | Path, *, verify_sources: bool = False
) -> AssemblyResult:
    """Verify the content-addressed assembly without modifying any artifact."""

    root = Path(output_dir)
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("Development snapshot manifest/metadata is missing or invalid") from exc
    if manifest.get("schema") != ASSEMBLY_SCHEMA or metadata.get("schema") != ASSEMBLY_SCHEMA:
        raise ValueError("Development snapshot schema is invalid")
    unsigned = dict(manifest)
    recorded_manifest_hash = str(unsigned.pop("manifest_sha256", ""))
    actual_manifest_hash = sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recorded_manifest_hash != actual_manifest_hash:
        raise ValueError("Development snapshot manifest SHA-256 is invalid")
    files = manifest.get("files")
    if not isinstance(files, Mapping) or set(files) != set(ASSEMBLY_ARTIFACT_FILES):
        raise ValueError("Development snapshot artifact ledger is incomplete or has extras")
    resolved_root = root.resolve()
    for name, recorded in files.items():
        if Path(str(name)).name != str(name):
            raise ValueError(f"Development snapshot artifact must be a basename: {name}")
        path = root / str(name)
        if (
            not isinstance(recorded, Mapping)
            or path.is_symlink()
            or not path.is_file()
            or path.resolve().parent != resolved_root
            or _file_digest(path) != dict(recorded)
        ):
            raise ValueError(f"Development snapshot artifact changed: {name}")
    if verify_sources:
        sources = manifest.get("source_files", {})
        for label in ("unique_compute_manifest_csv", "fast_descriptor_csv"):
            recorded = sources.get(label, {})
            source = Path(str(recorded.get("path", "")))
            expected = {
                "sha256": recorded.get("sha256"),
                "size_bytes": recorded.get("size_bytes"),
            }
            if not source.is_file() or _file_digest(source) != expected:
                raise ValueError(f"Development snapshot source changed: {label}")
    counts = metadata.get("counts", {})
    strict_counts = metadata.get("strict_counts") is True
    validate_development_split_counts(
        {
            Split.EXPANSIONRX_TRAIN: int(counts.get("train", -1)),
            Split.EXPANSIONRX_VALIDATION: int(
                counts.get("public_validation", -1)
            ),
        },
        strict=strict_counts,
    )
    if strict_counts:
        _require_numpy()
        with np.load(root / "fast_descriptors.npz", allow_pickle=False) as archive:
            required = {"model_ids", "compute_ids", "split"}
            if not required.issubset(archive.files):
                raise ValueError("Development snapshot lacks official identity arrays")
            validate_official_development_ids(
                archive["model_ids"],
                archive["compute_ids"],
                archive["split"],
                strict=True,
            )
    return AssemblyResult(
        output_dir=root,
        manifest_sha256=actual_manifest_hash,
        compute_count=int(counts.get("compute", -1)),
        model_count=int(counts.get("model", -1)),
        compute_only_count=int(counts.get("compute_only", -1)),
    )


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("Pass1 assembly requires numpy; install the project runtime dependencies")


def _read_csv(path: Path, *, required: Iterable[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise ValueError(f"Required CSV is not a file: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(
            handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ","
        )
        fields = reader.fieldnames or []
        missing = sorted(set(required).difference(fields))
        if missing:
            raise ValueError(f"{path.name} lacks required columns: {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path.name} is empty")
    return rows


def _unique_rows(rows: Iterable[Mapping[str, str]], key: str, label: str) -> dict[str, Mapping[str, str]]:
    result: dict[str, Mapping[str, str]] = {}
    for row in rows:
        value = str(row.get(key, "")).strip()
        if not value:
            raise ValueError(f"{label} contains an empty {key}")
        if value in result:
            raise ValueError(f"{label} contains duplicate {key}: {value}")
        result[value] = row
    return result


def _source_ids(row: Mapping[str, str]) -> set[str]:
    return {
        item.strip()
        for item in str(row.get("source_record_ids", "")).replace(",", ";").split(";")
        if item.strip()
    }


def resolve_compute_entities(
    compute_rows: Iterable[Mapping[str, str]], model_rows: Iterable[Mapping[str, str]]
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Return ``compute_id -> model_id`` and the pure compute-only IDs.

    The EXR00004 duplicate is intentionally resolved by source-ID intersection
    rather than its raw-only primary ``Molecule Name``.
    """
    compute = tuple(compute_rows)
    model = tuple(model_rows)
    model_ids = {str(row["Molecule Name"]).strip() for row in model}
    mapping: dict[str, str] = {}
    compute_only: list[str] = []
    for row in compute:
        compute_id = str(row["IHM_ID"]).strip()
        primary = str(row.get("Molecule Name", "")).strip()
        candidates = _source_ids(row).intersection(model_ids)
        if primary in model_ids:
            candidates.add(primary)
        if compute_id == EXR00004_COMPUTE_ID:
            required = {"E-0001829", EXR00004_MODEL_RECORD_ID}
            if not required.issubset(_source_ids(row)) or candidates != {EXR00004_MODEL_RECORD_ID}:
                raise ValueError("EXR00004 must resolve only from E-0014119; E-0001829 is raw-only")
            mapping[compute_id] = EXR00004_MODEL_RECORD_ID
        elif not candidates:
            compute_only.append(compute_id)
        elif len(candidates) == 1:
            mapping[compute_id] = next(iter(candidates))
        else:
            raise ValueError(f"Compute ID {compute_id} resolves to multiple model records: {sorted(candidates)}")
    if len(set(mapping.values())) != len(mapping):
        duplicates = sorted(model_id for model_id, count in Counter(mapping.values()).items() if count > 1)
        raise ValueError(f"Multiple compute IDs resolve to one model record: {duplicates[:5]}")
    return mapping, tuple(compute_only)


def _run_item_root(pass1_run_root: Path, compute_id: str) -> Path:
    candidates = (
        pass1_run_root / compute_id,
        pass1_run_root / "pass_01" / compute_id,
        pass1_run_root / "runs" / "pass_01" / compute_id,
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise ValueError(f"Missing Pass1 run directory for {compute_id} under {pass1_run_root}")


def _load_vector(
    path: Path,
    key: str,
    expected_dimension: int,
    *,
    dtype: Any = None,
    binary: bool = False,
) -> np.ndarray:
    if not path.is_file():
        raise ValueError(f"Missing Pass1 feature artifact: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if key not in archive.files:
            raise ValueError(f"{path} lacks NPZ key {key!r}")
        values = np.asarray(archive[key])
    if values.shape != (expected_dimension,):
        raise ValueError(f"{path} has shape {values.shape}; expected {(expected_dimension,)}")
    if not np.isfinite(values.astype(float)).all():
        raise ValueError(f"{path} contains non-finite values")
    if binary and not np.isin(values, (0, 1, False, True)).all():
        raise ValueError(f"{path} is not a binary fingerprint")
    if dtype is None:
        dtype = np.float32
    return values.astype(dtype, copy=False)


def _load_qm_row(path: Path, compute_id: str, columns: Sequence[str]) -> np.ndarray:
    rows = _read_csv(path, required=("IHM_ID", "pass_index", *columns))
    if len(rows) != 1:
        raise ValueError(f"{path} must contain exactly one molecular row")
    row = rows[0]
    if str(row["IHM_ID"]).strip() != compute_id or str(row["pass_index"]).strip() != str(PASS1_INDEX):
        raise ValueError(f"QM row identity is not Pass1/{compute_id}: {path}")
    values: list[float] = []
    for column in columns:
        try:
            value = float(row[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"QM value {column!r} is not numeric for {compute_id}") from exc
        if not math.isfinite(value):
            raise ValueError(f"QM value {column!r} is non-finite for {compute_id}")
        values.append(value)
    return np.asarray(values, dtype=np.float64)


def _validate_pass1_item(item_root: Path, compute_id: str) -> None:
    """Require the existing quantum controller's complete and valid records."""

    state_path = item_root / "state" / "complete.done.json"
    validation_path = item_root / "derived" / "validation.json"
    try:
        state = json.loads(state_path.read_text(encoding="ascii"))
        validation = json.loads(validation_path.read_text(encoding="ascii"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Pass1 state/validation is missing for {compute_id}") from exc
    if state.get("complete") is not True or state.get("stage") != "complete":
        raise ValueError(f"Pass1 completion marker is not complete for {compute_id}")
    if validation.get("valid") is not True:
        raise ValueError(f"Pass1 validation is not valid for {compute_id}")


def _optional_numeric(value: str | None, *, label: str) -> float:
    if value is None or not str(value).strip():
        return math.nan
    try:
        numeric = float(value)
    except ValueError as exc:
        raise ValueError(f"{label} must be numeric or blank") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite or blank")
    return numeric


def _targets(row: Mapping[str, str]) -> tuple[float, float]:
    logd = _optional_numeric(row.get("LogD"), label="LogD")
    ksol_um = _optional_numeric(row.get("KSOL"), label="KSOL")
    if not math.isnan(ksol_um):
        if ksol_um <= 0:
            raise ValueError("ExpansionRx KSOL must be positive micromolar or blank")
        ksol_um = math.log10(ksol_um)
    return logd, ksol_um


def normalize_expansionrx_targets(row: Mapping[str, str]) -> tuple[float, float]:
    """Return ``(LogD, KSOL_log10_uM)``; blank source endpoints stay NaN."""
    return _targets(row)


def validate_development_source_paths(*paths: str | Path) -> None:
    """Refuse an accidentally supplied in-house path before any file is read."""
    for path in paths:
        normalized = str(path).lower().replace("_", "-")
        if "in-house" in normalized or "inhouse" in normalized:
            raise ValueError("Development assembly does not accept in-house files or labels")


def _file_digest(path: Path) -> dict[str, Any]:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validate_fast_rows(rows: list[dict[str, str]], *, strict_counts: bool) -> tuple[dict[str, Mapping[str, str]], tuple[str, ...]]:
    by_id = _unique_rows(rows, "Molecule Name", "fast descriptor CSV")
    if set(by_id).intersection(RAW_ONLY_RECORD_IDS):
        raise ValueError("Fast descriptor CSV must not include raw-only records")
    roles = Counter(str(row["model_split"]).strip() for row in rows)
    invalid = set(roles).difference({Split.EXPANSIONRX_TRAIN.value, Split.EXPANSIONRX_VALIDATION.value})
    if invalid:
        raise ValueError(f"Fast descriptor CSV has non-development split values: {sorted(invalid)}")
    validate_development_split_counts(
        {Split.EXPANSIONRX_TRAIN: roles[Split.EXPANSIONRX_TRAIN.value], Split.EXPANSIONRX_VALIDATION: roles[Split.EXPANSIONRX_VALIDATION.value]},
        strict=strict_counts,
    )
    fields = tuple(rows[0].keys())
    features = tuple(column for column in fields if column.startswith(FAST_FEATURE_PREFIXES))
    if not features:
        raise ValueError("Fast descriptor CSV has no rdkit__/recon6__ feature columns")
    return by_id, features


def assemble_pass1_development_snapshot(
    unique_compute_manifest_csv: str | Path,
    fast_descriptor_csv: str | Path,
    pass1_run_root: str | Path,
    output_dir: str | Path,
    *,
    strict_counts: bool = True,
    qm_columns: Sequence[str] = STABLE_QM_COLUMNS,
) -> AssemblyResult:
    """Atomically build a new 7,608-entity Pass1 development snapshot.

    ``strict_counts=False`` exists only for small, synthetic fixtures.  It
    retains all identity, scale, Pass1, NPZ-shape, and no-overwrite checks.
    """
    compute_path = Path(unique_compute_manifest_csv)
    fast_path = Path(fast_descriptor_csv)
    run_root = Path(pass1_run_root)
    destination = Path(output_dir)
    validate_development_source_paths(compute_path, fast_path, run_root)
    _require_numpy()
    if destination.exists():
        raise FileExistsError(f"Assembly output must be new and does not overwrite: {destination}")
    if not run_root.is_dir():
        raise ValueError(f"Pass1 run root is not a directory: {run_root}")
    if not qm_columns or len(set(qm_columns)) != len(qm_columns):
        raise ValueError("QM columns must be a non-empty, unique stable-column sequence")

    compute_rows = _read_csv(
        compute_path, required=("Molecule Name", "source_record_ids")
    )
    for position, row in enumerate(compute_rows):
        compute_id = str(row.get("compute_id", row.get("IHM_ID", ""))).strip()
        if not compute_id:
            raise ValueError(
                f"Unique compute manifest row {position} lacks compute_id/IHM_ID"
            )
        row["IHM_ID"] = compute_id
    fast_rows = _read_csv(fast_path, required=("Molecule Name", "model_split", "LogD", "KSOL"))
    compute_by_id = _unique_rows(compute_rows, "IHM_ID", "unique compute manifest")
    fast_by_id, fast_features = _validate_fast_rows(fast_rows, strict_counts=strict_counts)
    validate_compute_to_model_bridge(compute_rows, fast_rows, strict_counts=strict_counts)
    entity_map, compute_only = resolve_compute_entities(compute_rows, fast_rows)
    if set(entity_map.values()) != set(fast_by_id):
        missing = sorted(set(fast_by_id).difference(entity_map.values()))
        extra = sorted(set(entity_map.values()).difference(fast_by_id))
        raise ValueError(f"Compute/model entity bridge is incomplete: missing={missing[:5]}, extra={extra[:5]}")
    if strict_counts and (
        len(compute_rows) != COMPUTE_MOLECULE_COUNT
        or len(entity_map) != MODEL_MOLECULE_COUNT
        or len(compute_only) != COMPUTE_ONLY_MOLECULE_COUNT
    ):
        raise ValueError(
            "Locked assembly counts must be "
            f"compute={COMPUTE_MOLECULE_COUNT}, model={MODEL_MOLECULE_COUNT}, compute-only={COMPUTE_ONLY_MOLECULE_COUNT}"
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        ordered_model_ids = tuple(row["Molecule Name"].strip() for row in fast_rows)
        inverse_map = {model_id: compute_id for compute_id, model_id in entity_map.items()}
        ordered_compute_ids = tuple(inverse_map[model_id] for model_id in ordered_model_ids)
        e3fp_rows: list[np.ndarray] = []
        soap_rows: list[np.ndarray] = []
        qm_by_compute: dict[str, np.ndarray] = {}

        # Validate every compute entity's Pass1 artifacts before dropping the
        # nine entities that deliberately have no model record.
        for compute_id in compute_by_id:
            item_root = _run_item_root(run_root, compute_id)
            _validate_pass1_item(item_root, compute_id)
            e3fp = _load_vector(
                item_root / "fingerprints" / "e3fp_1024.npz",
                "vector",
                1024,
                dtype=np.uint8,
                binary=True,
            )
            soap = _load_vector(item_root / "fingerprints" / "soap_global.npz", "vector", SOAP_DIMENSION)
            qm = _load_qm_row(item_root / "derived" / "molecular_properties.tsv", compute_id, qm_columns)
            if compute_id in entity_map:
                e3fp_rows.append(e3fp)
                soap_rows.append(soap)
                qm_by_compute[compute_id] = qm

        if len(e3fp_rows) != len(ordered_model_ids) or len(soap_rows) != len(ordered_model_ids):
            raise RuntimeError("Pass1 feature matrices do not contain one row per model entity")
        # e3fp_rows follows compute manifest order, which need not be fast CSV order.
        e3fp_by_compute = {compute_id: row for compute_id, row in zip(entity_map, e3fp_rows)}
        soap_by_compute = {compute_id: row for compute_id, row in zip(entity_map, soap_rows)}
        e3fp_matrix = np.stack([e3fp_by_compute[compute_id] for compute_id in ordered_compute_ids])
        soap_matrix = np.stack([soap_by_compute[compute_id] for compute_id in ordered_compute_ids])
        qm_matrix = np.stack([qm_by_compute[compute_id] for compute_id in ordered_compute_ids])

        fast_matrix = np.asarray(
            [[_optional_numeric(row.get(column), label=column) for column in fast_features] for row in fast_rows],
            dtype=np.float32,
        )
        target_matrix = np.asarray([_targets(row) for row in fast_rows], dtype=np.float32)
        split = np.asarray([row["model_split"].strip() for row in fast_rows], dtype="U17")
        model_ids = np.asarray(ordered_model_ids, dtype="U")
        compute_ids = np.asarray(ordered_compute_ids, dtype="U")
        validate_official_development_ids(
            model_ids,
            compute_ids,
            split,
            strict=strict_counts,
        )

        np.savez_compressed(temporary / "fast_descriptors.npz", matrix=fast_matrix, feature_names=np.asarray(fast_features, dtype="U"), model_ids=model_ids, compute_ids=compute_ids, split=split)
        np.savez_compressed(temporary / "e3fp_1024.npz", matrix=e3fp_matrix, model_ids=model_ids, compute_ids=compute_ids, split=split)
        np.savez_compressed(temporary / "soap_global.npz", matrix=soap_matrix, model_ids=model_ids, compute_ids=compute_ids, split=split)
        np.savez_compressed(temporary / "qm_stable.npz", matrix=qm_matrix, feature_names=np.asarray(qm_columns, dtype="U"), model_ids=model_ids, compute_ids=compute_ids, split=split)
        np.savez_compressed(temporary / "targets.npz", matrix=target_matrix, target_names=np.asarray(("LogD", "KSOL_log10_uM"), dtype="U"), model_ids=model_ids, compute_ids=compute_ids, split=split)
        development_table = temporary / "development_table.csv"
        with development_table.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=(
                    "Molecule Name",
                    "compute_id",
                    "SMILES",
                    "model_split",
                    "LogD",
                    "KSOL_log10_uM",
                ),
                lineterminator="\n",
            )
            writer.writeheader()
            for model_id, compute_id, row, targets in zip(
                ordered_model_ids, ordered_compute_ids, fast_rows, target_matrix, strict=True
            ):
                writer.writerow(
                    {
                        "Molecule Name": model_id,
                        "compute_id": compute_id,
                        "SMILES": row.get("SMILES", row.get("canonical_isomeric_smiles", "")),
                        "model_split": row["model_split"].strip(),
                        "LogD": "" if np.isnan(targets[0]) else repr(float(targets[0])),
                        "KSOL_log10_uM": ""
                        if np.isnan(targets[1])
                        else repr(float(targets[1])),
                    }
                )
        metadata = {
            "schema": ASSEMBLY_SCHEMA,
            "pass_index": PASS1_INDEX,
            "strict_counts": strict_counts,
            "counts": {
                "compute": len(compute_rows), "model": len(ordered_model_ids), "compute_only": len(compute_only),
                "train": int((split == Split.EXPANSIONRX_TRAIN.value).sum()),
                "public_validation": int((split == Split.EXPANSIONRX_VALIDATION.value).sum()),
            },
            "target_contract": {"LogD": "identity", "KSOL_log10_uM": "log10(ExpansionRx KSOL micromolar); blank source remains NaN"},
            "official_id_contract": {
                "train_model_ids_sha256": OFFICIAL_TRAIN_MODEL_IDS_SHA256,
                "public_validation_model_ids_sha256": OFFICIAL_VALIDATION_MODEL_IDS_SHA256,
                "model_compute_bridge_sha256": OFFICIAL_MODEL_COMPUTE_BRIDGE_SHA256,
            },
            "feature_contract": {"e3fp_dimension": 1024, "soap_dimension": SOAP_DIMENSION, "qm_columns": list(qm_columns), "fast_feature_columns": list(fast_features)},
            "compute_only_ids": list(compute_only),
        }
        _write_json(temporary / "metadata.json", metadata)
        files = {path.name: _file_digest(path) for path in sorted(temporary.iterdir()) if path.is_file()}
        manifest: dict[str, Any] = {
            "schema": ASSEMBLY_SCHEMA,
            "source_files": {
                "unique_compute_manifest_csv": {
                    "path": str(compute_path.resolve()),
                    **_file_digest(compute_path),
                },
                "fast_descriptor_csv": {
                    "path": str(fast_path.resolve()),
                    **_file_digest(fast_path),
                },
                "pass1_run_root": {"path": str(run_root.resolve())},
            },
            "files": files,
            "metadata_file": "metadata.json",
        }
        unsigned = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["manifest_sha256"] = sha256(unsigned).hexdigest()
        _write_json(temporary / "manifest.json", manifest)
        if destination.exists():
            raise FileExistsError(f"Assembly output appeared during build: {destination}")
        os.rename(temporary, destination)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return AssemblyResult(
        output_dir=destination,
        manifest_sha256=manifest["manifest_sha256"],
        compute_count=len(compute_rows),
        model_count=len(entity_map),
        compute_only_count=len(compute_only),
    )


# Concise alias for future CLI wiring.
assemble_development_pass1 = assemble_pass1_development_snapshot
