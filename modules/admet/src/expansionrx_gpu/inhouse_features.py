"""Write-once, feature-only snapshots for the 69-molecule in-house cohort.

The public builder has no outcome-table argument.  It consumes two explicitly
safe fast-feature sources plus existing Pass1 structure, E3FP, and QM
artifacts.  SOAP and the auxiliary Morgan fingerprint are always recomputed
from each Pass1 ``optimized.sdf``; a precomputed SOAP source is intentionally
not accepted.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from .assembly import STABLE_QM_COLUMNS
from .data_contract import (
    INHOUSE_TEST_COUNT,
    PASS1_INDEX,
    SOAP_DIMENSION,
    SOAP_SPECIES,
    validate_soap_contract,
)

INHOUSE_FEATURE_SCHEMA = "expansionrx_gpu.inhouse_feature_snapshot.v1"
REQUIRED_ANCHOR_ID = "IHM0001917"
IHM_ID_PATTERN = re.compile(r"IHM[0-9]{7}")
LOCKED_INHOUSE_IDS_SHA256 = (
    "0acce047c019f147aded2f34c80a023293bd680f42492adf0d08a3e47268a678"
)

REAL_FEATURE_FAMILIES = ("RDKit", "RECON6", "E3FP", "SOAP", "QM")
AUXILIARY_FEATURE = "Morgan"
SAFE_FAST_FAMILIES = ("rdkit", "recon6")

E3FP_DIMENSION = 1_024
MORGAN_DIMENSION = 2_048
MORGAN_RADIUS = 2

SOAP_R_CUT = 5.0
SOAP_N_MAX = 4
SOAP_L_MAX = 3
SOAP_SIGMA = 0.5
SOAP_AVERAGE = "outer"
SOAP_DERIVATION = "direct_dscribe_recomputation_from_pass1_optimized_sdf"
SOAP_PARAMETER_REFERENCE = "subdata_cheap_fingerprints.py"
SOAP_PARAMETER_REFERENCE_SHA256 = (
    "66ff03945b9b60830d5ef64a671125edabd2ddf70c91787e5183fb9284dccaca"
)

OUTPUT_FILES = (
    "fast_descriptors.npz",
    "e3fp_1024.npz",
    "soap_global.npz",
    "qm_stable.npz",
    "morgan_2048.npz",
    "metadata.json",
)

_FORBIDDEN_FIELD_PATTERN = re.compile(
    r"(?:^|[^a-z0-9])"
    r"(?:target|targets|label|labels|logd|ksol|endpoint|endpoints|"
    r"prediction|predictions|outcome|outcomes)"
    r"(?:$|[^a-z0-9])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SafeFeatureSource:
    """An explicitly feature-only, IHM-keyed RDKit or RECON6 source."""

    path: str | Path
    algorithm: str
    version: str


@dataclass(frozen=True)
class InhouseFeatureSnapshot:
    output_dir: Path
    manifest_sha256: str
    molecule_count: int


@dataclass(frozen=True)
class _FeatureMatrix:
    matrix: np.ndarray
    feature_names: tuple[str, ...]


@dataclass(frozen=True)
class _StructureFeatures:
    soap: np.ndarray
    morgan: np.ndarray
    dscribe_version: str
    ase_version: str
    rdkit_version: str
    geometry_method: str


def _contains_forbidden_field(value: object) -> bool:
    return bool(_FORBIDDEN_FIELD_PATTERN.search(str(value).lower()))


def _assert_feature_only_names(values: Iterable[object], *, context: str) -> None:
    forbidden = [str(value) for value in values if _contains_forbidden_field(value)]
    if forbidden:
        raise ValueError(
            f"{context} contains outcome-like fields, which are forbidden in a "
            f"feature-only snapshot: {forbidden[:5]}"
        )


def _assert_safe_path(path: str | Path, *, context: str) -> Path:
    candidate = Path(path)
    _assert_feature_only_names(candidate.parts, context=context)
    return candidate


def _reject_symlink_components(
    path: Path, *, context: str, stop: Path | None = None
) -> None:
    """Reject a symlink at the target or at any component up to ``stop``."""

    current = path
    boundary = stop.resolve() if stop is not None else None
    while True:
        if current.is_symlink():
            raise ValueError(f"{context} contains a symlink component: {current}")
        if boundary is not None and current.resolve(strict=False) == boundary:
            break
        parent = current.parent
        if parent == current:
            break
        current = parent


def _strict_existing_directory(value: str | Path, *, context: str) -> Path:
    path = _assert_safe_path(value, context=context)
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"{context} is missing or is a symlink: {path}")
    _reject_symlink_components(path, context=context)
    return path.resolve()


def _strict_existing_file(
    value: str | Path, *, context: str, root: Path | None = None
) -> Path:
    path = _assert_safe_path(value, context=context)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{context} is missing or is a symlink: {path}")
    _reject_symlink_components(path, context=context, stop=root)
    resolved = path.resolve()
    if root is not None and not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"{context} escapes its expected root: {path}")
    return resolved


def _strict_output_directory(value: str | Path, *, context: str) -> Path:
    path = _assert_safe_path(value, context=context)
    if path.name in {"", ".", ".."} or path.is_symlink():
        raise ValueError(f"{context} must not be a symlink or broad path: {path}")
    if path.exists():
        _reject_symlink_components(path, context=context)
        return path.resolve()
    _reject_symlink_components(path.parent, context=f"{context} parent")
    return path.parent.resolve() / path.name


def _assert_feature_only_tree(value: Any, *, context: str = "manifest") -> None:
    if isinstance(value, Mapping):
        _assert_feature_only_names(value.keys(), context=context)
        for key, item in value.items():
            _assert_feature_only_tree(item, context=f"{context}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_feature_only_tree(item, context=f"{context}[{index}]")
    elif isinstance(value, str):
        _assert_feature_only_names((value,), context=context)


def _canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")


def _file_digest(path: Path) -> dict[str, Any]:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "size_bytes": path.stat().st_size}


def _source_record(
    path: Path, *, kind: str, family: str | None = None, ihm_id: str | None = None
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "kind": kind,
        "path": str(path),
        **_file_digest(path),
    }
    if family is not None:
        record["family"] = family
    if ihm_id is not None:
        record["IHM_ID"] = ihm_id
    return record


def validate_inhouse_ids(ihm_ids: Iterable[str]) -> tuple[str, ...]:
    """Validate and canonically order the locked 69-entity IHM identity set."""

    observed = tuple(str(value).strip() for value in ihm_ids)
    if len(observed) != INHOUSE_TEST_COUNT:
        raise ValueError(
            f"In-house feature input must contain exactly {INHOUSE_TEST_COUNT} IHM IDs"
        )
    invalid = [value for value in observed if not IHM_ID_PATTERN.fullmatch(value)]
    if invalid:
        raise ValueError(f"Invalid IHM IDs: {invalid[:5]}")
    if len(set(observed)) != len(observed):
        raise ValueError("In-house IHM IDs must be unique")
    if REQUIRED_ANCHOR_ID not in observed:
        raise ValueError(f"Required anchor {REQUIRED_ANCHOR_ID} is absent")
    ordered = tuple(sorted(observed))
    observed_sha256 = sha256(
        "".join(f"{value}\n" for value in ordered).encode("ascii")
    ).hexdigest()
    if observed_sha256 != LOCKED_INHOUSE_IDS_SHA256:
        raise ValueError(
            "In-house IHM IDs do not match the locked 69-molecule identity set"
        )
    return ordered


def validate_recomputed_soap(
    vector: np.ndarray,
    *,
    species: Sequence[str],
    dimension: int,
    derivation: str,
) -> np.ndarray:
    """Validate direct nine-element SOAP provenance and values.

    Numeric zeros are chemically legitimate when a species channel is absent.
    The anti-padding rule is therefore enforced by provenance: callers cannot
    supply SOAP, and only a direct DScribe recomputation is accepted.
    """

    validate_soap_contract(species, dimension)
    if derivation != SOAP_DERIVATION:
        raise ValueError(
            "SOAP must be directly recomputed from optimized.sdf; reuse or "
            "zero-padding of a 2,112-wide descriptor is prohibited"
        )
    values = np.asarray(vector)
    if values.shape != (SOAP_DIMENSION,):
        raise ValueError(
            f"Recomputed SOAP must have shape ({SOAP_DIMENSION},); "
            f"2,112-wide SOAP and padded variants are rejected (got {values.shape})"
        )
    if not np.isfinite(values.astype(float)).all():
        raise ValueError("Recomputed SOAP contains non-finite values")
    return values.astype(np.float32, copy=False)


def _validate_source_descriptor(source: SafeFeatureSource, *, family: str) -> Path:
    if family not in SAFE_FAST_FAMILIES:
        raise ValueError(
            "Only feature-only RDKit and RECON6 sources are accepted; SOAP is "
            "always recomputed and cannot be supplied"
        )
    path = _assert_safe_path(source.path, context=f"{family} source path")
    if not str(source.algorithm).strip() or not str(source.version).strip():
        raise ValueError(f"{family} source must record algorithm and version")
    return _strict_existing_file(path, context=f"{family} feature source")


def _align_source_rows(
    matrix: np.ndarray,
    source_ids: Sequence[object],
    ordered_ids: Sequence[str],
    *,
    family: str,
) -> np.ndarray:
    ids = tuple(str(value).strip() for value in source_ids)
    if len(ids) != INHOUSE_TEST_COUNT or len(set(ids)) != len(ids):
        raise ValueError(
            f"{family} source must contain exactly {INHOUSE_TEST_COUNT} unique IHM IDs"
        )
    if any(not IHM_ID_PATTERN.fullmatch(value) for value in ids):
        raise ValueError(f"{family} source contains an invalid IHM ID")
    if set(ids) != set(ordered_ids):
        missing = sorted(set(ordered_ids).difference(ids))
        extra = sorted(set(ids).difference(ordered_ids))
        raise ValueError(
            f"{family} IHM alignment differs: missing={missing[:5]}, extra={extra[:5]}"
        )
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] != len(ids) or values.shape[1] < 1:
        raise ValueError(
            f"{family} source matrix is not a non-empty row-aligned matrix"
        )
    numeric = values.astype(float)
    if np.isinf(numeric).any():
        raise ValueError(f"{family} source contains infinite values")
    positions = {value: index for index, value in enumerate(ids)}
    return numeric[[positions[value] for value in ordered_ids]]


def load_safe_feature_source(
    source: SafeFeatureSource,
    *,
    family: str,
    ihm_ids: Iterable[str],
) -> _FeatureMatrix:
    """Read one explicitly safe RDKit/RECON6 matrix after header/key checks."""

    family_name = str(family).lower()
    ordered_ids = validate_inhouse_ids(ihm_ids)
    path = _validate_source_descriptor(source, family=family_name)
    prefix = f"{family_name}__"
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            _assert_feature_only_names(archive.files, context=f"{family_name} NPZ keys")
            required = {"matrix", "IHM_ID", "feature_names"}
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(
                    f"{family_name} NPZ lacks required keys: {sorted(missing)}"
                )
            matrix = np.asarray(archive["matrix"])
            source_ids = np.asarray(archive["IHM_ID"])
            names = tuple(str(value) for value in np.asarray(archive["feature_names"]))
    elif path.suffix.lower() in {".csv", ".tsv"}:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(
                handle, delimiter="\t" if path.suffix.lower() == ".tsv" else ","
            )
            fields = tuple(reader.fieldnames or ())
            _assert_feature_only_names(fields, context=f"{family_name} table header")
            if "IHM_ID" not in fields:
                raise ValueError(f"{family_name} table lacks IHM_ID")
            names = tuple(value for value in fields if value != "IHM_ID")
            if not names:
                raise ValueError(f"{family_name} table has no feature columns")
            rows = list(reader)
        source_ids = np.asarray([row["IHM_ID"] for row in rows], dtype="U")
        parsed: list[list[float]] = []
        for row in rows:
            values: list[float] = []
            for name in names:
                raw = str(row[name]).strip()
                try:
                    values.append(float(raw) if raw else math.nan)
                except ValueError as exc:
                    raise ValueError(
                        f"{family_name} feature {name!r} is not numeric"
                    ) from exc
            parsed.append(values)
        matrix = np.asarray(parsed, dtype=float)
    else:
        raise ValueError(f"{family_name} source must be NPZ, CSV, or TSV")
    if len(names) != np.asarray(matrix).shape[1] or len(set(names)) != len(names):
        raise ValueError(
            f"{family_name} feature names are not unique and width-aligned"
        )
    _assert_feature_only_names(names, context=f"{family_name} feature names")
    if any(not name.startswith(prefix) for name in names):
        raise ValueError(f"{family_name} feature names must all start with {prefix!r}")
    aligned = _align_source_rows(matrix, source_ids, ordered_ids, family=family_name)
    return _FeatureMatrix(aligned, names)


def _item_root(run_root: Path, ihm_id: str) -> Path:
    candidates = (
        run_root / ihm_id,
        run_root / "pass_01" / ihm_id,
        run_root / "runs" / "pass_01" / ihm_id,
    )
    matches = []
    for candidate in candidates:
        if candidate.is_symlink():
            raise ValueError(f"Pass1 item root contains a symlink: {candidate}")
        if candidate.is_dir():
            _reject_symlink_components(
                candidate, stop=run_root, context="Pass1 item root"
            )
            resolved = candidate.resolve()
            if not resolved.is_relative_to(run_root.resolve()):
                raise ValueError(f"Pass1 item root escapes run root: {candidate}")
            matches.append(resolved)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one Pass1 directory for {ihm_id} under {run_root}, "
            f"found {len(matches)}"
        )
    return matches[0]


def _required_item_file(item_root: Path, relative_paths: Sequence[str]) -> Path:
    matches = [
        item_root / relative_path
        for relative_path in relative_paths
        if (item_root / relative_path).is_file()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected one of {tuple(relative_paths)} under {item_root}, "
            f"found {len(matches)}"
        )
    return _strict_existing_file(
        matches[0], context="Pass1 feature source path", root=item_root
    )


def _load_e3fp(item_root: Path, ihm_id: str) -> tuple[np.ndarray, Path, Path, str, str]:
    feature_path = _required_item_file(
        item_root,
        ("derived/e3fp_1024.npz", "fingerprints/e3fp_1024.npz"),
    )
    metadata_path = _required_item_file(
        item_root,
        ("derived/fingerprint_metadata.json", "fingerprints/fingerprint_metadata.json"),
    )
    with np.load(feature_path, allow_pickle=False) as archive:
        _assert_feature_only_names(archive.files, context="E3FP NPZ keys")
        if "vector" not in archive.files:
            raise ValueError(f"E3FP archive lacks 'vector': {feature_path}")
        vector = np.asarray(archive["vector"])
    if vector.shape != (E3FP_DIMENSION,):
        raise ValueError(f"E3FP must have shape ({E3FP_DIMENSION},) for {ihm_id}")
    if not np.isin(vector, (0, 1, False, True)).all():
        raise ValueError(f"E3FP is not binary for {ihm_id}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="ascii"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"E3FP metadata is invalid for {ihm_id}") from exc
    e3fp = metadata.get("e3fp", {})
    if (
        metadata.get("pass_index") != PASS1_INDEX
        or int(e3fp.get("bits", -1)) != E3FP_DIMENSION
    ):
        raise ValueError(f"E3FP metadata is not Pass1/1,024-bit for {ihm_id}")
    e3fp_name = str(metadata.get("e3fp_molecule_name", ""))
    if not e3fp_name.startswith(f"{ihm_id}_pass01-"):
        raise ValueError(f"E3FP metadata identity mismatch for {ihm_id}")
    e3fp_version = str(e3fp.get("version", "")).strip()
    rdkit_version = str(metadata.get("rdkit_version", "")).strip()
    if not e3fp_version or not rdkit_version:
        raise ValueError(f"E3FP metadata lacks algorithm versions for {ihm_id}")
    return (
        vector.astype(np.uint8, copy=False),
        feature_path,
        metadata_path,
        e3fp_version,
        rdkit_version,
    )


def _load_qm(
    item_root: Path, ihm_id: str, columns: Sequence[str]
) -> tuple[np.ndarray, Path, str]:
    path = _required_item_file(item_root, ("derived/molecular_properties.tsv",))
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = tuple(reader.fieldnames or ())
        _assert_feature_only_names(fields, context=f"QM header for {ihm_id}")
        required = {"IHM_ID", "pass_index", "method", *columns}
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"QM source for {ihm_id} lacks columns: {sorted(missing)}")
        rows = list(reader)
    if len(rows) != 1:
        raise ValueError(f"QM source for {ihm_id} must contain exactly one row")
    row = rows[0]
    if str(row["IHM_ID"]).strip() != ihm_id or str(row["pass_index"]).strip() != str(
        PASS1_INDEX
    ):
        raise ValueError(f"QM identity is not Pass1/{ihm_id}")
    values: list[float] = []
    for column in columns:
        try:
            value = float(row[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"QM feature {column!r} is not numeric for {ihm_id}"
            ) from exc
        if not math.isfinite(value):
            raise ValueError(f"QM feature {column!r} is non-finite for {ihm_id}")
        values.append(value)
    method = str(row["method"]).strip()
    if not method:
        raise ValueError(f"QM method is absent for {ihm_id}")
    return np.asarray(values, dtype=np.float64), path, method


def _compute_structure_features(sdf_path: Path, ihm_id: str) -> _StructureFeatures:
    try:
        from ase import Atoms
        from dscribe.descriptors import SOAP
        from rdkit import Chem, DataStructs, rdBase
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError as exc:
        raise RuntimeError(
            "In-house SOAP/Morgan recomputation requires ASE, DScribe, and RDKit"
        ) from exc

    molecules = [
        molecule
        for molecule in Chem.SDMolSupplier(str(sdf_path), removeHs=False)
        if molecule is not None
    ]
    if len(molecules) != 1 or molecules[0].GetNumConformers() != 1:
        raise ValueError(f"Expected one readable conformer in {sdf_path}")
    molecule = molecules[0]
    if not molecule.HasProp("IHM_ID") or molecule.GetProp("IHM_ID") != ihm_id:
        raise ValueError(f"SDF identity mismatch for {ihm_id}")
    if (
        not molecule.HasProp("selected_diverse_rank")
        or int(molecule.GetProp("selected_diverse_rank")) != PASS1_INDEX
    ):
        raise ValueError(f"SDF is not the selected Pass1 conformer for {ihm_id}")

    symbols = [atom.GetSymbol() for atom in molecule.GetAtoms()]
    unknown = sorted(set(symbols).difference(SOAP_SPECIES))
    if unknown:
        raise ValueError(f"SOAP species do not cover {ihm_id}: {unknown}")
    conformer = molecule.GetConformer()
    positions = np.asarray(
        [
            list(conformer.GetAtomPosition(index))
            for index in range(molecule.GetNumAtoms())
        ],
        dtype=float,
    )
    atoms = Atoms(symbols=symbols, positions=positions, pbc=False)
    descriptor = SOAP(
        species=list(SOAP_SPECIES),
        periodic=False,
        r_cut=SOAP_R_CUT,
        n_max=SOAP_N_MAX,
        l_max=SOAP_L_MAX,
        sigma=SOAP_SIGMA,
        average=SOAP_AVERAGE,
        sparse=False,
    )
    soap = validate_recomputed_soap(
        np.asarray(descriptor.create(atoms), dtype=np.float32),
        species=SOAP_SPECIES,
        dimension=SOAP_DIMENSION,
        derivation=SOAP_DERIVATION,
    )

    molecule_2d = Chem.RemoveHs(molecule)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_DIMENSION
    )
    fingerprint = generator.GetFingerprint(molecule_2d)
    morgan = np.zeros(MORGAN_DIMENSION, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, morgan)
    if morgan.shape != (MORGAN_DIMENSION,) or not np.isin(morgan, (0, 1)).all():
        raise RuntimeError(f"Unexpected Morgan fingerprint for {ihm_id}")

    geometry_method = (
        molecule.GetProp("geometry_method")
        if molecule.HasProp("geometry_method")
        else "unspecified"
    )
    return _StructureFeatures(
        soap=soap,
        morgan=morgan,
        dscribe_version=version("dscribe"),
        ase_version=version("ase"),
        rdkit_version=rdBase.rdkitVersion,
        geometry_method=geometry_method,
    )


def _single_value(values: Iterable[str], *, label: str) -> str:
    unique = sorted({str(value).strip() for value in values if str(value).strip()})
    if len(unique) != 1:
        raise ValueError(
            f"{label} must be consistent across all 69 molecules: {unique}"
        )
    return unique[0]


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="ascii",
    )


def build_inhouse_feature_snapshot(
    ihm_ids: Iterable[str],
    pass1_run_root: str | Path,
    feature_sources: Mapping[str, SafeFeatureSource],
    output_dir: str | Path,
    *,
    qm_columns: Sequence[str] = STABLE_QM_COLUMNS,
    qm_algorithm_version: str,
) -> InhouseFeatureSnapshot:
    """Atomically build the locked 69-row feature snapshot.

    ``feature_sources`` must contain exactly ``rdkit`` and ``recon6``.  E3FP
    and QM are read from each Pass1 item.  SOAP and Morgan are recomputed from
    ``optimized.sdf`` and therefore cannot be replaced by input descriptors.
    """

    ordered_ids = validate_inhouse_ids(ihm_ids)
    run_root = _strict_existing_directory(pass1_run_root, context="Pass1 run root")
    destination = _strict_output_directory(output_dir, context="snapshot output path")
    if destination.exists():
        raise FileExistsError(
            f"In-house feature snapshot is write-once and already exists: {destination}"
        )
    if set(feature_sources) != set(SAFE_FAST_FAMILIES):
        raise ValueError(
            "feature_sources must contain exactly rdkit and recon6; precomputed "
            "SOAP is forbidden because nine-element SOAP must be recomputed"
        )
    if not qm_columns or len(set(qm_columns)) != len(qm_columns):
        raise ValueError("QM columns must be a non-empty unique sequence")
    _assert_feature_only_names(qm_columns, context="QM feature columns")
    if not str(qm_algorithm_version).strip():
        raise ValueError("QM algorithm version must be recorded")

    rdkit = load_safe_feature_source(
        feature_sources["rdkit"], family="rdkit", ihm_ids=ordered_ids
    )
    recon6 = load_safe_feature_source(
        feature_sources["recon6"], family="recon6", ihm_ids=ordered_ids
    )
    fast_names = (*rdkit.feature_names, *recon6.feature_names)
    if len(set(fast_names)) != len(fast_names):
        raise ValueError("RDKit and RECON6 feature names collide")
    fast_matrix = np.concatenate((rdkit.matrix, recon6.matrix), axis=1)

    e3fp_rows: list[np.ndarray] = []
    soap_rows: list[np.ndarray] = []
    qm_rows: list[np.ndarray] = []
    morgan_rows: list[np.ndarray] = []
    e3fp_versions: list[str] = []
    e3fp_rdkit_versions: list[str] = []
    dscribe_versions: list[str] = []
    ase_versions: list[str] = []
    morgan_rdkit_versions: list[str] = []
    geometry_methods: list[str] = []
    qm_methods: list[str] = []
    source_files: list[dict[str, Any]] = []

    for family in SAFE_FAST_FAMILIES:
        source = feature_sources[family]
        source_path = _validate_source_descriptor(source, family=family)
        source_files.append(
            _source_record(source_path, kind="safe_feature_source", family=family)
        )

    for ihm_id in ordered_ids:
        item_root = _item_root(run_root, ihm_id)
        sdf_path = _required_item_file(item_root, ("xtb/optimized.sdf",))
        structure = _compute_structure_features(sdf_path, ihm_id)
        soap = validate_recomputed_soap(
            structure.soap,
            species=SOAP_SPECIES,
            dimension=SOAP_DIMENSION,
            derivation=SOAP_DERIVATION,
        )
        if (
            structure.morgan.shape != (MORGAN_DIMENSION,)
            or not np.isin(structure.morgan, (0, 1, False, True)).all()
        ):
            raise ValueError(f"Morgan must be binary and 2,048-wide for {ihm_id}")
        e3fp, e3fp_path, e3fp_metadata_path, e3fp_version, e3fp_rdkit = _load_e3fp(
            item_root, ihm_id
        )
        qm, qm_path, qm_method = _load_qm(item_root, ihm_id, qm_columns)

        e3fp_rows.append(e3fp)
        soap_rows.append(soap)
        qm_rows.append(qm)
        morgan_rows.append(structure.morgan.astype(np.uint8, copy=False))
        e3fp_versions.append(e3fp_version)
        e3fp_rdkit_versions.append(e3fp_rdkit)
        dscribe_versions.append(structure.dscribe_version)
        ase_versions.append(structure.ase_version)
        morgan_rdkit_versions.append(structure.rdkit_version)
        geometry_methods.append(structure.geometry_method)
        qm_methods.append(qm_method)

        source_files.extend(
            (
                _source_record(sdf_path, kind="optimized_sdf", ihm_id=ihm_id),
                _source_record(e3fp_path, kind="e3fp", family="e3fp", ihm_id=ihm_id),
                _source_record(
                    e3fp_metadata_path,
                    kind="e3fp_metadata",
                    family="e3fp",
                    ihm_id=ihm_id,
                ),
                _source_record(qm_path, kind="qm", family="qm", ihm_id=ihm_id),
            )
        )

    e3fp_matrix = np.stack(e3fp_rows)
    soap_matrix = np.stack(soap_rows)
    qm_matrix = np.stack(qm_rows)
    morgan_matrix = np.stack(morgan_rows)
    if soap_matrix.shape != (INHOUSE_TEST_COUNT, SOAP_DIMENSION):
        raise RuntimeError("SOAP assembly is not exactly 69 x 2,664")
    if e3fp_matrix.shape != (INHOUSE_TEST_COUNT, E3FP_DIMENSION):
        raise RuntimeError("E3FP assembly is not exactly 69 x 1,024")
    if qm_matrix.shape != (INHOUSE_TEST_COUNT, len(qm_columns)):
        raise RuntimeError("QM assembly width differs from the stable column contract")
    if morgan_matrix.shape != (INHOUSE_TEST_COUNT, MORGAN_DIMENSION):
        raise RuntimeError("Morgan assembly is not exactly 69 x 2,048")

    algorithms = {
        "rdkit": {
            "name": str(feature_sources["rdkit"].algorithm),
            "version": str(feature_sources["rdkit"].version),
        },
        "recon6": {
            "name": str(feature_sources["recon6"].algorithm),
            "version": str(feature_sources["recon6"].version),
        },
        "e3fp": {
            "name": "E3FP",
            "version": _single_value(e3fp_versions, label="E3FP version"),
            "rdkit_version": _single_value(
                e3fp_rdkit_versions, label="E3FP RDKit version"
            ),
            "bits": E3FP_DIMENSION,
            "level": 5,
            "radius_multiplier": 1.0,
            "rdkit_invariants": True,
            "first": 1,
            "stereo": True,
        },
        "soap": {
            "name": "DScribe SOAP",
            "version": _single_value(dscribe_versions, label="DScribe version"),
            "ase_version": _single_value(ase_versions, label="ASE version"),
            "species": list(SOAP_SPECIES),
            "dimension": SOAP_DIMENSION,
            "periodic": False,
            "r_cut_angstrom": SOAP_R_CUT,
            "n_max": SOAP_N_MAX,
            "l_max": SOAP_L_MAX,
            "sigma_angstrom": SOAP_SIGMA,
            "average": SOAP_AVERAGE,
            "derivation": SOAP_DERIVATION,
            "precomputed_input_permitted": False,
            "padding_permitted": False,
            "parameter_reference": SOAP_PARAMETER_REFERENCE,
            "parameter_reference_sha256": SOAP_PARAMETER_REFERENCE_SHA256,
        },
        "qm": {
            "name": _single_value(qm_methods, label="QM method"),
            "version": str(qm_algorithm_version).strip(),
            "feature_columns": list(qm_columns),
        },
        "morgan": {
            "name": "RDKit Morgan",
            "version": _single_value(
                morgan_rdkit_versions, label="Morgan RDKit version"
            ),
            "radius": MORGAN_RADIUS,
            "bits": MORGAN_DIMENSION,
            "source_hydrogens_removed": True,
        },
        "geometry": {
            "name": _single_value(geometry_methods, label="geometry method"),
        },
    }
    metadata: dict[str, Any] = {
        "schema": INHOUSE_FEATURE_SCHEMA,
        "stage": "pass1",
        "pass_index": PASS1_INDEX,
        "feature_only": True,
        "cohort": "inhouse_69",
        "molecule_count": INHOUSE_TEST_COUNT,
        "IHM_ID": list(ordered_ids),
        "IHM_ID_sha256": LOCKED_INHOUSE_IDS_SHA256,
        "required_anchor": REQUIRED_ANCHOR_ID,
        "real_feature_families": list(REAL_FEATURE_FAMILIES),
        "auxiliary_feature": AUXILIARY_FEATURE,
        "family_dimensions": {
            "RDKit": rdkit.matrix.shape[1],
            "RECON6": recon6.matrix.shape[1],
            "E3FP": E3FP_DIMENSION,
            "SOAP": SOAP_DIMENSION,
            "QM": len(qm_columns),
            "Morgan": MORGAN_DIMENSION,
        },
        "algorithms": algorithms,
    }
    _assert_feature_only_tree(metadata, context="metadata")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent)
    )
    try:
        ids_array = np.asarray(ordered_ids, dtype="U10")
        np.savez_compressed(
            temporary / "fast_descriptors.npz",
            matrix=fast_matrix,
            feature_names=np.asarray(fast_names, dtype="U"),
            IHM_ID=ids_array,
        )
        np.savez_compressed(
            temporary / "e3fp_1024.npz", matrix=e3fp_matrix, IHM_ID=ids_array
        )
        np.savez_compressed(
            temporary / "soap_global.npz", matrix=soap_matrix, IHM_ID=ids_array
        )
        np.savez_compressed(
            temporary / "qm_stable.npz",
            matrix=qm_matrix,
            feature_names=np.asarray(qm_columns, dtype="U"),
            IHM_ID=ids_array,
        )
        np.savez_compressed(
            temporary / "morgan_2048.npz",
            matrix=morgan_matrix,
            IHM_ID=ids_array,
        )
        _write_json(temporary / "metadata.json", metadata)

        file_ledger = {name: _file_digest(temporary / name) for name in OUTPUT_FILES}
        source_files.sort(
            key=lambda item: (
                str(item.get("kind", "")),
                str(item.get("IHM_ID", "")),
                str(item["path"]),
            )
        )
        manifest: dict[str, Any] = {
            "schema": INHOUSE_FEATURE_SCHEMA,
            "stage": "pass1",
            "pass_index": PASS1_INDEX,
            "feature_only": True,
            "molecule_count": INHOUSE_TEST_COUNT,
            "required_anchor": REQUIRED_ANCHOR_ID,
            "files": file_ledger,
            "source_files": source_files,
            "source_roots": {
                "pass1_run_root": str(run_root),
                "safe_feature_source_dirs": sorted(
                    {
                        str(_validate_source_descriptor(feature_sources[family], family=family).parent)
                        for family in SAFE_FAST_FAMILIES
                    }
                ),
            },
            "implementation_sha256": _file_digest(Path(__file__))["sha256"],
        }
        _assert_feature_only_tree(manifest, context="manifest")
        manifest_hash = sha256(_canonical_json(manifest)).hexdigest()
        manifest["manifest_sha256"] = manifest_hash
        _write_json(temporary / "manifest.json", manifest)
        verify_inhouse_feature_snapshot(temporary, verify_sources=True)
        if destination.exists():
            raise FileExistsError(
                f"In-house feature snapshot is write-once and already exists: {destination}"
            )
        os.replace(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return InhouseFeatureSnapshot(
        output_dir=destination,
        manifest_sha256=manifest_hash,
        molecule_count=INHOUSE_TEST_COUNT,
    )


def _load_output_npz(
    path: Path, *, require_feature_names: bool = False
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        _assert_feature_only_names(archive.files, context=f"{path.name} NPZ keys")
        required = {"matrix", "IHM_ID"}
        if require_feature_names:
            required.add("feature_names")
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path.name} lacks keys: {sorted(missing)}")
        return {name: np.asarray(archive[name]) for name in archive.files}


def verify_inhouse_feature_snapshot(
    output_dir: str | Path, *, verify_sources: bool = False
) -> InhouseFeatureSnapshot:
    """Verify manifest hashes, row identity, dimensions, and feature-only scope."""

    root = _strict_existing_directory(
        output_dir, context="snapshot verification root"
    )
    manifest_path = _strict_existing_file(
        root / "manifest.json", context="snapshot manifest", root=root
    )
    metadata_path = _strict_existing_file(
        root / "metadata.json", context="snapshot metadata", root=root
    )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="ascii"))
        metadata = json.loads(metadata_path.read_text(encoding="ascii"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            "In-house feature manifest/metadata is missing or invalid"
        ) from exc
    _assert_feature_only_tree(manifest, context="manifest")
    _assert_feature_only_tree(metadata, context="metadata")
    for value in (manifest, metadata):
        if (
            value.get("schema") != INHOUSE_FEATURE_SCHEMA
            or value.get("stage") != "pass1"
            or value.get("pass_index") != PASS1_INDEX
            or value.get("feature_only") is not True
            or value.get("molecule_count") != INHOUSE_TEST_COUNT
        ):
            raise ValueError("In-house feature snapshot contract metadata is invalid")
    if manifest.get("required_anchor") != REQUIRED_ANCHOR_ID:
        raise ValueError("In-house feature manifest lacks the required anchor")

    unsigned = dict(manifest)
    recorded_hash = str(unsigned.pop("manifest_sha256", ""))
    calculated_hash = sha256(_canonical_json(unsigned)).hexdigest()
    if not recorded_hash or recorded_hash != calculated_hash:
        raise ValueError("In-house feature manifest SHA-256 is invalid")
    files = manifest.get("files")
    if not isinstance(files, Mapping) or set(files) != set(OUTPUT_FILES):
        raise ValueError("In-house feature artifact ledger is incomplete")
    expected_directory_entries = {*OUTPUT_FILES, "manifest.json"}
    directory_entries = tuple(root.iterdir())
    if any(path.is_symlink() for path in directory_entries):
        raise ValueError("In-house feature snapshot payload contains a symlink")
    actual_directory_entries = {path.name for path in directory_entries}
    if actual_directory_entries != expected_directory_entries:
        raise ValueError("In-house feature snapshot has untracked or missing files")
    for name, recorded in files.items():
        if Path(name).name != name:
            raise ValueError(f"Artifact entry must be a basename: {name}")
        path = _strict_existing_file(
            root / name, context=f"snapshot payload {name}", root=root
        )
        if not isinstance(recorded, Mapping) or _file_digest(path) != dict(recorded):
            raise ValueError(f"In-house feature artifact changed: {name}")

    ids = validate_inhouse_ids(metadata.get("IHM_ID", ()))
    if tuple(metadata.get("IHM_ID", ())) != ids:
        raise ValueError("Metadata IHM IDs are not canonically ordered")
    fast = _load_output_npz(root / "fast_descriptors.npz", require_feature_names=True)
    e3fp = _load_output_npz(root / "e3fp_1024.npz")
    soap = _load_output_npz(root / "soap_global.npz")
    qm = _load_output_npz(root / "qm_stable.npz", require_feature_names=True)
    morgan = _load_output_npz(root / "morgan_2048.npz")
    for family, archive in (
        ("fast", fast),
        ("E3FP", e3fp),
        ("SOAP", soap),
        ("QM", qm),
        ("Morgan", morgan),
    ):
        observed_ids = tuple(str(value) for value in archive["IHM_ID"])
        if observed_ids != ids:
            raise ValueError(f"{family} IHM IDs are not strictly aligned")
        matrix = archive["matrix"]
        if matrix.ndim != 2 or matrix.shape[0] != INHOUSE_TEST_COUNT:
            raise ValueError(f"{family} matrix is not row-aligned to 69 IHM IDs")

    fast_names = tuple(str(value) for value in fast["feature_names"])
    _assert_feature_only_names(fast_names, context="fast feature names")
    if (
        len(fast_names) != fast["matrix"].shape[1]
        or len(set(fast_names)) != len(fast_names)
        or not any(name.startswith("rdkit__") for name in fast_names)
        or not any(name.startswith("recon6__") for name in fast_names)
        or any(not name.startswith(("rdkit__", "recon6__")) for name in fast_names)
    ):
        raise ValueError("Fast descriptors do not cover aligned RDKit and RECON6")
    if np.isinf(fast["matrix"].astype(float)).any():
        raise ValueError("Fast descriptors contain infinite values")
    if (
        e3fp["matrix"].shape[1] != E3FP_DIMENSION
        or not np.isin(e3fp["matrix"], (0, 1, False, True)).all()
    ):
        raise ValueError("E3FP matrix is not binary and 1,024-wide")
    if (
        soap["matrix"].shape[1] != SOAP_DIMENSION
        or not np.isfinite(soap["matrix"].astype(float)).all()
    ):
        raise ValueError("SOAP matrix is not finite and 2,664-wide")
    qm_names = tuple(str(value) for value in qm["feature_names"])
    _assert_feature_only_names(qm_names, context="QM feature names")
    if (
        qm_names != tuple(STABLE_QM_COLUMNS)
        or not np.isfinite(qm["matrix"].astype(float)).all()
    ):
        raise ValueError("QM matrix does not use the stable finite feature contract")
    if (
        morgan["matrix"].shape[1] != MORGAN_DIMENSION
        or not np.isin(morgan["matrix"], (0, 1, False, True)).all()
    ):
        raise ValueError("Morgan matrix is not binary and 2,048-wide")

    algorithms = metadata.get("algorithms", {})
    soap_contract = algorithms.get("soap", {})
    validate_soap_contract(
        soap_contract.get("species", ()), soap_contract.get("dimension", -1)
    )
    if (
        soap_contract.get("derivation") != SOAP_DERIVATION
        or soap_contract.get("precomputed_input_permitted") is not False
        or soap_contract.get("padding_permitted") is not False
        or soap_contract.get("parameter_reference_sha256")
        != SOAP_PARAMETER_REFERENCE_SHA256
    ):
        raise ValueError("SOAP recomputation/anti-padding provenance is invalid")
    required_algorithms = {
        "rdkit",
        "recon6",
        "e3fp",
        "soap",
        "qm",
        "morgan",
        "geometry",
    }
    if set(algorithms) != required_algorithms:
        raise ValueError("Algorithm metadata is incomplete")
    for family in ("rdkit", "recon6", "e3fp", "soap", "qm", "morgan"):
        if not str(algorithms[family].get("version", "")).strip():
            raise ValueError(f"Algorithm version is absent for {family}")

    sources = manifest.get("source_files")
    if not isinstance(sources, list):
        raise ValueError(  # noqa: TRY004 - malformed persisted content, not a caller type.
            "In-house feature source ledger is absent"
        )
    if any(not isinstance(item, Mapping) for item in sources):
        raise ValueError("In-house feature source ledger contains a malformed entry")
    if any(
        item.get("kind") == "soap"
        or Path(str(item.get("path", ""))).name.startswith("soap_")
        for item in sources
    ):
        raise ValueError("Precomputed SOAP appears in the source ledger")
    for kind in ("optimized_sdf", "e3fp", "e3fp_metadata", "qm"):
        source_ids = [
            str(item.get("IHM_ID", "")) for item in sources if item.get("kind") == kind
        ]
        if tuple(sorted(source_ids)) != ids:
            raise ValueError(f"Source ledger is not complete and aligned for {kind}")
    fast_source_families = sorted(
        str(item.get("family", ""))
        for item in sources
        if item.get("kind") == "safe_feature_source"
    )
    if fast_source_families != list(SAFE_FAST_FAMILIES):
        raise ValueError("Source ledger lacks RDKit/RECON6 feature inputs")
    source_roots = manifest.get("source_roots")
    if not isinstance(source_roots, Mapping):
        raise ValueError("In-house feature source roots are absent")
    raw_pass1_root = source_roots.get("pass1_run_root")
    raw_fast_roots = source_roots.get("safe_feature_source_dirs")
    if not isinstance(raw_pass1_root, str) or not isinstance(raw_fast_roots, list):
        raise ValueError("In-house feature source roots are malformed")
    declared_roots = [raw_pass1_root, *raw_fast_roots]
    if not all(isinstance(value, str) and value for value in declared_roots):
        raise ValueError("In-house feature source roots are malformed")
    for value in declared_roots:
        path = _assert_safe_path(value, context="source ledger root")
        _reject_symlink_components(path, context="source ledger root")
        if str(path.resolve(strict=False)) != value:
            raise ValueError("Source ledger root is not canonical")
    pass1_root = Path(raw_pass1_root)
    fast_roots = tuple(Path(value) for value in raw_fast_roots)
    observed_fast_roots: set[str] = set()
    for item in sources:
        raw_path = item.get("path", "")
        path = _assert_safe_path(raw_path, context="source ledger path")
        _reject_symlink_components(path, context="source ledger path")
        resolved = path.resolve(strict=False)
        if str(resolved) != str(path):
            raise ValueError("Source ledger path is not canonical")
        kind = item.get("kind")
        expected_roots = (pass1_root,) if kind in {
            "optimized_sdf", "e3fp", "e3fp_metadata", "qm"
        } else fast_roots if kind == "safe_feature_source" else ()
        if not expected_roots or not any(
            resolved.is_relative_to(expected_root.resolve(strict=False))
            for expected_root in expected_roots
        ):
            raise ValueError(f"Source ledger path escapes its expected root: {path}")
        if kind == "safe_feature_source":
            observed_fast_roots.add(str(resolved.parent))
    if sorted(observed_fast_roots) != sorted(
        str(expected_root) for expected_root in fast_roots
    ):
        raise ValueError("Source ledger safe-feature roots do not match source paths")
    if verify_sources:
        for item in sources:
            path = _strict_existing_file(
                item.get("path", ""), context="source ledger path"
            )
            expected = {
                "sha256": item.get("sha256"),
                "size_bytes": item.get("size_bytes"),
            }
            if _file_digest(path) != expected:
                raise ValueError(f"Snapshot source changed: {path}")

    return InhouseFeatureSnapshot(
        output_dir=root,
        manifest_sha256=calculated_hash,
        molecule_count=INHOUSE_TEST_COUNT,
    )


create_inhouse_feature_snapshot = build_inhouse_feature_snapshot
