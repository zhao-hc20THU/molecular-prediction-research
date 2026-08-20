"""Fixture-only tests for the no-outcome in-house feature snapshot."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import expansionrx_gpu.inhouse_features as module
from expansionrx_gpu.assembly import STABLE_QM_COLUMNS
from expansionrx_gpu.data_contract import SOAP_SPECIES
from expansionrx_gpu.inhouse_features import (
    SafeFeatureSource,
    build_inhouse_feature_snapshot,
    load_safe_feature_source,
    validate_inhouse_ids,
    validate_recomputed_soap,
    verify_inhouse_feature_snapshot,
)


def _ids() -> tuple[str, ...]:
    return (
        "IHM0001208",
        "IHM0001209",
        "IHM0001280",
        "IHM0001505",
        "IHM0001621",
        "IHM0001653",
        "IHM0001690",
        "IHM0001695",
        "IHM0001696",
        "IHM0001698",
        "IHM0001699",
        "IHM0001712",
        "IHM0001724",
        "IHM0001725",
        "IHM0001727",
        "IHM0001729",
        "IHM0001733",
        "IHM0001744",
        "IHM0001748",
        "IHM0001751",
        "IHM0001758",
        "IHM0001763",
        "IHM0001868",
        "IHM0001891",
        "IHM0001892",
        "IHM0001893",
        "IHM0001894",
        "IHM0001895",
        "IHM0001896",
        "IHM0001900",
        "IHM0001903",
        "IHM0001904",
        "IHM0001911",
        "IHM0001912",
        "IHM0001913",
        "IHM0001914",
        "IHM0001917",
        "IHM0001918",
        "IHM0001920",
        "IHM0001921",
        "IHM0001922",
        "IHM0001923",
        "IHM0001924",
        "IHM0001925",
        "IHM0001932",
        "IHM0001933",
        "IHM0001934",
        "IHM0001954",
        "IHM0001955",
        "IHM0002204",
        "IHM0002206",
        "IHM0002220",
        "IHM0002278",
        "IHM0002279",
        "IHM0002282",
        "IHM0002285",
        "IHM0002286",
        "IHM0002287",
        "IHM0002292",
        "IHM0002293",
        "IHM0002299",
        "IHM0002300",
        "IHM0002301",
        "IHM0002302",
        "IHM0002303",
        "IHM0002315",
        "IHM0002331",
        "IHM0002350",
        "IHM0002412",
    )


def _feature_source(path: Path, ids: tuple[str, ...], family: str) -> SafeFeatureSource:
    names = np.asarray([f"{family}__feature_a", f"{family}__feature_b"], dtype="U")
    matrix = np.arange(len(ids) * len(names), dtype=float).reshape(len(ids), -1)
    np.savez_compressed(
        path,
        matrix=matrix,
        IHM_ID=np.asarray(tuple(reversed(ids)), dtype="U10"),
        feature_names=names,
    )
    # Reverse the matrix too so each row remains paired with its source ID.
    with np.load(path, allow_pickle=False) as archive:
        reversed_matrix = np.asarray(archive["matrix"])[::-1]
    np.savez_compressed(
        path,
        matrix=reversed_matrix,
        IHM_ID=np.asarray(tuple(reversed(ids)), dtype="U10"),
        feature_names=names,
    )
    return SafeFeatureSource(
        path=path,
        algorithm=f"fixture-{family}",
        version="1.0",
    )


def _make_pass1_fixture(root: Path, ids: tuple[str, ...]) -> None:
    fields = ("IHM_ID", "pass_index", "method", *STABLE_QM_COLUMNS)
    for position, ihm_id in enumerate(ids):
        item = root / ihm_id
        (item / "xtb").mkdir(parents=True)
        (item / "derived").mkdir()
        (item / "xtb" / "optimized.sdf").write_text(
            f"{ihm_id}\nfixture\n", encoding="ascii"
        )
        vector = np.zeros(1024, dtype=np.uint8)
        vector[position % 1024] = 1
        np.savez_compressed(item / "derived" / "e3fp_1024.npz", vector=vector)
        (item / "derived" / "fingerprint_metadata.json").write_text(
            json.dumps(
                {
                    "pass_index": 1,
                    "rdkit_version": "2025.09.2",
                    "e3fp_molecule_name": f"{ihm_id}_pass01-0_1",
                    "e3fp": {
                        "bits": 1024,
                        "version": "1.2.7",
                    },
                }
            )
            + "\n",
            encoding="ascii",
        )
        row = {
            "IHM_ID": ihm_id,
            "pass_index": "1",
            "method": "fixture-QM-method",
            **{
                name: str(position + feature_index / 1000)
                for feature_index, name in enumerate(STABLE_QM_COLUMNS)
            },
        }
        with (item / "derived" / "molecular_properties.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerow(row)


def _fake_structure_features(_: Path, ihm_id: str) -> module._StructureFeatures:
    offset = int(ihm_id[-4:])
    soap = np.arange(2664, dtype=np.float32) + float(offset)
    morgan = np.zeros(2048, dtype=np.uint8)
    morgan[offset % 2048] = 1
    return module._StructureFeatures(
        soap=soap,
        morgan=morgan,
        dscribe_version="2.1.1",
        ase_version="3.26.0",
        rdkit_version="2025.09.2",
        geometry_method="GFN2-xTB 6.7.1 opt=tight acc=1.0",
    )


def test_locked_identity_and_soap_provenance_reject_bad_inputs() -> None:
    ids = _ids()
    assert len(validate_inhouse_ids(ids)) == 69
    with pytest.raises(ValueError, match="exactly 69"):
        validate_inhouse_ids(ids[:-1])
    with pytest.raises(ValueError, match="unique"):
        validate_inhouse_ids((*ids[:-1], ids[0]))
    without_anchor = tuple(value for value in ids if value != "IHM0001917")
    without_anchor = (*without_anchor, "IHM9999999")
    with pytest.raises(ValueError, match="IHM0001917"):
        validate_inhouse_ids(without_anchor)
    replacement = (*ids[:-1], "IHM9999999")
    with pytest.raises(ValueError, match="locked 69-molecule"):
        validate_inhouse_ids(replacement)

    with pytest.raises(ValueError, match="2,112"):
        validate_recomputed_soap(
            np.zeros(2112),
            species=SOAP_SPECIES,
            dimension=2664,
            derivation=module.SOAP_DERIVATION,
        )
    with pytest.raises(ValueError, match="zero-padding"):
        validate_recomputed_soap(
            np.zeros(2664),
            species=SOAP_SPECIES,
            dimension=2664,
            derivation="zero-padding-from-2112",
        )


def test_safe_source_rejects_outcome_like_path_and_npz_key(tmp_path: Path) -> None:
    ids = _ids()
    forbidden_path = tmp_path / "hidden_labels.npz"
    with pytest.raises(ValueError, match="feature-only"):
        load_safe_feature_source(
            SafeFeatureSource(forbidden_path, "fixture", "1"),
            family="rdkit",
            ihm_ids=ids,
        )

    source = tmp_path / "safe_rdkit.npz"
    np.savez_compressed(
        source,
        matrix=np.ones((69, 1)),
        IHM_ID=np.asarray(ids, dtype="U10"),
        feature_names=np.asarray(["rdkit__mass"]),
        target_names=np.asarray(["forbidden"]),
    )
    with pytest.raises(ValueError, match="feature-only"):
        load_safe_feature_source(
            SafeFeatureSource(source, "fixture", "1"),
            family="rdkit",
            ihm_ids=ids,
        )


def test_build_verify_write_once_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _ids()
    run_root = tmp_path / "pass1"
    _make_pass1_fixture(run_root, ids)
    rdkit = _feature_source(tmp_path / "rdkit_features.npz", ids, "rdkit")
    recon6 = _feature_source(tmp_path / "recon6_features.npz", ids, "recon6")
    destination = tmp_path / "inhouse_feature_snapshot"
    monkeypatch.setattr(module, "_compute_structure_features", _fake_structure_features)

    result = build_inhouse_feature_snapshot(
        tuple(reversed(ids)),
        run_root,
        {"rdkit": rdkit, "recon6": recon6},
        destination,
        qm_algorithm_version="Gaussian16-C.01 + parser-fixture-1",
    )
    assert result.molecule_count == 69
    verified = verify_inhouse_feature_snapshot(destination, verify_sources=True)
    assert verified.manifest_sha256 == result.manifest_sha256
    metadata = json.loads((destination / "metadata.json").read_text())
    assert metadata["IHM_ID"] == list(ids)
    assert metadata["required_anchor"] == "IHM0001917"
    assert metadata["real_feature_families"] == [
        "RDKit",
        "RECON6",
        "E3FP",
        "SOAP",
        "QM",
    ]
    assert metadata["auxiliary_feature"] == "Morgan"
    assert metadata["algorithms"]["soap"]["dimension"] == 2664
    assert metadata["algorithms"]["soap"]["species"] == list(SOAP_SPECIES)
    assert metadata["algorithms"]["soap"]["precomputed_input_permitted"] is False
    assert metadata["algorithms"]["soap"]["padding_permitted"] is False
    serialized = json.dumps(metadata).lower()
    for forbidden in (
        '"target',
        '"label',
        '"logd',
        '"ksol',
        '"endpoint',
        '"prediction',
        '"outcome',
    ):
        assert forbidden not in serialized

    with np.load(destination / "soap_global.npz", allow_pickle=False) as archive:
        assert archive["matrix"].shape == (69, 2664)
        assert tuple(archive["IHM_ID"]) == ids
    with np.load(destination / "morgan_2048.npz", allow_pickle=False) as archive:
        assert archive["matrix"].shape == (69, 2048)
        assert tuple(archive["IHM_ID"]) == ids

    with pytest.raises(FileExistsError, match="write-once"):
        build_inhouse_feature_snapshot(
            ids,
            run_root,
            {"rdkit": rdkit, "recon6": recon6},
            destination,
            qm_algorithm_version="Gaussian16-C.01 + parser-fixture-1",
        )

    with (destination / "soap_global.npz").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ValueError, match="artifact changed"):
        verify_inhouse_feature_snapshot(destination)


def test_builder_does_not_accept_precomputed_soap(
    tmp_path: Path,
) -> None:
    ids = _ids()
    run_root = tmp_path / "pass1"
    run_root.mkdir()
    dummy = SafeFeatureSource(tmp_path / "not_read.npz", "fixture", "1")
    with pytest.raises(ValueError, match="SOAP"):
        build_inhouse_feature_snapshot(
            ids,
            run_root,
            {"rdkit": dummy, "recon6": dummy, "soap": dummy},
            tmp_path / "features",
            qm_algorithm_version="fixture",
        )


def test_snapshot_rejects_symlink_roots_payload_and_source_ledger_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _ids()
    run_root = tmp_path / "pass1"
    _make_pass1_fixture(run_root, ids)
    rdkit = _feature_source(tmp_path / "rdkit_features.npz", ids, "rdkit")
    recon6 = _feature_source(tmp_path / "recon6_features.npz", ids, "recon6")
    monkeypatch.setattr(module, "_compute_structure_features", _fake_structure_features)

    run_link = tmp_path / "pass1_link"
    run_link.symlink_to(run_root, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        build_inhouse_feature_snapshot(
            ids,
            run_link,
            {"rdkit": rdkit, "recon6": recon6},
            tmp_path / "root_link_output",
            qm_algorithm_version="fixture",
        )

    output_link = tmp_path / "output_link"
    output_link.symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        build_inhouse_feature_snapshot(
            ids,
            run_root,
            {"rdkit": rdkit, "recon6": recon6},
            output_link,
            qm_algorithm_version="fixture",
        )

    destination = tmp_path / "snapshot"
    build_inhouse_feature_snapshot(
        ids,
        run_root,
        {"rdkit": rdkit, "recon6": recon6},
        destination,
        qm_algorithm_version="fixture",
    )
    payload = destination / "soap_global.npz"
    payload.unlink()
    payload.symlink_to(tmp_path / "outside_payload.npz")
    with pytest.raises(ValueError, match="payload contains a symlink"):
        verify_inhouse_feature_snapshot(destination)

    payload.unlink()
    # Rebuild a clean snapshot to exercise a source-ledger path independently.
    second_destination = tmp_path / "snapshot_second"
    build_inhouse_feature_snapshot(
        ids,
        run_root,
        {"rdkit": rdkit, "recon6": recon6},
        second_destination,
        qm_algorithm_version="fixture",
    )
    external = tmp_path / "external_rdkit.npz"
    external.write_bytes((tmp_path / "rdkit_features.npz").read_bytes())
    (tmp_path / "rdkit_features.npz").unlink()
    (tmp_path / "rdkit_features.npz").symlink_to(external)
    with pytest.raises(ValueError, match="source ledger path.*symlink"):
        verify_inhouse_feature_snapshot(second_destination)
