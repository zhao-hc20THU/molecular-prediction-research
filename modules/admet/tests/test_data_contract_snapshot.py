"""Synthetic-only checks for the ExpansionRx GPU data/snapshot contract."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from expansionrx_gpu.data_contract import (  # noqa: E402
    Endpoint,
    Split,
    SOAP_DIMENSION,
    SOAP_SPECIES,
    assert_training_records,
    transform_endpoint_value,
    validate_compute_to_model_bridge,
    validate_official_development_ids,
    validate_soap_contract,
)
from expansionrx_gpu.snapshot import (  # noqa: E402
    build_pass1_snapshot,
    verify_pass1_snapshot,
    write_pass1_snapshot,
)


class DataContractTests(unittest.TestCase):
    def test_endpoint_scales_are_explicit_and_safe(self) -> None:
        self.assertEqual(transform_endpoint_value(Endpoint.LOGD, 1.25, Split.EXPANSIONRX_TRAIN), 1.25)
        self.assertAlmostEqual(
            transform_endpoint_value(Endpoint.KSOL, 100.0, Split.EXPANSIONRX_VALIDATION), 2.0
        )
        self.assertAlmostEqual(
            transform_endpoint_value(Endpoint.KSOL, -1.2, Split.INHOUSE_TEST, ksol_already_log10=True), -1.2
        )
        with self.assertRaisesRegex(ValueError, "already_log10"):
            transform_endpoint_value(Endpoint.KSOL, -1.2, Split.INHOUSE_TEST)
        with self.assertRaisesRegex(ValueError, "must not be marked"):
            transform_endpoint_value(Endpoint.KSOL, 100.0, Split.EXPANSIONRX_TRAIN, ksol_already_log10=True)

    def test_training_rejects_test_rows_and_soap_contract_is_exact(self) -> None:
        assert_training_records(({"split": "train"}, {"split": "public_validation"}))
        with self.assertRaisesRegex(ValueError, "test-only"):
            assert_training_records(({"split": "inhouse_test", "KSOL": 0.1},))
        validate_soap_contract(SOAP_SPECIES, SOAP_DIMENSION)
        with self.assertRaisesRegex(ValueError, "species"):
            validate_soap_contract(("H", "C"), SOAP_DIMENSION)

    def test_duplicate_bridge_and_raw_duplicate_rules(self) -> None:
        compute = ({"IHM_ID": "EXR00004", "source_record_ids": "E-0001829;E-0014119"},)
        model = ({"Molecule Name": "E-0014119"},)
        bridge = validate_compute_to_model_bridge(compute, model)
        self.assertEqual(bridge.resolved_model_ids, ("E-0014119",))
        with self.assertRaisesRegex(ValueError, "Raw-only"):
            validate_compute_to_model_bridge(compute, ({"Molecule Name": "E-0001829"},))
        with self.assertRaisesRegex(ValueError, "retain both"):
            validate_compute_to_model_bridge(
                ({"IHM_ID": "EXR00004", "model_record_id": "E-0001829"},), model
            )

    def test_strict_official_identity_digest_rejects_replacement_cohort(self) -> None:
        validate_official_development_ids(
            ("synthetic-a", "synthetic-b"),
            ("compute-a", "compute-b"),
            ("train", "public_validation"),
            strict=False,
        )
        with self.assertRaisesRegex(ValueError, "reviewed official"):
            validate_official_development_ids(
                ("synthetic-a", "synthetic-b"),
                ("compute-a", "compute-b"),
                ("train", "public_validation"),
                strict=True,
            )


class SnapshotTests(unittest.TestCase):
    def test_pass1_snapshot_is_hashed_write_once_and_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact = root / "features.bin"
            artifact.write_bytes(b"synthetic-feature-bytes")
            snapshot = build_pass1_snapshot(
                training_records=({"split": "train"}, {"split": "public_validation"}),
                compute_rows=({"IHM_ID": "EXR00004", "source_record_ids": "E-0001829;E-0014119"},),
                model_rows=({"Molecule Name": "E-0014119"},),
                artifacts=(artifact,),
            )
            with self.assertRaises(TypeError):
                snapshot.manifest["stage"] = "pass2"  # type: ignore[index]
            manifest = root / "pass1.json"
            write_pass1_snapshot(snapshot, manifest)
            self.assertEqual(verify_pass1_snapshot(manifest, verify_artifacts=True).sha256, snapshot.sha256)
            with self.assertRaises(FileExistsError):
                write_pass1_snapshot(snapshot, manifest)
            artifact.write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                verify_pass1_snapshot(manifest, verify_artifacts=True)

    def test_snapshot_rejects_other_pass_and_test_input(self) -> None:
        common = dict(
            compute_rows=({"IHM_ID": "EXR00004", "source_record_ids": "E-0001829;E-0014119"},),
            model_rows=({"Molecule Name": "E-0014119"},),
            artifacts=(),
        )
        with self.assertRaisesRegex(ValueError, "Pass1"):
            build_pass1_snapshot(training_records=({"split": "train"},), pass_index=2, **common)
        with self.assertRaisesRegex(ValueError, "test-only"):
            build_pass1_snapshot(training_records=({"split": "inhouse_test"},), **common)


if __name__ == "__main__":
    unittest.main()
