"""Synthetic fixture checks for the development-only Pass1 assembler."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import numpy as np
except ModuleNotFoundError:  # Production dependency is declared in pyproject.
    np = None

from expansionrx_gpu.assembly import (  # noqa: E402
    assemble_pass1_development_snapshot,
    normalize_expansionrx_targets,
    resolve_compute_entities,
    validate_development_source_paths,
    verify_pass1_development_snapshot,
)


def _csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t" if path.suffix.lower() == ".tsv" else ",",
        )
        writer.writeheader()
        writer.writerows(rows)


class MappingTests(unittest.TestCase):
    def test_exr00004_uses_ml_ready_source_id_not_raw_primary(self) -> None:
        mapping, compute_only = resolve_compute_entities(
            ({"IHM_ID": "EXR00004", "Molecule Name": "E-0001829", "source_record_ids": "E-0001829;E-0014119"},),
            ({"Molecule Name": "E-0014119", "model_split": "train"},),
        )
        self.assertEqual(mapping, {"EXR00004": "E-0014119"})
        self.assertEqual(compute_only, ())

    def test_targets_and_source_boundary_do_not_need_numpy(self) -> None:
        logd, ksol = normalize_expansionrx_targets({"LogD": "1.2", "KSOL": "100"})
        self.assertEqual(logd, 1.2)
        self.assertEqual(ksol, 2.0)
        missing = normalize_expansionrx_targets({"LogD": "", "KSOL": ""})
        self.assertTrue(all(value != value for value in missing))
        with self.assertRaisesRegex(ValueError, "in-house"):
            validate_development_source_paths("/approved/inhouse_labels.csv")


@unittest.skipIf(np is None, "numpy is unavailable in the current interpreter")
class AssemblyTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path]:
        compute = root / "compute.csv"
        fast = root / "fast.csv"
        run_root = root / "runs"
        _csv(compute, ["IHM_ID", "Molecule Name", "source_record_ids"], [
            {"IHM_ID": "EXR00004", "Molecule Name": "E-0001829", "source_record_ids": "E-0001829;E-0014119"},
            {"IHM_ID": "EXR00005", "Molecule Name": "E-0020000", "source_record_ids": "E-0020000"},
            {"IHM_ID": "EXR00006", "Molecule Name": "E-0099999", "source_record_ids": "E-0099999"},
        ])
        _csv(fast, ["Molecule Name", "model_split", "LogD", "KSOL", "rdkit__mass", "recon6__energy"], [
            {"Molecule Name": "E-0014119", "model_split": "train", "LogD": "1.5", "KSOL": "100", "rdkit__mass": "1", "recon6__energy": "2"},
            {"Molecule Name": "E-0020000", "model_split": "public_validation", "LogD": "", "KSOL": "", "rdkit__mass": "3", "recon6__energy": ""},
        ])
        for number, compute_id in enumerate(("EXR00004", "EXR00005", "EXR00006"), start=1):
            item = run_root / compute_id
            (item / "fingerprints").mkdir(parents=True)
            (item / "derived").mkdir()
            (item / "state").mkdir()
            np.savez_compressed(
                item / "fingerprints" / "e3fp_1024.npz",
                vector=np.full(1024, number % 2, dtype=np.uint8),
            )
            np.savez_compressed(item / "fingerprints" / "soap_global.npz", vector=np.full(2664, number, dtype=np.float32))
            _csv(item / "derived" / "molecular_properties.tsv", ["IHM_ID", "pass_index", "gas_energy_hartree"], [
                {"IHM_ID": compute_id, "pass_index": "1", "gas_energy_hartree": str(-number)}
            ])
            (item / "derived" / "validation.json").write_text(
                '{"valid": true}\n', encoding="ascii"
            )
            (item / "state" / "complete.done.json").write_text(
                '{"complete": true, "stage": "complete"}\n', encoding="ascii"
            )
        return compute, fast, run_root

    def test_assembly_scales_targets_and_excludes_compute_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            compute, fast, run_root = self._fixture(root)
            result = assemble_pass1_development_snapshot(compute, fast, run_root, root / "assembled", strict_counts=False, qm_columns=("gas_energy_hartree",))
            self.assertEqual((result.compute_count, result.model_count, result.compute_only_count), (3, 2, 1))
            with np.load(result.output_dir / "targets.npz", allow_pickle=False) as values:
                np.testing.assert_allclose(values["matrix"][0], [1.5, 2.0])
                self.assertTrue(np.isnan(values["matrix"][1]).all())
            with np.load(result.output_dir / "e3fp_1024.npz", allow_pickle=False) as values:
                self.assertEqual(values["matrix"].shape, (2, 1024))
                self.assertEqual(values["compute_ids"].tolist(), ["EXR00004", "EXR00005"])
            metadata = json.loads((result.output_dir / "metadata.json").read_text())
            self.assertEqual(metadata["compute_only_ids"], ["EXR00006"])
            manifest = json.loads((result.output_dir / "manifest.json").read_text())
            self.assertEqual(manifest["manifest_sha256"], result.manifest_sha256)
            verified = verify_pass1_development_snapshot(
                result.output_dir, verify_sources=True
            )
            self.assertEqual(verified.manifest_sha256, result.manifest_sha256)
            with self.assertRaises(FileExistsError):
                assemble_pass1_development_snapshot(compute, fast, run_root, result.output_dir, strict_counts=False, qm_columns=("gas_energy_hartree",))
            (result.output_dir / "metadata.json").write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "manifest/metadata|artifact changed"):
                verify_pass1_development_snapshot(result.output_dir)


if __name__ == "__main__":
    unittest.main()
