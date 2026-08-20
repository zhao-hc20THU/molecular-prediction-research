from __future__ import annotations

import pandas as pd
import pytest

from expansionrx_gpu.splits import make_scaffold_folds, no_stereo_murcko_scaffold


pytest.importorskip("rdkit")


def test_stereoisomers_share_no_stereo_scaffold() -> None:
    assert no_stereo_murcko_scaffold("C[C@H]1CCCCC1") == no_stereo_murcko_scaffold(
        "C[C@@H]1CCCCC1"
    )


def test_acyclic_molecules_do_not_collapse_to_one_empty_group() -> None:
    assert no_stereo_murcko_scaffold("CCCC") != no_stereo_murcko_scaffold("CCO")


def test_scaffold_folds_are_disjoint_and_refuse_validation_rows() -> None:
    smiles = [
        "c1ccccc1",
        "Cc1ccccc1",
        "c1ccncc1",
        "Cc1ccncc1",
        "C1CCCCC1",
        "CC1CCCCC1",
        "CCCC",
        "CCO",
        "CCN",
        "CCCl",
    ]
    metadata = pd.DataFrame(
        {
            "Molecule Name": [f"E-{i:07d}" for i in range(len(smiles))],
            "SMILES": smiles,
            "model_split": ["train"] * len(smiles),
            "LogD": range(len(smiles)),
            "KSOL": range(len(smiles)),
        }
    )
    folds = make_scaffold_folds(metadata, strict_count=False)
    assert len(folds) == len(metadata)
    assert folds.groupby("scaffold")["fold"].nunique().max() == 1
    indexed = metadata.set_index("Molecule Name", drop=False)
    indexed_folds = make_scaffold_folds(indexed, strict_count=False)
    pd.testing.assert_frame_equal(folds, indexed_folds)
    bad = metadata.copy()
    bad.loc[0, "model_split"] = "public_validation"
    with pytest.raises(ValueError, match="train rows only"):
        make_scaffold_folds(bad, strict_count=False)
