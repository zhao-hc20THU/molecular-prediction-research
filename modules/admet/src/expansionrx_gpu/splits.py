"""Deterministic, no-stereochemistry Murcko scaffold folds."""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from typing import Sequence

import numpy as np
import pandas as pd

from .data_contract import EXPANSIONRX_TRAIN_COUNT


def no_stereo_murcko_scaffold(smiles: str) -> str:
    """Return a chirality-free scaffold key, keeping acyclic molecules separate."""

    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold
    except ImportError as exc:
        raise ImportError("Murcko splitting requires the locked RDKit environment") from exc
    molecule = Chem.MolFromSmiles(str(smiles))
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles!r}")
    Chem.RemoveStereochemistry(molecule)
    canonical = Chem.MolToSmiles(molecule, isomericSmiles=False, canonical=True)
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        mol=molecule, includeChirality=False
    )
    # The empty Murcko scaffold is shared by every acyclic molecule.  Treating
    # it as one group would put a large and chemically heterogeneous block in a
    # single fold; canonical connectivity is the deterministic acyclic key.
    return scaffold if scaffold else f"ACYCLIC::{canonical}"


def make_scaffold_folds(
    metadata: pd.DataFrame,
    *,
    id_column: str = "Molecule Name",
    smiles_column: str = "SMILES",
    split_column: str = "model_split",
    endpoint_columns: Sequence[str] = ("LogD", "KSOL"),
    n_splits: int = 5,
    strict_count: bool = True,
) -> pd.DataFrame:
    """Assign official train rows to five balanced scaffold-disjoint folds.

    The public validation rows are rejected rather than silently folded into
    development CV.  Missing endpoint labels influence only the balancing
    counts; no target value is used to construct a scaffold.
    """

    if n_splits != 5:
        raise ValueError("The locked protocol requires exactly five folds")
    required = {id_column, smiles_column, split_column, *endpoint_columns}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata lacks columns: {sorted(missing)}")
    # Assembly tables intentionally retain ``Molecule Name`` both as a
    # column and as the index key.  Drop the inherited index before any
    # label-based sort/group operation so pandas cannot treat the identifier
    # as an ambiguous level/column pair.
    frame = metadata.loc[:, list(required)].copy().reset_index(drop=True)
    if set(frame[split_column].astype(str)) != {"train"}:
        raise ValueError("Scaffold CV accepts official ExpansionRx train rows only")
    if strict_count and len(frame) != EXPANSIONRX_TRAIN_COUNT:
        raise ValueError(
            f"Scaffold CV requires {EXPANSIONRX_TRAIN_COUNT} train records"
        )
    frame[id_column] = frame[id_column].astype(str)
    if frame[id_column].duplicated().any() or frame[id_column].str.len().eq(0).any():
        raise ValueError("Scaffold CV molecule IDs must be unique and non-empty")
    frame["scaffold"] = [
        no_stereo_murcko_scaffold(value) for value in frame[smiles_column]
    ]
    label_masks = {
        endpoint: pd.to_numeric(frame[endpoint], errors="coerce").notna().to_numpy()
        for endpoint in endpoint_columns
    }
    positions_by_scaffold: dict[str, list[int]] = defaultdict(list)
    for position, scaffold in enumerate(frame["scaffold"]):
        positions_by_scaffold[str(scaffold)].append(position)

    def group_sort_key(item: tuple[str, list[int]]) -> tuple[int, int, str]:
        scaffold, positions = item
        label_count = sum(
            int(mask[positions].sum()) for mask in label_masks.values()
        )
        tie = sha256(scaffold.encode("utf-8")).hexdigest()
        return (-len(positions), -label_count, tie)

    fold_total = np.zeros(n_splits, dtype=int)
    fold_labeled = {
        endpoint: np.zeros(n_splits, dtype=int) for endpoint in endpoint_columns
    }
    assignment: dict[str, int] = {}
    for scaffold, positions in sorted(
        positions_by_scaffold.items(), key=group_sort_key
    ):
        group_size = len(positions)
        group_labeled = {
            endpoint: int(mask[positions].sum())
            for endpoint, mask in label_masks.items()
        }
        candidates = []
        for fold in range(n_splits):
            # Lexicographic balancing is deterministic and gives total rows
            # priority, followed by the two endpoint observation counts.
            score = (
                int(fold_total[fold] + group_size),
                *(
                    int(fold_labeled[endpoint][fold] + group_labeled[endpoint])
                    for endpoint in endpoint_columns
                ),
                fold,
            )
            candidates.append((score, fold))
        selected = min(candidates)[1]
        assignment[scaffold] = selected
        fold_total[selected] += group_size
        for endpoint in endpoint_columns:
            fold_labeled[endpoint][selected] += group_labeled[endpoint]

    frame["fold"] = frame["scaffold"].map(assignment).astype(int)
    if frame.groupby("scaffold")["fold"].nunique().max() != 1:
        raise RuntimeError("A scaffold was assigned to multiple folds")
    if set(frame["fold"]) != set(range(n_splits)):
        raise RuntimeError("One or more scaffold folds are empty")
    result = frame.loc[:, [id_column, "scaffold", "fold"]].sort_values(
        id_column, kind="stable"
    )
    result.attrs["fold_total"] = fold_total.tolist()
    result.attrs["fold_labeled"] = {
        endpoint: values.tolist() for endpoint, values in fold_labeled.items()
    }
    result.attrs["stereochemistry_used"] = False
    return result.reset_index(drop=True)
