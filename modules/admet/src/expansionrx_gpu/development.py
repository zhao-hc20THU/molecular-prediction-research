"""Explicit, development-only training core for an assembled Pass1 snapshot.

Nothing in this module trains at import time.  Every mutating operation is an
explicit function call, accepts an assembly output directory as its only data
source, writes through a temporary directory, and refuses to overwrite a
successful task.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .data_contract import validate_official_development_ids
from .models import (
    CHEMPROP_REQUIRED_VERSION,
    ENDPOINTS,
    FINAL_ENSEMBLE_SEEDS,
    NONINFERIORITY_MARGIN_LOG_UNIT,
    XGBOOST_REQUIRED_VERSION,
    aggregate_seed_predictions,
    assert_shadow_free,
    build_xgboost_regressor,
    chemprop_cli_arguments,
    mae_noninferiority,
    paired_metric_difference_bootstrap,
    xgboost_gpu_config,
)
from .screening import (
    FEATURE_FAMILIES,
    FIXED_SCREENING_SEEDS,
    N_PERMUTATION_REPEATS,
    SCREENING_CONFIG,
    add_matched_group_shadows,
    assign_empirical_states,
    calibrate_grouped_pfi,
    common_reduced_state_table,
    heldout_grouped_permutation_importance,
)
from .splits import make_scaffold_folds


REQUIRED_ASSEMBLY_FILES = (
    "fast_descriptors.npz",
    "e3fp_1024.npz",
    "soap_global.npz",
    "qm_stable.npz",
    "targets.npz",
    "development_table.csv",
    "metadata.json",
    "manifest.json",
)
TARGET_COLUMNS = ("LogD", "KSOL_log10_uM")
E3FP_MINIMUM_FREQUENCY = 0.005
SPEARMAN_ABSOLUTE_THRESHOLD = 0.90
SOAP_VARIANCE_TARGET = 0.95
SOAP_MAX_COMPONENTS = 256
SOAP_PCA_SOLVER = "randomized"
SOAP_PCA_RANDOM_STATE = 20260730
DEVELOPMENT_SCHEMA = "expansionrx_gpu.development_task.v1"


@dataclass(frozen=True)
class DevelopmentAssembly:
    """Strictly aligned feature and target views of one assembly directory."""

    root: Path
    manifest_sha256: str
    table: pd.DataFrame
    model_ids: tuple[str, ...]
    compute_ids: tuple[str, ...]
    split: tuple[str, ...]
    features: pd.DataFrame
    family_by_feature: Mapping[str, str]
    targets: pd.DataFrame

    @property
    def train_mask(self) -> np.ndarray:
        return np.asarray(self.split) == "train"

    @property
    def public_validation_mask(self) -> np.ndarray:
        return np.asarray(self.split) == "public_validation"


@dataclass(frozen=True)
class PreparedFeatureSet:
    """Fold-fitted, transformed feature matrices and screening metadata."""

    train: pd.DataFrame
    evaluation: pd.DataFrame
    group_map: pd.DataFrame
    missing_audit: pd.DataFrame
    preprocessor: "FoldFeaturePreprocessor"


@dataclass(frozen=True)
class ScreeningTaskResult:
    output_dir: Path
    content_hash: str
    endpoint: str
    fold: int
    reused: bool


@dataclass(frozen=True)
class CandidateValidationResult:
    endpoint_results: pd.DataFrame
    requested_drop_groups: tuple[str, ...]
    accepted_drop_groups: tuple[str, ...]
    all_endpoints_noninferior: bool
    content_hash: str


@dataclass(frozen=True)
class FinalXGBoostModel:
    estimator: object
    preprocessor: "FoldFeaturePreprocessor | None"
    endpoint: str
    seed: int
    feature_set: str
    feature_names: tuple[str, ...]
    dropped_groups: tuple[str, ...]
    content_hash: str
    validation_predictions: pd.DataFrame
    best_iteration: int | None


@dataclass(frozen=True)
class ChempropArtifacts:
    output_dir: Path
    content_hash: str
    variant: str
    data_csv: Path
    descriptors_npz: Path
    command: tuple[str, ...]
    required_version: str
    reused: bool


class FoldFeaturePreprocessor:
    """Training-fold-only feature filtering, imputation, PCA, and grouping."""

    def __init__(
        self,
        *,
        e3fp_minimum_frequency: float = E3FP_MINIMUM_FREQUENCY,
        soap_variance_target: float = SOAP_VARIANCE_TARGET,
        soap_max_components: int = SOAP_MAX_COMPONENTS,
        spearman_absolute_threshold: float = SPEARMAN_ABSOLUTE_THRESHOLD,
    ) -> None:
        if not 0.0 <= e3fp_minimum_frequency <= 1.0:
            raise ValueError("e3fp_minimum_frequency must be in [0, 1]")
        if not 0.0 < soap_variance_target <= 1.0:
            raise ValueError("soap_variance_target must be in (0, 1]")
        if soap_max_components < 1:
            raise ValueError("soap_max_components must be positive")
        if not 0.0 < spearman_absolute_threshold < 1.0:
            raise ValueError("spearman_absolute_threshold must be in (0, 1)")
        self.e3fp_minimum_frequency = float(e3fp_minimum_frequency)
        self.soap_variance_target = float(soap_variance_target)
        self.soap_max_components = int(soap_max_components)
        self.spearman_absolute_threshold = float(spearman_absolute_threshold)

    def fit(
        self,
        X_train: pd.DataFrame,
        family_by_feature: Mapping[str, str],
    ) -> "FoldFeaturePreprocessor":
        X = _numeric_frame(X_train)
        family_map = _validate_family_map(X.columns, family_by_feature)
        if len(X) < 2:
            raise ValueError("At least two training rows are required for fold preprocessing")

        self.input_columns_ = tuple(str(column) for column in X.columns)
        self.family_by_input_ = dict(family_map)
        self.medians_: dict[str, float] = {}
        self.kept_input_by_family_: dict[str, tuple[str, ...]] = {}
        self.soap_scaler_: StandardScaler | None = None
        self.soap_pca_: PCA | None = None
        self.soap_component_count_ = 0
        audit_rows: list[dict[str, object]] = []

        for family in FEATURE_FAMILIES:
            columns = [
                feature
                for feature in self.input_columns_
                if family_map[feature] == family
            ]
            if not columns:
                raise ValueError(f"Input contains no {family} features")
            kept: list[str] = []
            for feature in columns:
                values = pd.to_numeric(X[feature], errors="raise")
                finite = np.isfinite(values.to_numpy(dtype=float))
                missing_count = int((~finite).sum())
                finite_values = values.to_numpy(dtype=float)[finite]
                median = (
                    float(np.median(finite_values)) if len(finite_values) else np.nan
                )
                reason = ""
                frequency = np.nan
                if not np.isfinite(median):
                    reason = "all_missing"
                else:
                    self.medians_[feature] = median
                    filled = values.to_numpy(dtype=float).copy()
                    filled[~finite] = median
                    if family == "E3FP":
                        frequency = float(np.mean(filled != 0.0))
                        if frequency < self.e3fp_minimum_frequency:
                            reason = "e3fp_frequency_below_0.005"
                    if not reason and np.all(filled == filled[0]):
                        reason = "constant_after_train_median_imputation"
                status = "drop" if reason else "keep"
                if not reason:
                    kept.append(feature)
                audit_rows.append(
                    {
                        "feature_name": feature,
                        "family": family,
                        "n_train_rows": len(X),
                        "missing_count": missing_count,
                        "missing_fraction": missing_count / len(X),
                        "training_median": median,
                        "e3fp_frequency": frequency,
                        "status": status,
                        "reason": reason,
                    }
                )
            if not kept:
                raise ValueError(f"Fold preprocessing removed every {family} feature")
            self.kept_input_by_family_[family] = tuple(kept)

        soap_columns = self.kept_input_by_family_["SOAP"]
        soap_imputed = self._impute_columns(X, soap_columns)
        self.soap_scaler_ = StandardScaler(with_mean=True, with_std=True)
        soap_scaled = self.soap_scaler_.fit_transform(soap_imputed)
        maximum = min(
            self.soap_max_components,
            soap_scaled.shape[0],
            soap_scaled.shape[1],
        )
        if maximum < 1:
            raise ValueError("SOAP PCA has no available component")
        self.soap_pca_ = PCA(
            n_components=maximum,
            svd_solver=SOAP_PCA_SOLVER,
            random_state=SOAP_PCA_RANDOM_STATE,
        )
        self.soap_pca_.fit(soap_scaled)
        cumulative = np.cumsum(self.soap_pca_.explained_variance_ratio_)
        component_count = int(np.searchsorted(cumulative, self.soap_variance_target) + 1)
        self.soap_component_count_ = min(component_count, maximum)
        self.soap_explained_variance_ = float(
            cumulative[self.soap_component_count_ - 1]
        )
        self.output_columns_by_family_ = {
            family: (
                tuple(
                    f"soap__pc_{index + 1:03d}"
                    for index in range(self.soap_component_count_)
                )
                if family == "SOAP"
                else self.kept_input_by_family_[family]
            )
            for family in FEATURE_FAMILIES
        }
        self.output_family_by_feature_ = {
            feature: family
            for family, features in self.output_columns_by_family_.items()
            for feature in features
        }
        self.missing_audit_ = pd.DataFrame(audit_rows)
        transformed = self.transform(X)
        self.group_map_ = build_within_family_spearman_groups(
            transformed,
            self.output_family_by_feature_,
            absolute_threshold=self.spearman_absolute_threshold,
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "input_columns_"):
            raise RuntimeError("FoldFeaturePreprocessor is not fitted")
        frame = _numeric_frame(X)
        missing = sorted(set(self.input_columns_) - set(frame.columns))
        if missing:
            raise ValueError(f"Feature matrix is missing fitted columns: {missing[:5]}")
        output: list[pd.DataFrame] = []
        for family in FEATURE_FAMILIES:
            columns = self.kept_input_by_family_[family]
            imputed = self._impute_columns(frame, columns)
            if family == "SOAP":
                assert self.soap_scaler_ is not None
                assert self.soap_pca_ is not None
                scaled = self.soap_scaler_.transform(imputed)
                values = self.soap_pca_.transform(scaled)[
                    :, : self.soap_component_count_
                ]
                output.append(
                    pd.DataFrame(
                        values,
                        index=frame.index,
                        columns=self.output_columns_by_family_[family],
                    )
                )
            else:
                output.append(
                    pd.DataFrame(
                        imputed,
                        index=frame.index,
                        columns=columns,
                    )
                )
        result = pd.concat(output, axis=1)
        if not np.isfinite(result.to_numpy(dtype=float)).all():
            raise RuntimeError("Fold transformation produced non-finite values")
        return result

    def fit_transform_pair(
        self,
        X_train: pd.DataFrame,
        X_evaluation: pd.DataFrame,
        family_by_feature: Mapping[str, str],
    ) -> PreparedFeatureSet:
        self.fit(X_train, family_by_feature)
        evaluation = _numeric_frame(X_evaluation)
        evaluation_missing = []
        for feature in self.input_columns_:
            values = evaluation[feature].to_numpy(dtype=float)
            count = int((~np.isfinite(values)).sum())
            evaluation_missing.append(
                {
                    "feature_name": feature,
                    "evaluation_missing_count": count,
                    "evaluation_missing_fraction": count / len(evaluation),
                }
            )
        audit = self.missing_audit_.merge(
            pd.DataFrame(evaluation_missing),
            on="feature_name",
            how="left",
            validate="one_to_one",
        )
        return PreparedFeatureSet(
            train=self.transform(X_train),
            evaluation=self.transform(evaluation),
            group_map=self.group_map_.copy(),
            missing_audit=audit,
            preprocessor=self,
        )

    def _impute_columns(
        self, frame: pd.DataFrame, columns: Sequence[str]
    ) -> np.ndarray:
        values = frame.loc[:, list(columns)].to_numpy(dtype=float, copy=True)
        for index, feature in enumerate(columns):
            missing = ~np.isfinite(values[:, index])
            values[missing, index] = self.medians_[feature]
        return values


def build_within_family_spearman_groups(
    X_train: pd.DataFrame,
    family_by_feature: Mapping[str, str],
    *,
    absolute_threshold: float = SPEARMAN_ABSOLUTE_THRESHOLD,
) -> pd.DataFrame:
    """Complete-link cluster features within family using ``1-|rho_s|``."""
    X = _numeric_frame(X_train)
    family_map = _validate_family_map(X.columns, family_by_feature)
    if not 0.0 < absolute_threshold < 1.0:
        raise ValueError("absolute_threshold must be in (0, 1)")
    rows: list[dict[str, str]] = []
    for family in FEATURE_FAMILIES:
        columns = [
            str(column) for column in X.columns if family_map[str(column)] == family
        ]
        if not columns:
            raise ValueError(f"No transformed {family} features are available")
        if len(columns) == 1:
            labels = np.ones(1, dtype=int)
        else:
            correlation = (
                X.loc[:, columns]
                .corr(method="spearman")
                .to_numpy(dtype=float)
            )
            correlation = np.nan_to_num(correlation, nan=0.0)
            distance = np.clip(1.0 - np.abs(correlation), 0.0, 1.0)
            np.fill_diagonal(distance, 0.0)
            tree = linkage(squareform(distance, checks=False), method="complete")
            labels = fcluster(
                tree,
                t=1.0 - absolute_threshold,
                criterion="distance",
            )
        members_by_label: dict[int, list[str]] = {}
        for column, label in zip(columns, labels, strict=True):
            members_by_label.setdefault(int(label), []).append(column)
        group_id_by_feature: dict[str, str] = {}
        for members in members_by_label.values():
            digest = sha256(
                (family + "\0" + "\0".join(sorted(members))).encode("utf-8")
            ).hexdigest()[:12]
            group_id = f"{family.lower()}__spearman_{digest}"
            group_id_by_feature.update({feature: group_id for feature in members})
        rows.extend(
            {
                "feature_name": feature,
                "family": family,
                "block": family,
                "group_id": group_id_by_feature[feature],
                "group_type": "within_family_abs_spearman_complete_linkage",
            }
            for feature in columns
        )
    return pd.DataFrame(rows)


def load_development_assembly(
    assembly_dir: str | Path,
    *,
    strict_counts: bool = True,
) -> DevelopmentAssembly:
    """Load and strictly align all assembly products by entity and split."""
    root = Path(assembly_dir)
    _reject_forbidden_path(root)
    if not root.is_dir():
        raise ValueError(f"Assembly output is not a directory: {root}")
    _reject_forbidden_path(root.resolve())
    missing = [name for name in REQUIRED_ASSEMBLY_FILES if not (root / name).is_file()]
    if missing:
        raise ValueError(f"Assembly output is incomplete: {missing}")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "expansionrx_gpu.pass1_development_assembly.v1":
        raise ValueError("Assembly manifest schema is invalid")
    recorded_hash = str(manifest.get("manifest_sha256", ""))
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    calculated_hash = sha256(
        json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if not recorded_hash or recorded_hash != calculated_hash:
        raise ValueError("Assembly manifest_sha256 is missing or invalid")
    files = manifest.get("files")
    expected_ledger = set(REQUIRED_ASSEMBLY_FILES) - {"manifest.json"}
    if not isinstance(files, Mapping) or set(files) != expected_ledger:
        raise ValueError("Assembly file ledger is incomplete or has extra entries")
    resolved_root = root.resolve()
    for name, contract in files.items():
        if Path(name).name != name:
            raise ValueError(f"Manifest file entry must be a basename: {name}")
        path = root / name
        if path.is_symlink() or not path.is_file() or path.resolve().parent != resolved_root:
            raise ValueError(f"Manifest file is missing: {name}")
        if (
            not isinstance(contract, Mapping)
            or _sha256_file(path) != str(contract.get("sha256", ""))
            or path.stat().st_size != int(contract.get("size_bytes", -1))
        ):
            raise ValueError(f"Assembly file hash mismatch: {name}")

    fast = _load_npz_matrix(root / "fast_descriptors.npz", require_features=True)
    e3fp = _load_npz_matrix(root / "e3fp_1024.npz")
    soap = _load_npz_matrix(root / "soap_global.npz")
    qm = _load_npz_matrix(root / "qm_stable.npz", require_features=True)
    targets = _load_npz_matrix(
        root / "targets.npz",
        feature_key="target_names",
        require_features=True,
    )
    reference = fast
    for name, archive in (
        ("E3FP", e3fp),
        ("SOAP", soap),
        ("QM", qm),
        ("targets", targets),
    ):
        for key in ("model_ids", "compute_ids", "split"):
            if not np.array_equal(reference[key], archive[key]):
                raise ValueError(f"{name} {key} is not strictly aligned to fast descriptors")
    model_ids = tuple(str(value) for value in reference["model_ids"])
    validate_official_development_ids(
        model_ids,
        tuple(str(value) for value in reference["compute_ids"]),
        tuple(str(value) for value in reference["split"]),
        strict=strict_counts,
    )
    compute_ids = tuple(str(value) for value in reference["compute_ids"])
    split = tuple(str(value) for value in reference["split"])
    if len(set(model_ids)) != len(model_ids) or len(set(compute_ids)) != len(compute_ids):
        raise ValueError("Assembly model_ids and compute_ids must be unique")
    if set(split) != {"train", "public_validation"}:
        raise ValueError("Assembly splits must be exactly train and public_validation")
    if strict_counts:
        counts = pd.Series(split).value_counts().to_dict()
        if counts != {"train": 5326, "public_validation": 2282}:
            raise ValueError(f"Unexpected locked development counts: {counts}")

    fast_names = tuple(str(value) for value in fast["feature_names"])
    if not fast_names or any(
        not name.startswith(("rdkit__", "recon6__")) for name in fast_names
    ):
        raise ValueError("Fast feature names must be rdkit__/recon6__ columns")
    e3fp_names = tuple(
        f"e3fp__{index:04d}" for index in range(e3fp["matrix"].shape[1])
    )
    soap_names = tuple(
        f"soap__{index:04d}" for index in range(soap["matrix"].shape[1])
    )
    qm_names = tuple(f"qm__{value}" for value in qm["feature_names"])
    all_names = (*fast_names, *e3fp_names, *soap_names, *qm_names)
    if len(set(all_names)) != len(all_names):
        raise ValueError("Feature names collide across assembly families")
    matrices = (
        fast["matrix"],
        e3fp["matrix"],
        soap["matrix"],
        qm["matrix"],
    )
    if any(matrix.ndim != 2 or matrix.shape[0] != len(model_ids) for matrix in matrices):
        raise ValueError("Assembly feature matrices must be two-dimensional and row aligned")
    if strict_counts and e3fp["matrix"].shape[1] != 1024:
        raise ValueError("Locked E3FP matrix width must be 1,024")
    if strict_counts and soap["matrix"].shape[1] != 2664:
        raise ValueError("Locked SOAP matrix width must be 2,664")
    feature_matrix = np.concatenate(matrices, axis=1)
    features = pd.DataFrame(feature_matrix, index=model_ids, columns=all_names)
    family_by_feature = {
        **{
            name: "RDKit" if name.startswith("rdkit__") else "RECON6"
            for name in fast_names
        },
        **{name: "E3FP" for name in e3fp_names},
        **{name: "SOAP" for name in soap_names},
        **{name: "QM" for name in qm_names},
    }

    target_names = tuple(str(value) for value in targets["feature_names"])
    if target_names != TARGET_COLUMNS:
        raise ValueError(
            f"Target names must be {TARGET_COLUMNS}, observed {target_names}"
        )
    target_frame = pd.DataFrame(
        targets["matrix"], index=model_ids, columns=TARGET_COLUMNS, dtype=float
    )
    table = pd.read_csv(root / "development_table.csv", dtype={"Molecule Name": str, "compute_id": str})
    required_table = {
        "Molecule Name",
        "compute_id",
        "SMILES",
        "model_split",
        *TARGET_COLUMNS,
    }
    if not required_table.issubset(table):
        raise ValueError(
            f"development_table.csv lacks columns: {sorted(required_table - set(table))}"
        )
    if tuple(table["Molecule Name"].astype(str)) != model_ids:
        raise ValueError("development_table model IDs are not in assembly row order")
    if tuple(table["compute_id"].astype(str)) != compute_ids:
        raise ValueError("development_table compute IDs are not in assembly row order")
    if tuple(table["model_split"].astype(str)) != split:
        raise ValueError("development_table split is not in assembly row order")
    if table["SMILES"].isna().any() or table["SMILES"].astype(str).str.len().eq(0).any():
        raise ValueError("development_table requires a non-empty SMILES for every entity")
    for target in TARGET_COLUMNS:
        table_values = pd.to_numeric(table[target], errors="coerce").to_numpy(dtype=float)
        if not np.allclose(
            table_values,
            target_frame[target].to_numpy(dtype=float),
            equal_nan=True,
            rtol=0.0,
            atol=1e-6,
        ):
            raise ValueError(f"development_table {target} is not aligned to targets.npz")
    table = table.set_index("Molecule Name", drop=False)
    return DevelopmentAssembly(
        root=root.resolve(),
        manifest_sha256=recorded_hash,
        table=table,
        model_ids=model_ids,
        compute_ids=compute_ids,
        split=split,
        features=features,
        family_by_feature=family_by_feature,
        targets=target_frame,
    )


def make_development_folds(
    assembly_dir: str | Path,
    *,
    strict_counts: bool = True,
) -> pd.DataFrame:
    """Create five no-stereochemistry Murcko folds from official train only."""
    assembly = load_development_assembly(assembly_dir, strict_counts=strict_counts)
    train = assembly.table.loc[assembly.train_mask].copy()
    train["KSOL"] = train["KSOL_log10_uM"]
    return make_scaffold_folds(
        train,
        endpoint_columns=("LogD", "KSOL"),
        strict_count=strict_counts,
    )


def prepare_feature_pair(
    assembly: DevelopmentAssembly,
    train_ids: Sequence[str],
    evaluation_ids: Sequence[str],
) -> PreparedFeatureSet:
    """Fit all unsupervised feature operations on ``train_ids`` only."""
    _validate_partition_ids(assembly, train_ids, evaluation_ids)
    preprocessor = FoldFeaturePreprocessor()
    return preprocessor.fit_transform_pair(
        assembly.features.loc[list(train_ids)],
        assembly.features.loc[list(evaluation_ids)],
        assembly.family_by_feature,
    )


def run_screening_fold(
    assembly_dir: str | Path,
    fold_assignments: pd.DataFrame,
    *,
    fold: int,
    endpoint: str,
    output_dir: str | Path,
    estimator_factory: Callable | None = None,
    strict_counts: bool = True,
) -> ScreeningTaskResult:
    """Explicitly fit one fold/endpoint screen and atomically write its PFI.

    Each of five fixed seeds fits an independent matched-shadow model using its
    own deterministic inner early-stopping split, then produces 30 grouped-PFI
    repeats on the untouched outer held-out fold.  No public-validation row
    participates in fold fitting or screening.
    """
    endpoint_name, target_column = _endpoint(endpoint)
    if fold not in range(SCREENING_CONFIG.n_folds):
        raise ValueError("fold must be one of 0..4")
    assembly = load_development_assembly(assembly_dir, strict_counts=strict_counts)
    folds = _validate_fold_assignments(assembly, fold_assignments, strict_counts)
    train_ids = tuple(folds.loc[folds["fold"].ne(fold), "Molecule Name"])
    evaluation_ids = tuple(folds.loc[folds["fold"].eq(fold), "Molecule Name"])
    content = {
        "schema": DEVELOPMENT_SCHEMA,
        "kind": "screening_fold",
        "implementation_sha256": _sha256_file(Path(__file__)),
        "assembly_manifest_sha256": assembly.manifest_sha256,
        "fold": fold,
        "endpoint": endpoint_name,
        "fold_assignment_sha256": _dataframe_hash(folds),
        "screening_config": {
            "folds": SCREENING_CONFIG.n_folds,
            "seeds": list(FIXED_SCREENING_SEEDS),
            "repeats": N_PERMUTATION_REPEATS,
            "inner_early_stopping_fraction": 0.10,
            "inner_split_seeds": list(FIXED_SCREENING_SEEDS),
        },
        "xgboost_configs": {
            str(seed): xgboost_gpu_config(seed) for seed in FIXED_SCREENING_SEEDS
        },
        "estimator_factory": _callable_identity(estimator_factory),
    }
    content_hash = _content_hash(content)
    destination = Path(output_dir)
    reuse = _successful_reuse(destination, content_hash)
    if reuse:
        return ScreeningTaskResult(destination, content_hash, endpoint_name, fold, True)
    temporary = _new_task_directory(destination)
    try:
        _heartbeat(temporary, content_hash, "preprocessing")
        prepared = prepare_feature_pair(assembly, train_ids, evaluation_ids)
        y_train = assembly.targets.loc[list(train_ids), target_column]
        y_evaluation = assembly.targets.loc[list(evaluation_ids), target_column]
        train_observed = y_train.notna().to_numpy()
        evaluation_observed = y_evaluation.notna().to_numpy()
        if train_observed.sum() < 3 or evaluation_observed.sum() < 1:
            raise ValueError(f"Fold {fold}/{endpoint_name} has insufficient observed labels")
        X_outer_train = prepared.train.loc[train_observed]
        X_outer_evaluation = prepared.evaluation.loc[evaluation_observed]
        y_outer_train = y_train.loc[train_observed]
        y_outer_evaluation = y_evaluation.loc[evaluation_observed].to_numpy(dtype=float)
        raw_parts: list[pd.DataFrame] = []
        calibrated_parts: list[pd.DataFrame] = []
        inner_split_parts: list[pd.DataFrame] = []
        model_records: list[dict[str, object]] = []
        screening_group_map: pd.DataFrame | None = None
        shadow_pairs: pd.DataFrame | None = None
        for model_index, seed in enumerate(FIXED_SCREENING_SEEDS, start=1):
            fit_positions, inner_positions = _deterministic_inner_positions(
                len(X_outer_train),
                seed=seed,
                fraction=0.10,
            )
            X_fit = X_outer_train.iloc[fit_positions]
            X_inner = X_outer_train.iloc[inner_positions]
            y_fit = y_outer_train.iloc[fit_positions].to_numpy(dtype=float)
            y_inner = y_outer_train.iloc[inner_positions].to_numpy(dtype=float)
            inner_shadows = add_matched_group_shadows(
                X_fit,
                X_inner,
                prepared.group_map,
                random_state=seed,
                require_all_families=True,
            )
            pfi_shadows = add_matched_group_shadows(
                X_fit,
                X_outer_evaluation,
                prepared.group_map,
                random_state=seed,
                require_all_families=True,
            )
            if list(inner_shadows.train.columns) != list(pfi_shadows.train.columns):
                raise RuntimeError("Inner and outer shadow feature contracts differ")
            if screening_group_map is None:
                screening_group_map = pfi_shadows.group_map.copy()
                shadow_pairs = pfi_shadows.shadow_pairs.copy()
            elif not (
                screening_group_map.equals(pfi_shadows.group_map)
                and shadow_pairs is not None
                and shadow_pairs.equals(pfi_shadows.shadow_pairs)
            ):
                raise RuntimeError("Shadow metadata differs across screening seeds")
            estimator = _make_estimator(
                estimator_factory,
                seed,
                inner_shadows.train.columns,
                variant="screening_shadow",
            )
            _heartbeat(
                temporary,
                content_hash,
                "fitting",
                model_seed=seed,
                completed_models=model_index - 1,
                total_models=len(FIXED_SCREENING_SEEDS),
            )
            _fit_estimator(
                estimator,
                inner_shadows.train,
                y_fit,
                X_evaluation=inner_shadows.evaluation,
                y_evaluation=y_inner,
            )
            best_iteration = _best_iteration(estimator)
            inner_split_parts.append(
                pd.DataFrame(
                    {
                        "seed": seed,
                        "Molecule Name": [
                            *X_outer_train.index[fit_positions].astype(str),
                            *X_outer_train.index[inner_positions].astype(str),
                        ],
                        "inner_role": [
                            *(["fit"] * len(fit_positions)),
                            *(["early_stop"] * len(inner_positions)),
                        ],
                    }
                )
            )
            model_records.append(
                {
                    "seed": seed,
                    "n_inner_fit": len(fit_positions),
                    "n_inner_early_stop": len(inner_positions),
                    "n_outer_pfi": len(y_outer_evaluation),
                    "best_iteration": best_iteration,
                }
            )
            _heartbeat(
                temporary,
                content_hash,
                "permutation_importance",
                model_seed=seed,
                completed_models=model_index - 1,
                total_models=len(FIXED_SCREENING_SEEDS),
            )
            raw = heldout_grouped_permutation_importance(
                estimator,
                pfi_shadows.evaluation,
                y_outer_evaluation,
                pfi_shadows.group_map,
                fold=fold,
                seed=seed,
                n_repeats=N_PERMUTATION_REPEATS,
                endpoint=endpoint_name,
            )
            raw_parts.append(raw)
            calibrated_parts.append(
                calibrate_grouped_pfi(raw, pfi_shadows.shadow_pairs)
            )
            _heartbeat(
                temporary,
                content_hash,
                "permutation_importance",
                model_seed=seed,
                completed_models=model_index,
                total_models=len(FIXED_SCREENING_SEEDS),
            )
        raw_table = pd.concat(raw_parts, ignore_index=True)
        calibrated_table = pd.concat(calibrated_parts, ignore_index=True)
        inner_split_table = pd.concat(inner_split_parts, ignore_index=True)
        model_fit_table = pd.DataFrame(model_records)
        if screening_group_map is None or shadow_pairs is None:
            raise RuntimeError("No screening model was fitted")
        raw_table.to_csv(temporary / "pfi_raw.csv", index=False)
        calibrated_table.to_csv(temporary / "pfi_calibrated.csv", index=False)
        prepared.missing_audit.to_csv(
            temporary / "fold_missing_audit.csv", index=False
        )
        prepared.group_map.to_csv(temporary / "real_group_map.csv", index=False)
        _atomic_json(
            temporary / "fold_preprocessing.json",
            {
                "soap_pca_solver": SOAP_PCA_SOLVER,
                "soap_pca_random_state": SOAP_PCA_RANDOM_STATE,
                "soap_pca_components": prepared.preprocessor.soap_component_count_,
                "soap_pca_explained_variance": (
                    prepared.preprocessor.soap_explained_variance_
                ),
                "soap_pca_variance_target": SOAP_VARIANCE_TARGET,
                "soap_pca_maximum_components": SOAP_MAX_COMPONENTS,
            },
        )
        screening_group_map.to_csv(
            temporary / "screening_group_map_with_shadows.csv", index=False
        )
        shadow_pairs.to_csv(temporary / "shadow_pairs.csv", index=False)
        inner_split_table.to_csv(
            temporary / "inner_early_stopping_split.csv", index=False
        )
        model_fit_table.to_csv(temporary / "model_fit_summary.csv", index=False)
        _atomic_json(temporary / "task.json", {**content, "content_hash": content_hash})
        _atomic_json(
            temporary / "success.json",
            {
                "content_hash": content_hash,
                "status": "success",
                "endpoint": endpoint_name,
                "fold": fold,
                "raw_rows": len(raw_table),
                "calibrated_rows": len(calibrated_table),
                "n_models": len(model_records),
                "model_seeds": list(FIXED_SCREENING_SEEDS),
                "models": model_records,
            },
        )
        _heartbeat(temporary, content_hash, "complete")
        _commit_task_directory(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return ScreeningTaskResult(destination, content_hash, endpoint_name, fold, False)


def summarize_screening_tasks(
    task_dirs: Sequence[str | Path],
    *,
    output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate completed fold tasks into endpoint states and common candidates."""
    if len(task_dirs) != 10:
        raise ValueError("Expected exactly 5 folds x 2 endpoint task directories")
    tables: list[pd.DataFrame] = []
    task_contracts: list[dict[str, object]] = []
    observed: set[tuple[str, int]] = set()
    for directory in task_dirs:
        root = Path(directory)
        success = _read_success(root)
        task = json.loads((root / "task.json").read_text(encoding="utf-8"))
        if success["content_hash"] != task.get("content_hash"):
            raise ValueError(f"Task hash mismatch: {root}")
        key = (str(task["endpoint"]), int(task["fold"]))
        if key in observed:
            raise ValueError(f"Duplicate screening task: {key}")
        observed.add(key)
        tables.append(pd.read_csv(root / "pfi_calibrated.csv"))
        task_contracts.append(task)
    expected = {(endpoint, fold) for endpoint in ENDPOINTS for fold in range(5)}
    if observed != expected:
        raise ValueError(f"Screening task grid is incomplete: {sorted(expected - observed)}")
    assembly_hashes = {
        str(task["assembly_manifest_sha256"]) for task in task_contracts
    }
    if len(assembly_hashes) != 1:
        raise ValueError("Screening tasks do not share one assembly manifest")
    combined = pd.concat(tables, ignore_index=True)
    states = assign_empirical_states(combined)
    candidates = common_reduced_state_table(states)
    if output_dir is not None:
        content = {
            "schema": DEVELOPMENT_SCHEMA,
            "kind": "screening_summary",
            "implementation_sha256": _sha256_file(Path(__file__)),
            "assembly_manifest_sha256": next(iter(assembly_hashes)),
            "task_hashes": sorted(str(task["content_hash"]) for task in task_contracts),
        }
        content_hash = _content_hash(content)
        destination = Path(output_dir)
        if not _successful_reuse(destination, content_hash):
            temporary = _new_task_directory(destination)
            try:
                combined.to_csv(temporary / "pfi_calibrated_all.csv", index=False)
                states.to_csv(temporary / "endpoint_states.csv", index=False)
                candidates.to_csv(
                    temporary / "common_candidate_groups.csv", index=False
                )
                _atomic_json(
                    temporary / "task.json", {**content, "content_hash": content_hash}
                )
                _atomic_json(
                    temporary / "success.json",
                    {"content_hash": content_hash, "status": "success"},
                )
                _commit_task_directory(temporary, destination)
            except BaseException:
                shutil.rmtree(temporary, ignore_errors=True)
                raise
    return states, candidates


def candidate_drop_groups_from_states(
    endpoint_states: pd.DataFrame,
) -> tuple[str, ...]:
    """Return only groups assigned ``drop`` by both endpoint state tables."""
    table = common_reduced_state_table(endpoint_states)
    return tuple(
        table.loc[table["common_state"].eq("drop"), "group_id"].astype(str)
    )


def validate_common_drop_states_on_public_validation(
    assembly_dir: str | Path,
    endpoint_states: pd.DataFrame,
    *,
    estimator_factory: Callable | None = None,
    strict_counts: bool = True,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
) -> CandidateValidationResult:
    """Enforce the both-endpoints-drop rule before public-validation gating."""
    candidates = candidate_drop_groups_from_states(endpoint_states)
    return validate_candidate_drop_on_public_validation(
        assembly_dir,
        candidates,
        estimator_factory=estimator_factory,
        strict_counts=strict_counts,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
    )


def validate_candidate_drop_on_public_validation(
    assembly_dir: str | Path,
    candidate_drop_groups: Sequence[str],
    *,
    estimator_factory: Callable | None = None,
    strict_counts: bool = True,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
) -> CandidateValidationResult:
    """Retrain full/drop candidates and apply paired-bootstrap MAE UCB rules.

    A candidate set is accepted only when both endpoints' upper confidence
    bounds for ``MAE_drop - MAE_full`` are at most 0.05 log unit.  On any
    failure the returned accepted set is empty, so no candidate is deleted.
    """
    assembly = load_development_assembly(assembly_dir, strict_counts=strict_counts)
    train_ids = tuple(np.asarray(assembly.model_ids)[assembly.train_mask])
    validation_ids = tuple(
        np.asarray(assembly.model_ids)[assembly.public_validation_mask]
    )
    prepared = prepare_feature_pair(assembly, train_ids, validation_ids)
    requested = tuple(dict.fromkeys(str(group) for group in candidate_drop_groups))
    content_hash = _content_hash(
        {
            "schema": DEVELOPMENT_SCHEMA,
            "kind": "candidate_drop_public_validation",
            "implementation_sha256": _sha256_file(Path(__file__)),
            "assembly_manifest_sha256": assembly.manifest_sha256,
            "candidate_drop_groups": list(requested),
            "seeds": list(FINAL_ENSEMBLE_SEEDS),
            "n_bootstrap": n_bootstrap,
            "confidence": confidence,
            "margin": NONINFERIORITY_MARGIN_LOG_UNIT,
            "xgboost_config": xgboost_gpu_config(FINAL_ENSEMBLE_SEEDS[0]),
            "iteration_selection": {
                "source": "official_train_inner_10pct",
                "refit": "all_observed_official_train",
                "public_validation_used_for_early_stopping": False,
            },
            "estimator_factory": _callable_identity(estimator_factory),
        }
    )
    known_groups = set(prepared.group_map["group_id"].astype(str))
    unknown = sorted(set(requested) - known_groups)
    if unknown:
        # Fold-local correlation groups are intentionally conservative.  A
        # group may be deleted only if the exact member-set hash also exists
        # after regrouping on all 5,326 official-train rows.  Any merge/split
        # instability converts the whole proposed deletion to a safe no-drop
        # result rather than attempting an ambiguous fold-to-full translation.
        return CandidateValidationResult(
            endpoint_results=pd.DataFrame(
                [
                    {
                        "endpoint": endpoint_name,
                        "full_mae": np.nan,
                        "candidate_drop_mae": np.nan,
                        "mae_difference": np.nan,
                        "paired_bootstrap_lower": np.nan,
                        "paired_bootstrap_upper": np.nan,
                        "margin_log_unit": NONINFERIORITY_MARGIN_LOG_UNIT,
                        "noninferior": False,
                        "n_public_validation": 0,
                        "public_validation_used_for_early_stopping": False,
                        "rejection_reason": (
                            "fold_group_membership_not_stable_in_full_train"
                        ),
                        "unstable_group_ids": ";".join(unknown),
                    }
                    for endpoint_name in ENDPOINTS
                ]
            ),
            requested_drop_groups=requested,
            accepted_drop_groups=(),
            all_endpoints_noninferior=False,
            content_hash=content_hash,
        )
    reduced_features = _features_after_group_drop(
        prepared.group_map, prepared.train.columns, requested
    )
    if not reduced_features:
        raise ValueError("Candidate drop would remove every engineered feature")
    assert_shadow_free(prepared.train.columns)
    assert_shadow_free(reduced_features)

    rows: list[dict[str, object]] = []
    all_pass = True
    for endpoint_name, target_column in zip(ENDPOINTS, TARGET_COLUMNS, strict=True):
        y_train = assembly.targets.loc[list(train_ids), target_column]
        y_validation = assembly.targets.loc[list(validation_ids), target_column]
        train_observed = y_train.notna().to_numpy()
        validation_observed = y_validation.notna().to_numpy()
        if train_observed.sum() < 2 or validation_observed.sum() < 2:
            raise ValueError(f"Insufficient observed {endpoint_name} labels")
        full_predictions: dict[int, np.ndarray] = {}
        reduced_predictions: dict[int, np.ndarray] = {}
        full_selected_iterations: dict[int, int | None] = {}
        reduced_selected_iterations: dict[int, int | None] = {}
        for seed in FINAL_ENSEMBLE_SEEDS:
            observed_train = prepared.train.loc[train_observed]
            observed_target = y_train.loc[train_observed].to_numpy(dtype=float)
            fit_positions, inner_positions = _deterministic_inner_positions(
                len(observed_train), seed=seed, fraction=0.10
            )
            full, full_iteration = _fit_with_inner_selected_refit(
                estimator_factory,
                seed,
                prepared.train.columns,
                variant="xgboost_full_public_validation",
                X_train=observed_train,
                y_train=observed_target,
                fit_positions=fit_positions,
                inner_positions=inner_positions,
            )
            reduced, reduced_iteration = _fit_with_inner_selected_refit(
                estimator_factory,
                seed,
                reduced_features,
                variant="xgboost_candidate_drop_public_validation",
                X_train=observed_train.loc[:, list(reduced_features)],
                y_train=observed_target,
                fit_positions=fit_positions,
                inner_positions=inner_positions,
            )
            full_selected_iterations[seed] = full_iteration
            reduced_selected_iterations[seed] = reduced_iteration
            full_predictions[seed] = np.asarray(
                full.predict(prepared.evaluation.loc[validation_observed]),
                dtype=float,
            )
            reduced_predictions[seed] = np.asarray(
                reduced.predict(
                    prepared.evaluation.loc[validation_observed, list(reduced_features)]
                ),
                dtype=float,
            )
        full_ensemble = aggregate_seed_predictions(full_predictions)
        reduced_ensemble = aggregate_seed_predictions(reduced_predictions)
        actual = y_validation.loc[validation_observed].to_numpy(dtype=float)
        interval = paired_metric_difference_bootstrap(
            actual,
            reduced_ensemble,
            full_ensemble,
            n_bootstrap=n_bootstrap,
            confidence=confidence,
            seed=FINAL_ENSEMBLE_SEEDS[0],
        )
        reduced_mae = float(np.mean(np.abs(actual - reduced_ensemble)))
        full_mae = float(np.mean(np.abs(actual - full_ensemble)))
        decision = mae_noninferiority(
            reduced_mae,
            full_mae,
            upper_confidence_bound=interval.upper,
            margin=NONINFERIORITY_MARGIN_LOG_UNIT,
        )
        all_pass = all_pass and decision.is_noninferior
        rows.append(
            {
                "endpoint": endpoint_name,
                "full_mae": full_mae,
                "candidate_drop_mae": reduced_mae,
                "mae_difference": decision.difference,
                "paired_bootstrap_lower": interval.lower,
                "paired_bootstrap_upper": interval.upper,
                "margin_log_unit": decision.margin,
                "noninferior": decision.is_noninferior,
                "n_public_validation": len(actual),
                "public_validation_used_for_early_stopping": False,
                "inner_early_stopping_fraction": 0.10,
                "full_selected_iterations": json.dumps(
                    full_selected_iterations, sort_keys=True
                ),
                "candidate_selected_iterations": json.dumps(
                    reduced_selected_iterations, sort_keys=True
                ),
            }
        )
    return CandidateValidationResult(
        endpoint_results=pd.DataFrame(rows),
        requested_drop_groups=requested,
        accepted_drop_groups=requested if all_pass else (),
        all_endpoints_noninferior=bool(all_pass),
        content_hash=content_hash,
    )


def fit_final_xgboost(
    assembly_dir: str | Path,
    *,
    endpoint: str,
    seed: int,
    feature_set: str,
    reduced_drop_groups: Sequence[str] = (),
    estimator_factory: Callable | None = None,
    strict_counts: bool = True,
) -> FinalXGBoostModel:
    """Fit one official-train, shadow-free final XGBoost member."""
    endpoint_name, target_column = _endpoint(endpoint)
    if seed not in FINAL_ENSEMBLE_SEEDS:
        raise ValueError(f"seed must be one of {FINAL_ENSEMBLE_SEEDS}")
    if feature_set not in {"full", "reduced"}:
        raise ValueError("feature_set must be full or reduced")
    assembly = load_development_assembly(assembly_dir, strict_counts=strict_counts)
    train_ids = tuple(np.asarray(assembly.model_ids)[assembly.train_mask])
    validation_ids = tuple(
        np.asarray(assembly.model_ids)[assembly.public_validation_mask]
    )
    prepared = prepare_feature_pair(assembly, train_ids, validation_ids)
    preprocessor = prepared.preprocessor
    X_train = prepared.train
    X_validation = prepared.evaluation
    drops = (
        tuple(dict.fromkeys(str(value) for value in reduced_drop_groups))
        if feature_set == "reduced"
        else ()
    )
    features = _features_after_group_drop(
        preprocessor.group_map_, X_train.columns, drops
    )
    assert_shadow_free(features)
    y = assembly.targets.loc[list(train_ids), target_column]
    y_validation = assembly.targets.loc[list(validation_ids), target_column]
    observed = y.notna().to_numpy()
    validation_observed = y_validation.notna().to_numpy()
    if observed.sum() < 2 or validation_observed.sum() < 1:
        raise ValueError(f"Insufficient observed {endpoint_name} labels")
    observed_train = X_train.loc[observed, list(features)]
    observed_target = y.loc[observed].to_numpy(dtype=float)
    fit_positions, inner_positions = _deterministic_inner_positions(
        len(observed_train), seed=seed, fraction=0.10
    )
    estimator, selected_iteration = _fit_with_inner_selected_refit(
        estimator_factory,
        seed,
        features,
        variant=f"xgboost_{feature_set}_final",
        X_train=observed_train,
        y_train=observed_target,
        fit_positions=fit_positions,
        inner_positions=inner_positions,
    )
    validation_prediction = np.asarray(
        estimator.predict(X_validation.loc[:, list(features)]), dtype=float
    )
    validation_prediction_table = pd.DataFrame(
        {
            "Molecule Name": validation_ids,
            "endpoint": endpoint_name,
            "target": y_validation.to_numpy(dtype=float),
            "prediction": validation_prediction,
            "target_observed": validation_observed,
        }
    )
    return FinalXGBoostModel(
        estimator=estimator,
        preprocessor=preprocessor,
        endpoint=endpoint_name,
        seed=seed,
        feature_set=feature_set,
        feature_names=features,
        dropped_groups=drops,
        content_hash=_content_hash(
            {
                "schema": DEVELOPMENT_SCHEMA,
                "kind": "final_xgboost",
                "implementation_sha256": _sha256_file(Path(__file__)),
                "assembly_manifest_sha256": assembly.manifest_sha256,
                "endpoint": endpoint_name,
                "seed": seed,
                "feature_set": feature_set,
                "drop_groups": list(drops),
                "xgboost_config": xgboost_gpu_config(seed),
                "iteration_selection": {
                    "source": "official_train_inner_10pct",
                    "refit": "all_observed_official_train",
                    "public_validation_used_for_early_stopping": False,
                },
                "estimator_factory": _callable_identity(estimator_factory),
            }
        ),
        validation_predictions=validation_prediction_table,
        best_iteration=selected_iteration,
    )


def fit_morgan_baseline(
    assembly_dir: str | Path,
    *,
    endpoint: str,
    seed: int,
    estimator_factory: Callable | None = None,
    fingerprint_builder: Callable[[Sequence[str]], np.ndarray] | None = None,
    strict_counts: bool = True,
) -> FinalXGBoostModel:
    """Fit an independent Morgan baseline; Morgan never enters five-family PFI."""
    endpoint_name, target_column = _endpoint(endpoint)
    if seed not in FINAL_ENSEMBLE_SEEDS:
        raise ValueError(f"seed must be one of {FINAL_ENSEMBLE_SEEDS}")
    assembly = load_development_assembly(assembly_dir, strict_counts=strict_counts)
    train = assembly.table.loc[assembly.train_mask]
    validation = assembly.table.loc[assembly.public_validation_mask]
    builder = fingerprint_builder or _rdkit_morgan_matrix
    matrix = np.asarray(builder(tuple(train["SMILES"].astype(str))), dtype=float)
    validation_matrix = np.asarray(
        builder(tuple(validation["SMILES"].astype(str))), dtype=float
    )
    if matrix.ndim != 2 or matrix.shape[0] != len(train):
        raise ValueError("Morgan builder must return (n_molecules, n_bits)")
    if not np.isfinite(matrix).all() or matrix.shape[1] < 1:
        raise ValueError("Morgan matrix must be non-empty and finite")
    if validation_matrix.shape != (len(validation), matrix.shape[1]):
        raise ValueError("Morgan validation matrix width differs from training")
    if not np.isfinite(validation_matrix).all():
        raise ValueError("Morgan validation matrix must be finite")
    names = tuple(f"morgan__{index:04d}" for index in range(matrix.shape[1]))
    assert_shadow_free(names)
    y = assembly.targets.loc[train.index, target_column]
    y_validation = assembly.targets.loc[validation.index, target_column]
    observed = y.notna().to_numpy()
    validation_observed = y_validation.notna().to_numpy()
    if observed.sum() < 2 or validation_observed.sum() < 1:
        raise ValueError(f"Insufficient observed {endpoint_name} labels")
    observed_matrix = matrix[observed]
    observed_target = y.loc[observed].to_numpy(dtype=float)
    fit_positions, inner_positions = _deterministic_inner_positions(
        len(observed_matrix), seed=seed, fraction=0.10
    )
    estimator, selected_iteration = _fit_with_inner_selected_refit(
        estimator_factory,
        seed,
        names,
        variant="morgan_baseline",
        X_train=observed_matrix,
        y_train=observed_target,
        fit_positions=fit_positions,
        inner_positions=inner_positions,
    )
    validation_prediction = np.asarray(
        estimator.predict(validation_matrix), dtype=float
    )
    validation_prediction_table = pd.DataFrame(
        {
            "Molecule Name": tuple(validation.index.astype(str)),
            "endpoint": endpoint_name,
            "target": y_validation.to_numpy(dtype=float),
            "prediction": validation_prediction,
            "target_observed": validation_observed,
        }
    )
    return FinalXGBoostModel(
        estimator=estimator,
        preprocessor=None,
        endpoint=endpoint_name,
        seed=seed,
        feature_set="morgan_baseline",
        feature_names=names,
        dropped_groups=(),
        content_hash=_content_hash(
            {
                "schema": DEVELOPMENT_SCHEMA,
                "kind": "morgan_baseline",
                "implementation_sha256": _sha256_file(Path(__file__)),
                "assembly_manifest_sha256": assembly.manifest_sha256,
                "endpoint": endpoint_name,
                "seed": seed,
                "xgboost_config": xgboost_gpu_config(seed),
                "iteration_selection": {
                    "source": "official_train_inner_10pct",
                    "refit": "all_observed_official_train",
                    "public_validation_used_for_early_stopping": False,
                },
                "estimator_factory": _callable_identity(estimator_factory),
                "fingerprint_builder": _callable_identity(fingerprint_builder),
            }
        ),
        validation_predictions=validation_prediction_table,
        best_iteration=selected_iteration,
    )


def prepare_chemprop_artifacts(
    assembly_dir: str | Path,
    output_dir: str | Path,
    *,
    variant: str,
    seed: int,
    reduced_drop_groups: Sequence[str] = (),
    strict_counts: bool = True,
) -> ChempropArtifacts:
    """Write graph+descriptor Chemprop inputs and a command; never execute it."""
    if variant not in {"full", "reduced"}:
        raise ValueError("variant must be full or reduced")
    if seed not in FINAL_ENSEMBLE_SEEDS:
        raise ValueError(f"seed must be one of {FINAL_ENSEMBLE_SEEDS}")
    assembly = load_development_assembly(assembly_dir, strict_counts=strict_counts)
    drops = (
        tuple(dict.fromkeys(str(value) for value in reduced_drop_groups))
        if variant == "reduced"
        else ()
    )
    content = {
        "schema": DEVELOPMENT_SCHEMA,
        "kind": "chemprop_artifacts",
        "implementation_sha256": _sha256_file(Path(__file__)),
        "assembly_manifest_sha256": assembly.manifest_sha256,
        "variant": variant,
        "seed": seed,
        "drop_groups": list(drops),
        "required_chemprop_version": CHEMPROP_REQUIRED_VERSION,
        "split_policy": {
            "official_train": "deterministic_90pct_fit_10pct_early_stop",
            "post_challenge": "test_only_not_early_stopping",
            "split_seed": seed,
        },
    }
    content_hash = _content_hash(content)
    destination = Path(output_dir)
    if _successful_reuse(destination, content_hash):
        command_data = json.loads(
            (destination / "chemprop_command.json").read_text(encoding="utf-8")
        )
        return ChempropArtifacts(
            destination,
            content_hash,
            variant,
            destination / "chemprop_data.csv",
            destination / "descriptors.npz",
            tuple(command_data["argv"]),
            CHEMPROP_REQUIRED_VERSION,
            True,
        )
    temporary = _new_task_directory(destination)
    try:
        train_ids = tuple(np.asarray(assembly.model_ids)[assembly.train_mask])
        validation_ids = tuple(
            np.asarray(assembly.model_ids)[assembly.public_validation_mask]
        )
        prepared = prepare_feature_pair(assembly, train_ids, validation_ids)
        features = _features_after_group_drop(
            prepared.group_map, prepared.train.columns, drops
        )
        assert_shadow_free(features)
        descriptors = pd.DataFrame(
            index=assembly.model_ids,
            columns=features,
            dtype=float,
        )
        descriptors.loc[list(train_ids)] = prepared.train.loc[
            list(train_ids), list(features)
        ].to_numpy()
        descriptors.loc[list(validation_ids)] = prepared.evaluation.loc[
            list(validation_ids), list(features)
        ].to_numpy()
        if not np.isfinite(descriptors.to_numpy(dtype=float)).all():
            raise RuntimeError("Chemprop descriptor matrix is not finite")
        data = assembly.table.loc[
            :, ["Molecule Name", "SMILES", "LogD", "KSOL_log10_uM", "model_split"]
        ].copy()
        data = data.rename(columns={"KSOL_log10_uM": "KSOL"})
        data["split"] = data["model_split"].map(
            {"train": "train", "public_validation": "test"}
        )
        fit_positions, inner_positions = _deterministic_inner_positions(
            len(train_ids), seed=seed, fraction=0.10
        )
        del fit_positions
        inner_ids = {str(train_ids[index]) for index in inner_positions}
        data.loc[data["Molecule Name"].astype(str).isin(inner_ids), "split"] = "val"
        split_counts = {
            str(name): int(count)
            for name, count in data["split"].value_counts().sort_index().items()
        }
        if (
            split_counts.get("train", 0) + split_counts.get("val", 0)
            != len(train_ids)
            or split_counts.get("test", 0) != len(validation_ids)
        ):
            raise RuntimeError("Chemprop split roles do not match ExpansionRx roles")
        data = data.drop(columns=["model_split"])
        data.to_csv(temporary / "chemprop_data.csv", index=False)
        np.savez_compressed(
            temporary / "descriptors.npz",
            descriptors.to_numpy(dtype=np.float32),
        )
        public_validation_data = data.loc[
            data["Molecule Name"].astype(str).isin(set(validation_ids)),
            ["Molecule Name", "SMILES"],
        ].copy()
        if tuple(public_validation_data["Molecule Name"].astype(str)) != validation_ids:
            raise RuntimeError(
                "Chemprop public-validation rows are not aligned to the assembly"
            )
        public_validation_descriptors = descriptors.loc[
            list(validation_ids), list(features)
        ].to_numpy(dtype=np.float32)
        if public_validation_descriptors.shape != (
            len(validation_ids),
            len(features),
        ):
            raise RuntimeError(
                "Chemprop public-validation descriptor shape is invalid"
            )
        if not np.isfinite(public_validation_descriptors).all():
            raise RuntimeError(
                "Chemprop public-validation descriptor matrix is not finite"
            )
        public_validation_data.to_csv(
            temporary / "public_validation_data.csv", index=False
        )
        np.savez_compressed(
            temporary / "public_validation_descriptors.npz",
            public_validation_descriptors,
        )
        final_data = destination.resolve() / "chemprop_data.csv"
        final_descriptors = destination.resolve() / "descriptors.npz"
        final_model_dir = destination.resolve() / "model"
        command = (
            "chemprop",
            "train",
            "--data-path",
            str(final_data),
            "--descriptors-path",
            str(final_descriptors),
            "--no-descriptor-scaling",
            "--output-dir",
            str(final_model_dir),
            "--splits-column",
            "split",
            "--accelerator",
            "gpu",
            "--devices",
            "1",
            "--num-workers",
            "0",
            *chemprop_cli_arguments(seed, feature_names=features),
        )
        _atomic_json(
            temporary / "chemprop_command.json",
            {
                "required_chemprop_version": CHEMPROP_REQUIRED_VERSION,
                "preflight_argv": [
                    "python3",
                    "-c",
                    (
                        "import importlib.metadata as m; "
                        f"assert m.version('chemprop') == '{CHEMPROP_REQUIRED_VERSION}'"
                    ),
                ],
                "argv": list(command),
                "execution": "not_started",
                "graph_input": "SMILES",
                "descriptor_scaling": "disabled_preprocessed_by_official_train_fitted_artifact",
                "descriptor_feature_count": len(features),
                "split_counts": split_counts,
                "post_challenge_role": "test_only_not_early_stopping",
                "public_validation_data_filename": "public_validation_data.csv",
                "public_validation_descriptors_filename": (
                    "public_validation_descriptors.npz"
                ),
                "public_validation_count": len(validation_ids),
                "target_scale": {
                    "LogD": "identity",
                    "KSOL": "log10(micromolar)",
                },
            },
        )
        pd.DataFrame(
            {
                "feature_name": features,
                "family": [prepared.preprocessor.output_family_by_feature_[value] for value in features],
            }
        ).to_csv(temporary / "descriptor_features.csv", index=False)
        # The development-fitted transform is part of the frozen route.  It is
        # required later to transform the 2,282 refit rows and the feature-only
        # 69-molecule cohort without refitting PCA, filtering, or grouping.
        joblib.dump(
            prepared.preprocessor,
            temporary / "preprocessor.joblib",
            compress=3,
        )
        _atomic_json(temporary / "task.json", {**content, "content_hash": content_hash})
        _atomic_json(
            temporary / "success.json",
            {
                "content_hash": content_hash,
                "status": "success",
                "execution": "not_started",
            },
        )
        _commit_task_directory(temporary, destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return ChempropArtifacts(
        destination,
        content_hash,
        variant,
        destination / "chemprop_data.csv",
        destination / "descriptors.npz",
        command,
        CHEMPROP_REQUIRED_VERSION,
        False,
    )


def _load_npz_matrix(
    path: Path,
    *,
    feature_key: str = "feature_names",
    require_features: bool = False,
) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        required = {"matrix", "model_ids", "compute_ids", "split"}
        if require_features:
            required.add(feature_key)
        missing = required - set(archive.files)
        if missing:
            raise ValueError(f"{path.name} lacks NPZ keys: {sorted(missing)}")
        result = {key: np.asarray(archive[key]) for key in required}
    matrix = np.asarray(result["matrix"])
    if matrix.ndim != 2:
        raise ValueError(f"{path.name} matrix must be two-dimensional")
    if require_features:
        names = np.asarray(result[feature_key])
        if names.ndim != 1 or len(names) != matrix.shape[1]:
            raise ValueError(f"{path.name} feature-name width mismatch")
        result["feature_names"] = names
        if feature_key != "feature_names":
            result.pop(feature_key, None)
    return result


def _numeric_frame(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Features must be a pandas DataFrame")
    if X.columns.has_duplicates:
        raise ValueError("Feature columns must be unique")
    result = X.copy()
    for column in result:
        result[column] = pd.to_numeric(result[column], errors="raise")
    return result


def _validate_family_map(
    columns: Sequence[object],
    family_by_feature: Mapping[str, str],
) -> dict[str, str]:
    names = tuple(str(column) for column in columns)
    if set(names) != set(str(value) for value in family_by_feature):
        raise ValueError("family_by_feature must cover every feature exactly")
    result = {name: str(family_by_feature[name]) for name in names}
    invalid = sorted(set(result.values()) - set(FEATURE_FAMILIES))
    if invalid:
        raise ValueError(f"Unsupported feature families: {invalid}")
    return result


def _validate_partition_ids(
    assembly: DevelopmentAssembly,
    train_ids: Sequence[str],
    evaluation_ids: Sequence[str],
) -> None:
    train = tuple(str(value) for value in train_ids)
    evaluation = tuple(str(value) for value in evaluation_ids)
    if not train or not evaluation:
        raise ValueError("Training and evaluation partitions must be non-empty")
    if len(set(train)) != len(train) or len(set(evaluation)) != len(evaluation):
        raise ValueError("Partition IDs must be unique")
    if set(train).intersection(evaluation):
        raise ValueError("Training and evaluation partitions overlap")
    known = set(assembly.model_ids)
    unknown = sorted((set(train) | set(evaluation)) - known)
    if unknown:
        raise ValueError(f"Partition contains unknown IDs: {unknown[:5]}")


def _validate_fold_assignments(
    assembly: DevelopmentAssembly,
    fold_assignments: pd.DataFrame,
    strict_counts: bool,
) -> pd.DataFrame:
    if not isinstance(fold_assignments, pd.DataFrame):
        raise TypeError("fold_assignments must be a pandas DataFrame")
    required = {"Molecule Name", "fold"}
    if not required.issubset(fold_assignments):
        raise ValueError(f"fold_assignments lacks columns: {sorted(required - set(fold_assignments))}")
    folds = fold_assignments.loc[:, ["Molecule Name", "fold"]].copy()
    folds["Molecule Name"] = folds["Molecule Name"].astype(str)
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    if folds["Molecule Name"].duplicated().any():
        raise ValueError("fold_assignments molecule IDs must be unique")
    train_ids = set(np.asarray(assembly.model_ids)[assembly.train_mask])
    if set(folds["Molecule Name"]) != train_ids:
        raise ValueError("fold_assignments must contain official train IDs only and exactly")
    if set(folds["fold"]) != set(range(5)):
        raise ValueError("fold_assignments must contain all five folds")
    if strict_counts and len(folds) != 5326:
        raise ValueError("fold_assignments must contain 5,326 official train records")
    return folds.sort_values("Molecule Name", kind="stable").reset_index(drop=True)


def _endpoint(endpoint: str) -> tuple[str, str]:
    normalized = str(endpoint)
    if normalized == "LogD":
        return "LogD", "LogD"
    if normalized in {"KSOL", "KSOL_log10_uM"}:
        return "KSOL", "KSOL_log10_uM"
    raise ValueError("endpoint must be LogD or KSOL")


def _features_after_group_drop(
    group_map: pd.DataFrame,
    feature_names: Sequence[object],
    drop_groups: Sequence[str],
) -> tuple[str, ...]:
    if not {"feature_name", "group_id"}.issubset(group_map):
        raise ValueError("group_map must contain feature_name and group_id")
    drops = set(str(value) for value in drop_groups)
    known = set(group_map["group_id"].astype(str))
    unknown = sorted(drops - known)
    if unknown:
        raise ValueError(f"Unknown drop groups: {unknown[:5]}")
    dropped_features = set(
        group_map.loc[
            group_map["group_id"].astype(str).isin(drops), "feature_name"
        ].astype(str)
    )
    result = tuple(
        str(feature)
        for feature in feature_names
        if str(feature) not in dropped_features
    )
    assert_shadow_free(result)
    return result


def _fit_estimator(
    estimator,
    X_train,
    y_train,
    *,
    X_evaluation,
    y_evaluation,
):
    """Fit with an eval set exactly when the estimator enables early stopping."""
    if hasattr(estimator, "get_params"):
        try:
            parameters = estimator.get_params(deep=False)
        except TypeError:
            parameters = estimator.get_params()
    else:
        parameters = {}
    early_stopping = parameters.get("early_stopping_rounds")
    if early_stopping is None or int(early_stopping) <= 0:
        return estimator.fit(X_train, y_train)
    if X_evaluation is None or y_evaluation is None or len(y_evaluation) < 1:
        raise ValueError("An observed evaluation set is required for early stopping")
    fit_kwargs: dict[str, object] = {
        "eval_set": [(X_evaluation, y_evaluation)],
    }
    try:
        fit_parameters = inspect.signature(estimator.fit).parameters
    except (TypeError, ValueError):
        fit_parameters = {}
    if "verbose" in fit_parameters:
        fit_kwargs["verbose"] = False
    return estimator.fit(X_train, y_train, **fit_kwargs)


def _fit_with_inner_selected_refit(
    estimator_factory: Callable | None,
    seed: int,
    feature_names: Sequence[object],
    *,
    variant: str,
    X_train,
    y_train,
    fit_positions: np.ndarray,
    inner_positions: np.ndarray,
):
    """Select tree count inside official train, then refit on all its rows.

    The public post-challenge split is deliberately absent from this API.
    Estimators without early stopping are simply fitted once on all official
    training rows.  An early-stopping estimator must support ``set_params`` so
    the selected tree count can be frozen for the all-row refit.
    """

    selector = _make_estimator(
        estimator_factory,
        seed,
        feature_names,
        variant=f"{variant}_inner_selector",
    )
    if hasattr(selector, "get_params"):
        try:
            parameters = selector.get_params(deep=False)
        except TypeError:
            parameters = selector.get_params()
    else:
        parameters = {}
    early_stopping = parameters.get("early_stopping_rounds")
    if early_stopping is None or int(early_stopping) <= 0:
        _fit_estimator(
            selector,
            X_train,
            y_train,
            X_evaluation=None,
            y_evaluation=None,
        )
        return selector, None

    def take_rows(values, positions: np.ndarray):
        if hasattr(values, "iloc"):
            return values.iloc[positions]
        return np.asarray(values)[positions]

    _fit_estimator(
        selector,
        take_rows(X_train, fit_positions),
        take_rows(y_train, fit_positions),
        X_evaluation=take_rows(X_train, inner_positions),
        y_evaluation=take_rows(y_train, inner_positions),
    )
    selected_iteration = _best_iteration(selector)
    if selected_iteration is None:
        raise RuntimeError("Early stopping did not expose a selected iteration")

    estimator = _make_estimator(
        estimator_factory,
        seed,
        feature_names,
        variant=f"{variant}_all_train_refit",
    )
    if not hasattr(estimator, "set_params"):
        raise TypeError(
            "An early-stopping estimator must support set_params for all-train refit"
        )
    estimator.set_params(
        n_estimators=selected_iteration + 1,
        early_stopping_rounds=None,
    )
    _fit_estimator(
        estimator,
        X_train,
        y_train,
        X_evaluation=None,
        y_evaluation=None,
    )
    return estimator, selected_iteration


def _deterministic_inner_positions(
    n_rows: int,
    *,
    seed: int,
    fraction: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Return disjoint fit/early-stop positions from one outer-training set."""
    if n_rows < 3:
        raise ValueError("At least three observed outer-training rows are required")
    if not 0.0 < fraction < 1.0:
        raise ValueError("fraction must be in (0, 1)")
    n_inner = max(1, int(np.ceil(n_rows * fraction)))
    n_inner = min(n_inner, n_rows - 2)
    order = np.random.default_rng(seed).permutation(n_rows)
    inner = np.sort(order[:n_inner])
    fit = np.sort(order[n_inner:])
    if len(fit) < 2 or len(inner) < 1:
        raise RuntimeError("Invalid deterministic inner early-stopping split")
    if np.intersect1d(fit, inner).size or len(fit) + len(inner) != n_rows:
        raise RuntimeError("Inner early-stopping split is not a partition")
    return fit, inner


def _best_iteration(estimator) -> int | None:
    """Safely expose a fitted estimator's early-stopping iteration."""
    try:
        value = getattr(estimator, "best_iteration")
    except (AttributeError, RuntimeError, ValueError):
        return None
    if value is None or not isinstance(value, (int, np.integer)):
        return None
    parsed = int(value)
    return parsed if parsed >= 0 else None


def _make_estimator(
    factory: Callable | None,
    seed: int,
    feature_names: Sequence[object],
    *,
    variant: str,
):
    names = assert_shadow_free(feature_names) if "shadow" not in variant else tuple(
        str(value) for value in feature_names
    )
    if factory is None:
        if "shadow" in variant:
            try:
                import xgboost
            except ImportError as error:
                raise ImportError(
                    "Screening requires the optional boost dependency "
                    f"(xgboost=={XGBOOST_REQUIRED_VERSION})"
                ) from error
            if xgboost.__version__ != XGBOOST_REQUIRED_VERSION:
                raise RuntimeError(
                    f"Expected xgboost=={XGBOOST_REQUIRED_VERSION}, found "
                    f"{xgboost.__version__}"
                )
            return xgboost.XGBRegressor(**xgboost_gpu_config(seed))
        return build_xgboost_regressor(seed, feature_names=names)
    signature = inspect.signature(factory)
    kwargs: dict[str, object] = {}
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if "seed" in signature.parameters or accepts_kwargs:
        kwargs["seed"] = seed
    elif "random_state" in signature.parameters:
        kwargs["random_state"] = seed
    if "feature_names" in signature.parameters or accepts_kwargs:
        kwargs["feature_names"] = names
    elif "columns" in signature.parameters:
        kwargs["columns"] = names
    if "variant" in signature.parameters or accepts_kwargs:
        kwargs["variant"] = variant
    if kwargs:
        estimator = factory(**kwargs)
    else:
        estimator = factory()
    if not hasattr(estimator, "fit") or not hasattr(estimator, "predict"):
        raise TypeError("estimator_factory must return an object with fit and predict")
    return estimator


def _rdkit_morgan_matrix(smiles: Sequence[str]) -> np.ndarray:
    try:
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
    except ImportError as error:
        raise ImportError("Morgan baseline requires the optional RDKit runtime") from error
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows: list[np.ndarray] = []
    for value in smiles:
        molecule = Chem.MolFromSmiles(str(value))
        if molecule is None:
            raise ValueError(f"RDKit could not parse SMILES: {value!r}")
        rows.append(np.asarray(generator.GetFingerprintAsNumPy(molecule), dtype=np.uint8))
    return np.stack(rows)


def _reject_forbidden_path(path: Path) -> None:
    normalized = str(path).lower().replace("_", "-")
    if "in-house" in normalized or "inhouse" in normalized:
        raise ValueError("Development training accepts only an assembly output directory")


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dataframe_hash(frame: pd.DataFrame) -> str:
    payload = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return sha256(payload).hexdigest()


def _callable_identity(value: Callable | None) -> str:
    if value is None:
        return "expansionrx_gpu.models.build_xgboost_regressor"
    name = f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', repr(value))}"
    try:
        source_hash = sha256(inspect.getsource(value).encode("utf-8")).hexdigest()[:16]
    except (OSError, TypeError):
        source_hash = "source_unavailable"
    return f"{name}@{source_hash}"


def _content_hash(content: Mapping[str, object]) -> str:
    return sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _successful_reuse(destination: Path, content_hash: str) -> bool:
    if not destination.exists():
        return False
    success_path = destination / "success.json"
    if not success_path.is_file():
        raise FileExistsError(f"Task output exists without success marker: {destination}")
    success = json.loads(success_path.read_text(encoding="utf-8"))
    if success.get("status") != "success":
        raise FileExistsError(f"Task output is not successful: {destination}")
    if success.get("content_hash") != content_hash:
        raise FileExistsError(
            f"Successful output has a different content hash and will not be overwritten: {destination}"
        )
    return True


def _new_task_directory(destination: Path) -> Path:
    if destination.exists():
        raise FileExistsError(f"Task output already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    )


def _commit_task_directory(temporary: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Task output appeared during execution: {destination}")
    os.rename(temporary, destination)


def _atomic_json(path: Path, value: Mapping[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _heartbeat(
    task_dir: Path,
    content_hash: str,
    state: str,
    **progress: object,
) -> None:
    _atomic_json(
        task_dir / "heartbeat.json",
        {
            "content_hash": content_hash,
            "state": state,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            **progress,
        },
    )


def _read_success(root: Path) -> dict[str, object]:
    if not (root / "success.json").is_file():
        raise ValueError(f"Task is not successful: {root}")
    value = json.loads((root / "success.json").read_text(encoding="utf-8"))
    if value.get("status") != "success":
        raise ValueError(f"Task is not successful: {root}")
    return value
