from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from expansionrx_gpu.development import (
    FoldFeaturePreprocessor,
    fit_final_xgboost,
    fit_morgan_baseline,
    load_development_assembly,
    prepare_chemprop_artifacts,
    prepare_feature_pair,
    run_screening_fold,
    validate_candidate_drop_on_public_validation,
)
from expansionrx_gpu.models import FINAL_ENSEMBLE_SEEDS
from expansionrx_gpu.screening import FIXED_SCREENING_SEEDS


class MeanRegressor:
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_, dtype=float)


def mean_factory(**_kwargs):
    return MeanRegressor()


class EarlyStoppingRegressor(MeanRegressor):
    factory_seeds: list[int] = []
    eval_ids_by_seed: list[tuple[int, tuple[str, ...]]] = []

    def __init__(self, seed: int):
        self.seed = int(seed)
        self.early_stopping_rounds = 100
        self.n_estimators = 3000
        self.received_eval_set = False

    @classmethod
    def reset_tracking(cls) -> None:
        cls.factory_seeds = []
        cls.eval_ids_by_seed = []

    def get_params(self, deep=False):
        return {
            "early_stopping_rounds": self.early_stopping_rounds,
            "n_estimators": self.n_estimators,
        }

    def fit(self, X, y, *, eval_set=None, verbose=True):
        if self.early_stopping_rounds:
            assert eval_set is not None
            assert len(eval_set) == 1
            assert len(eval_set[0][0]) == len(eval_set[0][1])
            self.received_eval_set = True
            self.best_iteration = 17
            evaluation = eval_set[0][0]
            self.__class__.eval_ids_by_seed.append(
                (
                    self.seed,
                    tuple(str(value) for value in getattr(evaluation, "index", ())),
                )
            )
        else:
            assert eval_set is None
        return super().fit(X, y)

    def set_params(self, **parameters):
        for name, value in parameters.items():
            setattr(self, name, value)
        return self


def early_stopping_factory(*, seed, **_kwargs):
    EarlyStoppingRegressor.factory_seeds.append(int(seed))
    return EarlyStoppingRegressor(seed)


class BiasedRegressor(MeanRegressor):
    def __init__(self, bias):
        self.bias = float(bias)

    def predict(self, X):
        return super().predict(X) + self.bias


def failing_drop_factory(*, variant, **_kwargs):
    return BiasedRegressor(2.0 if "candidate_drop" in variant else 0.0)


def _digest(path: Path) -> dict[str, object]:
    return {"sha256": sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size}


def _write_manifest(root: Path) -> None:
    names = (
        "fast_descriptors.npz",
        "e3fp_1024.npz",
        "soap_global.npz",
        "qm_stable.npz",
        "targets.npz",
        "development_table.csv",
        "metadata.json",
    )
    manifest = {
        "schema": "expansionrx_gpu.pass1_development_assembly.v1",
        "source_files": {},
        "files": {name: _digest(root / name) for name in names},
        "metadata_file": "metadata.json",
    }
    unsigned = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    manifest["manifest_sha256"] = sha256(unsigned).hexdigest()
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _assembly_fixture(root: Path) -> Path:
    root.mkdir()
    n_train, n_validation = 20, 6
    n = n_train + n_validation
    model_ids = np.asarray([f"E-{index:07d}" for index in range(n)], dtype="U")
    compute_ids = np.asarray([f"EXR{index:05d}" for index in range(n)], dtype="U")
    split = np.asarray(
        ["train"] * n_train + ["public_validation"] * n_validation, dtype="U17"
    )
    base = np.arange(n, dtype=float)
    fast = np.column_stack(
        [
            base,
            base * 2.0,
            np.sin(base) + 0.05 * base,
            np.full(n, 7.0),
        ]
    ).astype(np.float32)
    fast[2, 0] = np.nan
    fast_names = np.asarray(
        ["rdkit__a", "rdkit__a_duplicate", "recon6__a", "recon6__constant"],
        dtype="U",
    )
    e3fp = np.column_stack(
        [
            (np.arange(n) % 2 == 0),
            (np.arange(n) % 3 == 0),
            (np.arange(n) == 0),
            np.zeros(n, dtype=bool),
        ]
    ).astype(np.uint8)
    soap = np.column_stack(
        [np.sin(base / (index + 1)) + index * base / 100.0 for index in range(6)]
    ).astype(np.float32)
    qm = np.column_stack([np.cos(base), base / 10.0]).astype(np.float64)
    qm[1, 0] = np.nan
    targets = np.column_stack(
        [1.0 + base / 20.0, 2.0 - base / 30.0]
    ).astype(np.float32)
    targets[3, 0] = np.nan
    targets[4, 1] = np.nan
    common = {"model_ids": model_ids, "compute_ids": compute_ids, "split": split}
    np.savez_compressed(
        root / "fast_descriptors.npz",
        matrix=fast,
        feature_names=fast_names,
        **common,
    )
    np.savez_compressed(root / "e3fp_1024.npz", matrix=e3fp, **common)
    np.savez_compressed(root / "soap_global.npz", matrix=soap, **common)
    np.savez_compressed(
        root / "qm_stable.npz",
        matrix=qm,
        feature_names=np.asarray(["energy", "gap"], dtype="U"),
        **common,
    )
    np.savez_compressed(
        root / "targets.npz",
        matrix=targets,
        target_names=np.asarray(["LogD", "KSOL_log10_uM"], dtype="U"),
        **common,
    )
    pd.DataFrame(
        {
            "Molecule Name": model_ids,
            "compute_id": compute_ids,
            "SMILES": ["CCO"] * n,
            "model_split": split,
            "LogD": targets[:, 0],
            "KSOL_log10_uM": targets[:, 1],
        }
    ).to_csv(root / "development_table.csv", index=False)
    (root / "metadata.json").write_text(
        json.dumps({"strict_counts": False}) + "\n", encoding="utf-8"
    )
    _write_manifest(root)
    return root


def _folds(assembly) -> pd.DataFrame:
    train_ids = np.asarray(assembly.model_ids)[assembly.train_mask]
    return pd.DataFrame(
        {"Molecule Name": train_ids, "fold": np.arange(len(train_ids)) % 5}
    )


def test_loader_strictly_aligns_all_assembly_products(tmp_path: Path) -> None:
    root = _assembly_fixture(tmp_path / "assembly")
    assembly = load_development_assembly(root, strict_counts=False)
    assert assembly.features.shape == (26, 4 + 4 + 6 + 2)
    assert set(assembly.family_by_feature.values()) == {
        "RDKit",
        "RECON6",
        "E3FP",
        "SOAP",
        "QM",
    }
    table = pd.read_csv(root / "development_table.csv")
    table.loc[[0, 1], "compute_id"] = table.loc[[1, 0], "compute_id"].to_numpy()
    table.to_csv(root / "development_table.csv", index=False)
    _write_manifest(root)
    with pytest.raises(ValueError, match="compute IDs"):
        load_development_assembly(root, strict_counts=False)


def test_fold_preprocessing_is_train_fitted_and_family_local() -> None:
    n = 12
    base = np.arange(n, dtype=float)
    X = pd.DataFrame(
        {
            "rd_a": base,
            "rd_b": base * 2,
            "recon": np.sin(base),
            "e3": (base % 2).astype(float),
            "e3_constant": np.zeros(n),
            "soap_a": np.cos(base),
            "soap_b": np.sin(base / 2),
            "qm": base / 3,
        }
    )
    X.loc[0, "recon"] = np.nan
    families = {
        "rd_a": "RDKit",
        "rd_b": "RDKit",
        "recon": "RECON6",
        "e3": "E3FP",
        "e3_constant": "E3FP",
        "soap_a": "SOAP",
        "soap_b": "SOAP",
        "qm": "QM",
    }
    fitted = FoldFeaturePreprocessor().fit(X.iloc[:8], families)
    transformed = fitted.transform(X.iloc[8:])
    assert np.isfinite(transformed.to_numpy()).all()
    assert "e3_constant" not in transformed
    assert len([column for column in transformed if column.startswith("soap__pc_")]) <= 2
    rd_groups = fitted.group_map_.set_index("feature_name")["group_id"]
    assert rd_groups["rd_a"] == rd_groups["rd_b"]
    dropped = fitted.missing_audit_.set_index("feature_name").loc["e3_constant"]
    assert dropped["status"] == "drop"


def test_screening_task_writes_atomic_pfi_heartbeat_and_reuses_success(tmp_path: Path) -> None:
    root = _assembly_fixture(tmp_path / "assembly")
    assembly = load_development_assembly(root, strict_counts=False)
    folds = _folds(assembly)
    output = tmp_path / "screen"
    EarlyStoppingRegressor.reset_tracking()
    first = run_screening_fold(
        root,
        folds,
        fold=0,
        endpoint="LogD",
        output_dir=output,
        estimator_factory=early_stopping_factory,
        strict_counts=False,
    )
    assert first.reused is False
    raw = pd.read_csv(output / "pfi_raw.csv")
    assert set(raw["seed"]) == set(FINAL_ENSEMBLE_SEEDS)
    assert raw.groupby("seed")["repeat"].nunique().eq(30).all()
    assert EarlyStoppingRegressor.factory_seeds == list(FIXED_SCREENING_SEEDS)
    assert len(EarlyStoppingRegressor.eval_ids_by_seed) == 5
    assert [
        seed for seed, _eval_ids in EarlyStoppingRegressor.eval_ids_by_seed
    ] == list(FIXED_SCREENING_SEEDS)
    assert json.loads((output / "heartbeat.json").read_text())["state"] == "complete"
    outer_heldout_ids = set(
        folds.loc[folds["fold"].eq(0), "Molecule Name"].astype(str)
    )
    for seed, eval_ids in EarlyStoppingRegressor.eval_ids_by_seed:
        assert seed in FIXED_SCREENING_SEEDS
        assert eval_ids
        assert outer_heldout_ids.isdisjoint(eval_ids)
    inner = pd.read_csv(output / "inner_early_stopping_split.csv")
    assert set(inner["seed"]) == set(FIXED_SCREENING_SEEDS)
    assert set(inner["inner_role"]) == {"fit", "early_stop"}
    assert outer_heldout_ids.isdisjoint(inner["Molecule Name"].astype(str))
    observed_outer_train_ids = set(
        assembly.targets.loc[
            folds.loc[folds["fold"].ne(0), "Molecule Name"], "LogD"
        ]
        .dropna()
        .index.astype(str)
    )
    expected_inner_size = int(np.ceil(len(observed_outer_train_ids) * 0.10))
    for seed, seed_split in inner.groupby("seed"):
        assert seed in FIXED_SCREENING_SEEDS
        assert set(seed_split["Molecule Name"].astype(str)) == observed_outer_train_ids
        assert seed_split["inner_role"].eq("early_stop").sum() == expected_inner_size
    model_fit = pd.read_csv(output / "model_fit_summary.csv")
    assert set(model_fit["seed"]) == set(FIXED_SCREENING_SEEDS)
    assert model_fit["best_iteration"].eq(17).all()
    success = json.loads((output / "success.json").read_text())
    assert success["n_models"] == 5
    assert success["model_seeds"] == list(FIXED_SCREENING_SEEDS)
    assert len(success["models"]) == 5
    assert {model["seed"] for model in success["models"]} == set(
        FIXED_SCREENING_SEEDS
    )
    assert all(model["best_iteration"] == 17 for model in success["models"])
    assert all(
        model["n_outer_pfi"] == len(outer_heldout_ids)
        for model in success["models"]
    )
    second = run_screening_fold(
        root,
        folds,
        fold=0,
        endpoint="LogD",
        output_dir=output,
        estimator_factory=early_stopping_factory,
        strict_counts=False,
    )
    assert second.reused is True
    assert EarlyStoppingRegressor.factory_seeds == list(FIXED_SCREENING_SEEDS)
    with pytest.raises(FileExistsError, match="different content hash"):
        run_screening_fold(
            root,
            folds,
            fold=1,
            endpoint="LogD",
            output_dir=output,
            estimator_factory=early_stopping_factory,
            strict_counts=False,
        )


def test_candidate_gate_final_morgan_and_chemprop_interfaces_are_nonexecuting(
    tmp_path: Path,
) -> None:
    root = _assembly_fixture(tmp_path / "assembly")
    assembly = load_development_assembly(root, strict_counts=False)
    train_ids = tuple(np.asarray(assembly.model_ids)[assembly.train_mask])
    val_ids = tuple(np.asarray(assembly.model_ids)[assembly.public_validation_mask])
    prepared = prepare_feature_pair(assembly, train_ids, val_ids)
    candidate = (str(prepared.group_map["group_id"].iloc[0]),)
    validation = validate_candidate_drop_on_public_validation(
        root,
        candidate,
        estimator_factory=mean_factory,
        strict_counts=False,
        n_bootstrap=30,
    )
    assert validation.all_endpoints_noninferior
    assert validation.accepted_drop_groups == candidate
    assert len(validation.content_hash) == 64
    unstable = validate_candidate_drop_on_public_validation(
        root,
        ("rdkit__spearman_not_stable_across_folds",),
        estimator_factory=mean_factory,
        strict_counts=False,
        n_bootstrap=30,
    )
    assert unstable.accepted_drop_groups == ()
    assert not unstable.all_endpoints_noninferior
    assert set(unstable.endpoint_results["rejection_reason"]) == {
        "fold_group_membership_not_stable_in_full_train"
    }
    failed = validate_candidate_drop_on_public_validation(
        root,
        candidate,
        estimator_factory=failing_drop_factory,
        strict_counts=False,
        n_bootstrap=30,
    )
    assert not failed.all_endpoints_noninferior
    assert failed.accepted_drop_groups == ()
    assert not failed.endpoint_results["noninferior"].all()

    final = fit_final_xgboost(
        root,
        endpoint="KSOL",
        seed=FINAL_ENSEMBLE_SEEDS[0],
        feature_set="reduced",
        reduced_drop_groups=validation.accepted_drop_groups,
        estimator_factory=early_stopping_factory,
        strict_counts=False,
    )
    assert not final.estimator.received_eval_set
    assert final.estimator.n_estimators == 18
    assert final.best_iteration == 17
    assert len(final.validation_predictions) == len(val_ids)
    assert list(final.validation_predictions) == [
        "Molecule Name",
        "endpoint",
        "target",
        "prediction",
        "target_observed",
    ]
    assert not any(name.startswith(("shadow__", "noise__")) for name in final.feature_names)
    morgan = fit_morgan_baseline(
        root,
        endpoint="LogD",
        seed=FINAL_ENSEMBLE_SEEDS[0],
        estimator_factory=mean_factory,
        fingerprint_builder=lambda smiles: np.tile(
            np.asarray([0, 1, 1, 0], dtype=np.uint8), (len(smiles), 1)
        ),
        strict_counts=False,
    )
    assert morgan.preprocessor is None
    assert morgan.best_iteration is None
    assert len(morgan.validation_predictions) == len(val_ids)
    assert all(name.startswith("morgan__") for name in morgan.feature_names)

    artifacts = prepare_chemprop_artifacts(
        root,
        tmp_path / "chemprop_full",
        variant="full",
        seed=FINAL_ENSEMBLE_SEEDS[0],
        strict_counts=False,
    )
    assert artifacts.reused is False
    assert artifacts.required_version == "2.2.4"
    assert artifacts.command[:2] == ("chemprop", "train")
    assert "--descriptors-path" in artifacts.command
    assert artifacts.command.count("--no-descriptor-scaling") == 1
    command_contract = json.loads(
        (artifacts.output_dir / "chemprop_command.json").read_text()
    )
    assert command_contract["execution"] == "not_started"
    assert (
        command_contract["descriptor_scaling"]
        == "disabled_preprocessed_by_official_train_fitted_artifact"
    )
    chemprop_data = pd.read_csv(artifacts.data_csv)
    roles = chemprop_data.set_index("Molecule Name")["split"]
    assert set(roles.loc[list(val_ids)]) == {"test"}
    assert set(roles.loc[list(train_ids)]) == {"train", "val"}
    assert command_contract["post_challenge_role"] == "test_only_not_early_stopping"
    assert command_contract["public_validation_count"] == len(val_ids)
    public_validation_data = pd.read_csv(
        artifacts.output_dir / command_contract["public_validation_data_filename"]
    )
    assert list(public_validation_data) == ["Molecule Name", "SMILES"]
    assert tuple(public_validation_data["Molecule Name"]) == val_ids
    with np.load(
        artifacts.output_dir
        / command_contract["public_validation_descriptors_filename"],
        allow_pickle=False,
    ) as public_validation_archive:
        public_validation_descriptors = np.asarray(
            public_validation_archive["arr_0"]
        )
    assert public_validation_descriptors.shape == (
        len(val_ids),
        command_contract["descriptor_feature_count"],
    )
    assert np.isfinite(public_validation_descriptors).all()
    assert (artifacts.output_dir / "preprocessor.joblib").is_file()
    again = prepare_chemprop_artifacts(
        root,
        tmp_path / "chemprop_full",
        variant="full",
        seed=FINAL_ENSEMBLE_SEEDS[0],
        strict_counts=False,
    )
    assert again.reused is True
    with pytest.raises(FileExistsError, match="different content hash"):
        prepare_chemprop_artifacts(
            root,
            tmp_path / "chemprop_full",
            variant="reduced",
            seed=FINAL_ENSEMBLE_SEEDS[0],
            reduced_drop_groups=candidate,
            strict_counts=False,
        )
