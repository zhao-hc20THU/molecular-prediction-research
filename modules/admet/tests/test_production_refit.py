"""Focused tests for the non-injectable production refit boundary."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import expansionrx_gpu.production_refit as module
from expansionrx_gpu.frozen_route import (
    ENDPOINTS,
    FINAL_ENSEMBLE_SEEDS,
    VARIANTS,
    FrozenRouteError,
)
from expansionrx_gpu.models import (
    CHEMPROP_REQUIRED_VERSION,
    XGBOOST_REQUIRED_VERSION,
)
from expansionrx_gpu.production_refit import (
    Chemprop224RefitCLI,
    ProductionRefitError,
    build_parser,
    run_production_refit,
    run_verified_frozen_route,
)

IDS = tuple(f"IHM{index:07d}" for index in range(69))


def test_production_refit_resolves_chemprop_from_current_python_environment(
    tmp_path: Path,
) -> None:
    bin_dir = tmp_path / "env" / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python3.11"
    python.write_bytes(b"python")
    entry_point = bin_dir / "chemprop"
    entry_point.write_text("#!/bin/sh\n", encoding="ascii")
    entry_point.chmod(0o755)

    resolved = module._same_environment_chemprop_argv(
        ("chemprop", "train", "--help"), python_executable=python
    )
    assert resolved == (str(entry_point), "train", "--help")
    entry_point.unlink()
    with pytest.raises(ProductionRefitError, match="running Python environment"):
        module._same_environment_chemprop_argv(
            ("chemprop", "predict"), python_executable=python
        )


class _SyntheticPlan:
    def __init__(self, root: Path | None = None) -> None:
        formal_root = (root or Path("/synthetic-production-refit")).resolve()
        self.freeze = SimpleNamespace(path=formal_root / "freeze.json")
        self.assembly_root = formal_root / "assembly"
        self.feature_snapshot_root = formal_root / "feature_snapshot"
        members: dict[str, list[dict]] = {}
        for variant in VARIANTS:
            if variant.startswith("xgboost"):
                members[variant] = [
                    {
                        "member_key": f"{endpoint}__seed_{seed}",
                        "model_family": "xgboost",
                        "variant": variant,
                        "endpoint": endpoint,
                        "seed": seed,
                        "model_config": {},
                    }
                    for endpoint in ENDPOINTS
                    for seed in FINAL_ENSEMBLE_SEEDS
                ]
            else:
                members[variant] = [
                    {
                        "member_key": f"seed_{seed}",
                        "model_family": "chemprop",
                        "variant": variant,
                        "endpoints": list(ENDPOINTS),
                        "seed": seed,
                        "logical_model_config": {},
                        "frozen_parameter": {"epochs": 7},
                    }
                    for seed in FINAL_ENSEMBLE_SEEDS
                ]
        self.content = {
            "schema": "synthetic-private-plan",
            "inhouse": {"molecule_ids": list(IDS)},
            "members": members,
        }
        self.content_hash = module._canonical_sha256(self.content)

    def members_for(self, variant: str):
        return tuple(self.content["members"][variant])


class _FakeBackend:
    """A private orchestration fake; it is never accepted by the public API."""

    def _fit(self, prepared, member, member_root):
        family = member["model_family"]
        model_name = module._MODEL_FILE_BY_FAMILY[family]
        (member_root / model_name).write_bytes(b"not-a-production-model")
        native_name = module._NATIVE_ARTIFACT_BY_FAMILY[family]
        (member_root / native_name).write_bytes(b"not-a-native-model")
        endpoints = (member["endpoint"],) if family == "xgboost" else tuple(ENDPOINTS)
        seed_offset = FINAL_ENSEMBLE_SEEDS.index(member["seed"])
        variant_offset = VARIANTS.index(member["variant"]) * 100.0
        predictions = pd.DataFrame(
            [
                {
                    "molecule_id": molecule_id,
                    "endpoint": endpoint,
                    "prediction": (
                        variant_offset
                        + seed_offset
                        + ENDPOINTS.index(endpoint) * 10.0
                        + row / 1000.0
                    ),
                }
                for row, molecule_id in enumerate(prepared.inhouse_ids)
                for endpoint in endpoints
            ],
            columns=module.MEMBER_PREDICTION_COLUMNS,
        )
        version = (
            XGBOOST_REQUIRED_VERSION
            if family == "xgboost"
            else CHEMPROP_REQUIRED_VERSION
        )
        family_specific = (
            {"native_reload_predictions_equal": True}
            if family == "xgboost"
            else {
                "selected_epoch_count": member["frozen_parameter"]["epochs"],
                "descriptor_scaling": False,
                "num_workers": 0,
            }
        )
        return module._MemberResult(
            variant=member["variant"],
            member_key=member["member_key"],
            model_family=family,
            predictions=predictions,
            model_relative_path=model_name,
            native_artifact_relative_path=native_name,
            native_artifact_format=module._NATIVE_FORMAT_BY_FAMILY[family],
            success=MappingProxyType(
                {
                    "model_type": "tests.fake.NotARealModel",
                    "model_version": version,
                    "model_parameters": (
                        member["model_config"]
                        if family == "xgboost"
                        else member["logical_model_config"]
                    ),
                    "prediction_rows": len(predictions),
                    "prediction_rows_by_endpoint": {
                        endpoint: len(IDS) for endpoint in endpoints
                    },
                    "reload_predictions_equal": True,
                    **family_specific,
                }
            ),
        )

    def fit_xgboost(self, prepared, member, member_root):
        return self._fit(prepared, member, member_root)

    def fit_chemprop(self, prepared, member, member_root):
        return self._fit(prepared, member, member_root)


def _prepared(plan: _SyntheticPlan | None = None) -> module._PreparedInputs:
    plan = plan or _SyntheticPlan()
    assembly = SimpleNamespace()
    return module._PreparedInputs(
        plan=plan,
        assembly=assembly,
        inhouse_ids=IDS,
        inhouse_features=pd.DataFrame(index=IDS),
        inhouse_smiles=("C",) * len(IDS),
    )


def _chemprop_member() -> dict:
    return {
        "seed": FINAL_ENSEMBLE_SEEDS[0],
        "frozen_parameter": {"epochs": 23},
        "logical_model_config": {
            "task_type": "regression",
            "loss_function": "mae",
            "message_hidden_dim": 300,
            "depth": 3,
            "ffn_num_layers": 1,
            "ffn_hidden_dim": 300,
            "aggregation": "norm",
            "dropout": 0.0,
            "batch_size": 32,
            "init_lr": 1.0e-4,
            "max_lr": 1.0e-3,
            "final_lr": 1.0e-4,
        },
    }


def test_public_execution_has_no_injectable_backend_factory_or_adapter(
    tmp_path: Path,
) -> None:
    assert tuple(inspect.signature(run_production_refit).parameters) == (
        "freeze_manifest_path",
        "assembly_dir",
        "feature_snapshot_dir",
        "output_dir",
    )
    assert tuple(inspect.signature(run_verified_frozen_route).parameters) == (
        "production_output_dir",
        "freeze_manifest_path",
        "assembly_dir",
        "feature_snapshot_dir",
        "output_dir",
    )
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        run_production_refit(
            tmp_path / "freeze.json",
            tmp_path / "assembly",
            tmp_path / "snapshot",
            tmp_path / "output",
            backend=_FakeBackend(),  # type: ignore[call-arg]
        )
    parser = build_parser()
    parsed = parser.parse_args(
        [
            "frozen-route",
            "--production-output-dir",
            "production",
            "--freeze-manifest",
            "freeze.json",
            "--assembly-dir",
            "assembly",
            "--feature-snapshot-dir",
            "snapshot",
            "--output-dir",
            "route",
        ]
    )
    assert parsed.command == "frozen-route"
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "run",
                "--freeze-manifest",
                "freeze.json",
                "--assembly-dir",
                "assembly",
                "--feature-snapshot-dir",
                "snapshot",
                "--output-dir",
                "output",
                "--adapter",
                "tests.fake",
            ]
        )


def test_invalid_formal_input_fails_before_backend_or_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def reject(*args, **kwargs):
        calls.append("verified")
        raise FrozenRouteError("strict freeze rejected")

    class MustNotConstruct:
        def __init__(self):
            raise AssertionError("backend constructed before formal verification")

    monkeypatch.setattr(module, "build_frozen_route_plan", reject)
    monkeypatch.setattr(module, "_RealProductionBackend", MustNotConstruct)
    with pytest.raises(FrozenRouteError, match="strict freeze rejected"):
        run_production_refit(
            tmp_path / "freeze.json",
            tmp_path / "assembly",
            tmp_path / "snapshot",
            tmp_path / "output",
        )
    assert calls == ["verified"]


def test_chemprop_cli_is_final_epoch_only_and_has_no_validation_or_early_stop(
    tmp_path: Path,
) -> None:
    argv = Chemprop224RefitCLI.render_train(
        _chemprop_member(),
        data_path=tmp_path / "refit.csv",
        descriptors_path=tmp_path / "descriptors.npz",
        split_path=tmp_path / "split.json",
        output_dir=tmp_path / "model",
    )
    assert argv[:2] == ("chemprop", "train")
    assert "--no-descriptor-scaling" in argv
    assert argv[argv.index("--num-workers") + 1] == "0"
    assert argv[argv.index("--epochs") + 1] == "23"
    assert "--splits-file" in argv
    for forbidden in (
        "--patience",
        "--splits-column",
        "--split-sizes",
        "--checkpoint",
    ):
        assert forbidden not in argv
    assumptions = Chemprop224RefitCLI.assumptions()
    assert assumptions["checkpoint_contract"]["source_glob"].endswith("last.ckpt")
    assert assumptions["checkpoint_contract"]["best_checkpoint_permitted"] is False
    with pytest.raises(ProductionRefitError, match="validation, early-stop"):
        Chemprop224RefitCLI.validate_train(
            (*argv, "--patience", "5"), expected_epochs=23
        )


def test_raw_last_checkpoint_generic_columns_are_order_bound_only(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "last.csv"
    pd.DataFrame(
        {
            "Molecule Name": ["IHM0000001", "IHM0000002"],
            "SMILES": ["C", "CC"],
            "pred_0": [1.0, 2.0],
            "pred_1": [3.0, 4.0],
        }
    ).to_csv(raw, index=False)
    values = module._parse_chemprop_predictions(
        raw, expected_rows=2, allow_generic_checkpoint_columns=True
    )
    assert values.tolist() == [[1.0, 3.0], [2.0, 4.0]]
    with pytest.raises(ProductionRefitError, match="coverage"):
        module._parse_chemprop_predictions(raw, expected_rows=2)


def test_private_fake_backend_exercises_complete_grid_and_canonical_ensembles(
    tmp_path: Path,
) -> None:
    prepared = _prepared()
    run_content = module._run_content(prepared.plan)
    content_hash = module._canonical_sha256(run_content)
    result = module._execute_prepared(
        prepared,
        tmp_path / "private_fake_output",
        backend=_FakeBackend(),
        run_content=run_content,
        content_hash=content_hash,
        preflight={"backend": "private_test_fake"},
        verify_after_commit=False,
    )
    success = json.loads(result.success_path.read_text())
    assert success["xgboost_member_count"] == 20
    assert success["chemprop_member_count"] == 10
    predictions = pd.read_csv(result.predictions_path)
    assert len(predictions) == len(IDS) * len(ENDPOINTS) * len(VARIANTS)
    assert predictions.groupby(["variant", "endpoint"]).size().eq(len(IDS)).all()
    first = predictions.loc[
        predictions["molecule_id"].eq(IDS[0])
        & predictions["variant"].eq("xgboost_full")
        & predictions["endpoint"].eq("LogD"),
        "prediction",
    ].item()
    assert first == pytest.approx(2.0)
    for variant in VARIANTS:
        wide = pd.read_csv(result.output_dir / "predictions" / f"{variant}.csv")
        assert tuple(wide.columns) == module.WIDE_COLUMNS
        assert tuple(wide["IHM_ID"]) == IDS


def test_fake_serialized_model_is_rejected_as_production_xgboost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class RealFactoryShape:
        pass

    fake_xgboost = SimpleNamespace(
        __version__=XGBOOST_REQUIRED_VERSION,
        XGBRegressor=RealFactoryShape,
    )
    monkeypatch.setitem(sys.modules, "xgboost", fake_xgboost)
    path = tmp_path / "model.joblib"
    joblib.dump("pseudo model", path)
    native_path = tmp_path / "booster.ubj"
    native_path.write_bytes(b"pseudo native model")
    expected_member = {
        "model_config": {
            "tree_method": "hist",
            "device": "cuda",
            "n_jobs": 2,
        }
    }
    with pytest.raises(ProductionRefitError, match="impostor"):
        module._verify_real_saved_model(
            path,
            native_path=native_path,
            family="xgboost",
            success={"model_type": "tests.fake.NotARealModel"},
            expected_member=expected_member,
        )


def test_public_verifier_refuses_private_fake_backend_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = _prepared()
    run_content = module._run_content(prepared.plan)
    content_hash = module._canonical_sha256(run_content)
    result = module._execute_prepared(
        prepared,
        tmp_path / "fake_is_not_production",
        backend=_FakeBackend(),
        run_content=run_content,
        content_hash=content_hash,
        preflight={"backend": "private_test_fake"},
        verify_after_commit=False,
    )

    class RealFactoryShape:
        pass

    monkeypatch.setitem(
        sys.modules,
        "xgboost",
        SimpleNamespace(
            __version__=XGBOOST_REQUIRED_VERSION,
            XGBRegressor=RealFactoryShape,
        ),
    )
    with pytest.raises(ProductionRefitError, match="impostor"):
        module.verify_production_refit_output(result.output_dir)


def test_adapter_result_uses_family_native_artifact_and_hardened_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepared = _prepared(_SyntheticPlan(tmp_path / "formal"))
    run_content = module._run_content(prepared.plan)
    production = module._execute_prepared(
        prepared,
        tmp_path / "production",
        backend=_FakeBackend(),
        run_content=run_content,
        content_hash=module._canonical_sha256(run_content),
        preflight={"backend": "private_test_fake"},
        verify_after_commit=False,
    )
    monkeypatch.setattr(
        module, "verify_production_refit_output", lambda path: production
    )
    native_checks: list[tuple[str, str]] = []

    def record_native(path, *, model_format, expected):
        native_checks.append((Path(path).name, model_format))

    monkeypatch.setattr(module._frozen_route, "_verify_model_artifact", record_native)

    for variant in VARIANTS:
        destination = tmp_path / f"adapter_{variant}"
        destination.mkdir()
        result = module.materialize_frozen_route_adapter_result(
            production.output_dir, variant, destination
        )
        for member in result["members"]:
            family = member["model_family"]
            artifact = member["model_artifact"]
            assert member["model_files"] == [artifact]
            assert member["model_validated"] is True
            assert member["model_format"] == module._NATIVE_FORMAT_BY_FAMILY[family]
            assert Path(artifact).name == module._NATIVE_ARTIFACT_BY_FAMILY[family]
            assert (destination / artifact).is_file()
            assert not (
                destination
                / "models"
                / member["member_key"]
                / module._MODEL_FILE_BY_FAMILY[family]
            ).exists()
        module._frozen_route._validate_member_results(
            result["members"],
            expected_members=prepared.plan.members_for(variant),
            variant_root=destination,
        )
    assert native_checks.count(("booster.ubj", "xgboost_booster")) == 20
    assert native_checks.count(("last.ckpt", "chemprop_lightning_checkpoint")) == 10


def test_verified_frozen_route_wrapper_constructs_only_native_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = _SyntheticPlan(tmp_path / "formal")
    prepared = _prepared(plan)
    run_content = module._run_content(plan)
    production = module._execute_prepared(
        prepared,
        tmp_path / "production",
        backend=_FakeBackend(),
        run_content=run_content,
        content_hash=module._canonical_sha256(run_content),
        preflight={"backend": "private_test_fake"},
        verify_after_commit=False,
    )
    monkeypatch.setattr(
        module, "verify_production_refit_output", lambda path: production
    )
    monkeypatch.setattr(module, "build_frozen_route_plan", lambda *args: plan)
    calls: list[str] = []

    def fake_run(
        freeze_manifest_path,
        assembly_dir,
        feature_snapshot_dir,
        output_dir,
        *,
        adapters,
    ):
        assert set(adapters) == set(VARIANTS)
        for variant in VARIANTS:
            adapter_root = tmp_path / "wrapped_adapters" / variant
            adapter_root.mkdir(parents=True)
            result = adapters[variant](
                plan=plan,
                variant=variant,
                assembly_dir=plan.assembly_root,
                feature_snapshot_dir=plan.feature_snapshot_root,
                output_dir=adapter_root,
            )
            assert result["schema"] == module.ADAPTER_RESULT_SCHEMA
            for member in result["members"]:
                assert member["model_artifact"] in member["model_files"]
                assert member["model_validated"] is True
                calls.append(member["model_artifact"])
        return SimpleNamespace(output_dir=Path(output_dir), reused=False)

    monkeypatch.setattr(module._frozen_route, "run_frozen_route", fake_run)
    wrapped = run_verified_frozen_route(
        production.output_dir,
        plan.freeze.path,
        plan.assembly_root,
        plan.feature_snapshot_root,
        tmp_path / "frozen_route",
    )
    assert wrapped.output_dir == tmp_path / "frozen_route"
    assert len(calls) == module.TOTAL_MEMBER_COUNT
    assert sum(path.endswith("booster.ubj") for path in calls) == 20
    assert sum(path.endswith("last.ckpt") for path in calls) == 10


@pytest.mark.parametrize("fault", ("plan", "paths"))
def test_verified_frozen_route_wrapper_rejects_wrong_plan_before_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    production_plan = _SyntheticPlan(tmp_path / "formal_a")
    prepared = _prepared(production_plan)
    run_content = module._run_content(production_plan)
    production = module._execute_prepared(
        prepared,
        tmp_path / f"production_{fault}",
        backend=_FakeBackend(),
        run_content=run_content,
        content_hash=module._canonical_sha256(run_content),
        preflight={"backend": "private_test_fake"},
        verify_after_commit=False,
    )
    supplied = _SyntheticPlan(tmp_path / "formal_b")
    if fault == "plan":
        supplied.content["schema"] = "wrong-plan"
        supplied.content_hash = module._canonical_sha256(supplied.content)
    monkeypatch.setattr(
        module, "verify_production_refit_output", lambda path: production
    )
    monkeypatch.setattr(module, "build_frozen_route_plan", lambda *args: supplied)
    monkeypatch.setattr(
        module._frozen_route,
        "run_frozen_route",
        lambda *args, **kwargs: pytest.fail("adapters ran after plan mismatch"),
    )
    expected = "plan differs" if fault == "plan" else "paths differ"
    with pytest.raises(ProductionRefitError, match=expected):
        run_verified_frozen_route(
            production.output_dir,
            supplied.freeze.path,
            supplied.assembly_root,
            supplied.feature_snapshot_root,
            tmp_path / f"route_{fault}",
        )


def test_native_artifact_metadata_tamper_fails_closed(
    tmp_path: Path,
) -> None:
    prepared = _prepared()
    run_content = module._run_content(prepared.plan)
    production = module._execute_prepared(
        prepared,
        tmp_path / "metadata_tamper",
        backend=_FakeBackend(),
        run_content=run_content,
        content_hash=module._canonical_sha256(run_content),
        preflight={"backend": "private_test_fake"},
        verify_after_commit=False,
    )
    member = (
        production.output_dir
        / "members"
        / "xgboost_full"
        / f"LogD__seed_{FINAL_ENSEMBLE_SEEDS[0]}"
    )
    success_path = member / "success.json"
    success = json.loads(success_path.read_text())
    success["native_artifact_format"] = "joblib_impostor"
    success_path.write_text(json.dumps(success), encoding="ascii")
    expected = prepared.plan.members_for("xgboost_full")[0]
    with pytest.raises(ProductionRefitError, match="native artifact metadata"):
        module._verify_member_directory(
            member,
            expected_member=expected,
            expected_ids=IDS,
            verify_real_model=False,
        )


def test_member_and_campaign_ledgers_detect_mutation(
    tmp_path: Path,
) -> None:
    prepared = _prepared()
    run_content = module._run_content(prepared.plan)
    content_hash = module._canonical_sha256(run_content)
    result = module._execute_prepared(
        prepared,
        tmp_path / "ledger_output",
        backend=_FakeBackend(),
        run_content=run_content,
        content_hash=content_hash,
        preflight={"backend": "private_test_fake"},
        verify_after_commit=False,
    )
    member = (
        result.output_dir
        / "members"
        / "xgboost_full"
        / f"LogD__seed_{FINAL_ENSEMBLE_SEEDS[0]}"
    )
    success = json.loads((member / "success.json").read_text())
    module._verify_ledger_exact(member, success["files"], excluded={"success.json"})
    with (member / "model.joblib").open("ab") as handle:
        handle.write(b"tamper")
    with pytest.raises(ProductionRefitError, match="ledger mismatch"):
        module._verify_ledger_exact(member, success["files"], excluded={"success.json"})
