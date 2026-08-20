"""Boundary tests for the post-freeze refit/inference route."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import expansionrx_gpu.frozen_route as module
from expansionrx_gpu.frozen_route import (
    ADAPTER_RESULT_SCHEMA,
    ENDPOINTS,
    FINAL_ENSEMBLE_SEEDS,
    VARIANTS,
    FrozenRouteError,
    build_frozen_route_plan,
    run_frozen_route,
    verify_development_freeze,
    verify_frozen_route_output,
)

IDS = tuple(f"IHM{index:07d}" for index in range(69))
ASSEMBLY_HASH = sha256(b"formal assembly").hexdigest()
GATE_HASH = sha256(b"accepted gate").hexdigest()


def _canonical(value: dict) -> str:
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    ).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="ascii",
    )


def _ledger(root: Path) -> list[dict]:
    return [
        {
            "path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "heartbeat.json"
    ]


def _freeze_fixture(root: Path) -> Path:
    variants = {}
    prediction_hashes = {
        endpoint: sha256(endpoint.encode("ascii")).hexdigest() for endpoint in ENDPOINTS
    }
    for variant in VARIANTS:
        variant_root = (root / variant).resolve()
        family = "xgboost" if variant.startswith("xgboost") else "chemprop"
        feature_set = variant.rsplit("_", 1)[1]
        if family == "xgboost":
            for endpoint in ENDPOINTS:
                for seed in FINAL_ENSEMBLE_SEEDS:
                    member = variant_root / endpoint / f"seed_{seed}"
                    metadata = {
                        "kind": "xgboost_development_member",
                        "model_kind": variant,
                        "endpoint": endpoint,
                        "seed": seed,
                        "best_iteration": 17,
                        "feature_names": ["rdkit__safe"],
                    }
                    _write_json(member / "metadata.json", metadata)
                    (member / "preprocessor.joblib").write_bytes(
                        b"official-train-frozen-preprocessor"
                    )
                    _write_json(
                        member / "success.json",
                        {
                            "status": "success",
                            "best_iteration": 17,
                        },
                    )
            completion_extra = {}
        else:
            for seed in FINAL_ENSEMBLE_SEEDS:
                member = variant_root / f"seed_{seed}"
                _write_json(
                    member / "training_task.json",
                    {
                        "kind": "chemprop_development_member",
                        "seed": seed,
                        "selected_epoch": 23,
                    },
                )
                (member / "preprocessor.joblib").write_bytes(
                    b"official-train-frozen-preprocessor"
                )
                pd.DataFrame(
                    {
                        "feature_name": ["rdkit__safe"],
                        "family": ["RDKit"],
                    }
                ).to_csv(member / "descriptor_features.csv", index=False)
                _write_json(
                    member / "training_success.json",
                    {
                        "status": "success",
                        "selected_epoch": 23,
                    },
                )
            completion_extra = {
                "selected_epochs": {str(seed): 23 for seed in FINAL_ENSEMBLE_SEEDS}
            }
        completion = {
            "model_family": family,
            "feature_set": feature_set,
            "member_count": 10 if family == "xgboost" else 5,
            "assembly_manifest_sha256": ASSEMBLY_HASH,
            "accepted_group_gate_sha256": GATE_HASH,
            "prediction_id_sha256": prediction_hashes,
            **completion_extra,
        }
        variants[variant] = {
            "root": str(variant_root),
            "completion": completion,
            "files": _ledger(variant_root),
        }
    value = {
        "schema": module.FREEZE_SCHEMA,
        "accepted_drop_gate": {
            "gate_complete": True,
            "sha256": GATE_HASH,
            "assembly_manifest_sha256": ASSEMBLY_HASH,
        },
        "accepted_drop_groups": [],
        "variants": variants,
        "required_endpoints": list(ENDPOINTS),
        "required_seeds": list(FINAL_ENSEMBLE_SEEDS),
        "shadow_features_allowed": False,
    }
    value["manifest_sha256"] = _canonical(value)
    path = root / "freeze.json"
    _write_json(path, value)
    return path


@dataclass(frozen=True)
class _Assembly:
    root: Path
    manifest_sha256: str
    table: pd.DataFrame
    model_ids: tuple[str, ...]
    compute_ids: tuple[str, ...]
    split: tuple[str, ...]
    features: pd.DataFrame
    family_by_feature: dict
    targets: pd.DataFrame


@dataclass(frozen=True)
class _Snapshot:
    output_dir: Path
    manifest_sha256: str
    molecule_count: int


def _patch_formal_inputs(
    monkeypatch: pytest.MonkeyPatch, root: Path, *, snapshot_ids=IDS
) -> tuple[Path, Path]:
    assembly_root = (root / "assembly").resolve()
    snapshot_root = (root / "feature_snapshot").resolve()
    assembly_root.mkdir(parents=True)
    snapshot_root.mkdir(parents=True)
    model_ids = tuple(f"ERX-{index:05d}" for index in range(7_608))
    split = ("train",) * 5_326 + ("public_validation",) * 2_282
    targets = pd.DataFrame(
        {
            "LogD": [
                np.nan if index % 17 == 0 else index / 1000 for index in range(7_608)
            ],
            "KSOL_log10_uM": [
                np.nan if index % 19 == 0 and index % 17 != 0 else -index / 1000
                for index in range(7_608)
            ],
        },
        index=model_ids,
    )
    assembly = _Assembly(
        root=assembly_root,
        manifest_sha256=ASSEMBLY_HASH,
        table=pd.DataFrame(index=model_ids),
        model_ids=model_ids,
        compute_ids=tuple(f"CP-{index:05d}" for index in range(7_608)),
        split=split,
        features=pd.DataFrame(index=model_ids),
        family_by_feature={},
        targets=targets,
    )
    _write_json(
        assembly_root / "metadata.json",
        {
            "counts": {
                "model": 7_608,
                "train": 5_326,
                "public_validation": 2_282,
            },
            "target_contract": module.EXPECTED_TARGET_CONTRACT,
        },
    )
    _write_json(snapshot_root / "metadata.json", {"IHM_ID": list(snapshot_ids)})
    monkeypatch.setattr(
        module._development,
        "load_development_assembly",
        lambda *args, **kwargs: assembly,
    )
    monkeypatch.setattr(
        module._inhouse_features,
        "verify_inhouse_feature_snapshot",
        lambda *args, **kwargs: _Snapshot(
            snapshot_root, sha256(b"snapshot").hexdigest(), 69
        ),
    )
    monkeypatch.setattr(
        module._inhouse_features,
        "validate_inhouse_ids",
        lambda values: tuple(values),
    )
    monkeypatch.setattr(
        module, "LOCKED_INHOUSE_IDS_SHA256", module._newline_id_sha256(snapshot_ids)
    )
    return assembly_root, snapshot_root


def _predictions(variant: str, ids: tuple[str, ...] = IDS) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "molecule_id": molecule_id,
                "endpoint": endpoint,
                "variant": variant,
                "prediction": float(index),
            }
            for index, molecule_id in enumerate(ids)
            for endpoint in ENDPOINTS
        ],
        columns=module.PREDICTION_COLUMNS,
    )


def _adapters(ids: tuple[str, ...] = IDS):
    def adapter(**kwargs):
        plan = kwargs["plan"]
        variant = kwargs["variant"]
        root = kwargs["output_dir"]
        members = []
        for expected in plan.members_for(variant):
            if expected["model_family"] == "xgboost":
                model = root / "models" / expected["member_key"] / "model.json"
                model_format = "xgboost_booster"
            else:
                model = root / "models" / expected["member_key"] / "model.ckpt"
                model_format = "chemprop_lightning_checkpoint"
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_bytes(b"verified-model")
            members.append(
                {
                    **dict(expected),
                    "model_files": [model.relative_to(root).as_posix()],
                    "model_artifact": model.relative_to(root).as_posix(),
                    "model_format": model_format,
                    "model_validated": True,
                }
            )
        return {
            "schema": ADAPTER_RESULT_SCHEMA,
            "members": members,
            "predictions": _predictions(variant, ids),
        }

    return {variant: adapter for variant in VARIANTS}


def test_freeze_verifies_hash_grid_gate_and_selected_iterations_epochs(
    tmp_path: Path,
) -> None:
    freeze = _freeze_fixture(tmp_path)
    verified = verify_development_freeze(freeze)
    assert verified.assembly_manifest_sha256 == ASSEMBLY_HASH
    assert verified.gate_sha256 == GATE_HASH
    assert len(verified.selections["xgboost_full"]) == 10
    assert {item["best_iteration"] for item in verified.selections["xgboost_full"]} == {
        17
    }
    assert {item["epochs"] for item in verified.selections["chemprop_full"]} == {23}

    tampered = json.loads(freeze.read_text())
    tampered["required_endpoints"] = ["LogD"]
    _write_json(freeze, tampered)
    with pytest.raises(FrozenRouteError, match="content hash"):
        verify_development_freeze(freeze)


def test_freeze_rejects_path_escape_symlink_payload_tamper_and_missing_epoch(
    tmp_path: Path,
) -> None:
    freeze = _freeze_fixture(tmp_path / "escape")
    value = json.loads(freeze.read_text())
    value["variants"]["xgboost_full"]["files"][0]["path"] = "../escape"
    value["manifest_sha256"] = _canonical(
        {key: item for key, item in value.items() if key != "manifest_sha256"}
    )
    _write_json(freeze, value)
    with pytest.raises(FrozenRouteError, match="path escape"):
        verify_development_freeze(freeze)

    freeze = _freeze_fixture(tmp_path / "tamper")
    value = json.loads(freeze.read_text())
    payload = (
        Path(value["variants"]["xgboost_full"]["root"])
        / value["variants"]["xgboost_full"]["files"][0]["path"]
    )
    payload.write_bytes(payload.read_bytes() + b"x")
    with pytest.raises(FrozenRouteError, match="hash/size mismatch"):
        verify_development_freeze(freeze)

    freeze = _freeze_fixture(tmp_path / "symlink")
    value = json.loads(freeze.read_text())
    payload = (
        Path(value["variants"]["xgboost_full"]["root"])
        / value["variants"]["xgboost_full"]["files"][0]["path"]
    )
    original = payload.with_suffix(".original")
    payload.rename(original)
    payload.symlink_to(original)
    with pytest.raises(FrozenRouteError, match="symlink"):
        verify_development_freeze(freeze)

    freeze = _freeze_fixture(tmp_path / "epoch")
    value = json.loads(freeze.read_text())
    completion = value["variants"]["chemprop_full"]["completion"]
    completion.pop("selected_epochs")
    root = Path(value["variants"]["chemprop_full"]["root"])
    for path in root.rglob("training_*.json"):
        item = json.loads(path.read_text())
        item.pop("selected_epoch", None)
        _write_json(path, item)
    value["variants"]["chemprop_full"]["files"] = _ledger(root)
    unsigned = {key: item for key, item in value.items() if key != "manifest_sha256"}
    value["manifest_sha256"] = _canonical(unsigned)
    _write_json(freeze, value)
    with pytest.raises(FrozenRouteError, match="explicit frozen epoch"):
        verify_development_freeze(freeze)


def test_plan_uses_all_7608_masks_missing_and_never_reselects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = _freeze_fixture(tmp_path / "freeze")
    assembly, snapshot = _patch_formal_inputs(monkeypatch, tmp_path)
    plan = build_frozen_route_plan(freeze, assembly, snapshot)
    assert plan.content["assembly"]["split_counts"] == {
        "train": 5_326,
        "public_validation": 2_282,
    }
    xgb_member = plan.members_for("xgboost_full")[0]
    assert xgb_member["frozen_parameter"] == {
        "best_iteration": 17,
        "n_estimators": 18,
    }
    assert xgb_member["model_config"]["early_stopping_rounds"] is None
    assert xgb_member["fit_contract"]["public_validation_early_stopping"] is False
    assert xgb_member["preprocessing_contract"]["source"] == "official_train_frozen"
    assert (
        xgb_member["preprocessing_contract"]["refit_on_public_validation_permitted"]
        is False
    )
    assert xgb_member["fit_contract"]["fit_splits"] == [
        "train",
        "public_validation",
    ]
    chemprop = plan.members_for("chemprop_full")[0]
    assert chemprop["frozen_parameter"] == {"epochs": 23}
    assert chemprop["fit_contract"]["fit_row_count"] == 7_608
    assert chemprop["fit_contract"]["missing_target_policy"] == "blank_cells_masked"
    assert chemprop["adapter_required"]["selection_validation_generated"] is False


@pytest.mark.parametrize("fault", ("missing", "duplicate", "nonfinite"))
def test_predictions_reject_missing_duplicate_and_nonfinite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    freeze = _freeze_fixture(tmp_path / f"freeze_{fault}")
    assembly, snapshot = _patch_formal_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(module, "_verify_model_artifact", lambda *args, **kwargs: None)
    adapters = _adapters()
    original = adapters["xgboost_full"]

    def broken(**kwargs):
        result = dict(original(**kwargs))
        predictions = result["predictions"].copy()
        if fault == "missing":
            predictions = predictions.iloc[1:].copy()
        elif fault == "duplicate":
            predictions.iloc[1] = predictions.iloc[0]
        else:
            predictions.loc[0, "prediction"] = np.inf
        result["predictions"] = predictions
        return result

    adapters["xgboost_full"] = broken
    with pytest.raises(FrozenRouteError, match="Predictions"):
        run_frozen_route(
            freeze,
            assembly,
            snapshot,
            tmp_path / "output",
            adapters=adapters,
        )
    assert not (tmp_path / "output").exists()


def test_reselection_and_partial_success_marker_are_rejected_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = _freeze_fixture(tmp_path / "freeze_reselect")
    assembly, snapshot = _patch_formal_inputs(monkeypatch, tmp_path)
    adapters = _adapters()
    original = adapters["xgboost_full"]

    def reselected(**kwargs):
        result = dict(original(**kwargs))
        result["members"][0]["frozen_parameter"]["n_estimators"] = 99
        return result

    adapters["xgboost_full"] = reselected
    with pytest.raises(FrozenRouteError, match="freeze-selected parameter"):
        run_frozen_route(
            freeze,
            assembly,
            snapshot,
            tmp_path / "reselected",
            adapters=adapters,
        )
    assert not (tmp_path / "reselected").exists()

    adapters = _adapters()
    original = adapters["xgboost_full"]

    def premature(**kwargs):
        (kwargs["output_dir"] / "success.json").write_text("partial")
        return original(**kwargs)

    adapters["xgboost_full"] = premature
    with pytest.raises(FrozenRouteError, match="completion marker"):
        run_frozen_route(
            freeze,
            assembly,
            snapshot,
            tmp_path / "premature",
            adapters=adapters,
        )
    assert not (tmp_path / "premature").exists()


def test_complete_route_is_552_rows_write_once_and_exactly_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = _freeze_fixture(tmp_path / "freeze_success")
    assembly, snapshot = _patch_formal_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(module, "_verify_model_artifact", lambda *args, **kwargs: None)
    output = tmp_path / "output"
    completed = run_frozen_route(
        freeze, assembly, snapshot, output, adapters=_adapters()
    )
    assert not completed.reused
    predictions = pd.read_csv(completed.predictions_path)
    assert tuple(predictions.columns) == module.PREDICTION_COLUMNS
    assert len(predictions) == 69 * 2 * 4
    assert np.isfinite(predictions["prediction"]).all()
    success = json.loads(completed.success_path.read_text())
    assert set(success["prediction_sha256"]) == set(VARIANTS)
    for variant in VARIANTS:
        wide_path = output / "predictions" / f"{variant}.csv"
        wide = pd.read_csv(wide_path)
        assert tuple(wide.columns) == (
            "IHM_ID",
            "LogD_prediction",
            "KSOL_prediction",
        )
        assert len(wide) == 69
        assert (
            sha256(wide_path.read_bytes()).hexdigest()
            == success["prediction_sha256"][variant]
        )
    assert verify_frozen_route_output(output).content_hash == completed.content_hash
    (output / module.REVIEW_GATE_BASENAME).write_text("{}\n", encoding="ascii")
    (output / module.CONSUMPTION_MARKER_BASENAME).write_text("{}\n", encoding="ascii")
    assert verify_frozen_route_output(output).content_hash == completed.content_hash

    reused = run_frozen_route(freeze, assembly, snapshot, output, adapters=_adapters())
    assert reused.reused

    nested_sidecar = output / "predictions" / module.REVIEW_GATE_BASENAME
    nested_sidecar.write_text("{}\n", encoding="ascii")
    with pytest.raises(FrozenRouteError, match="ledger is incomplete"):
        verify_frozen_route_output(output)
    nested_sidecar.unlink()

    predictions.iloc[:-1].to_csv(completed.predictions_path, index=False)
    with pytest.raises(FrozenRouteError, match="ledger hash/size mismatch"):
        run_frozen_route(freeze, assembly, snapshot, output, adapters=_adapters())


def test_arbitrary_dummy_model_bytes_cannot_claim_route_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = _freeze_fixture(tmp_path / "freeze_dummy")
    assembly, snapshot = _patch_formal_inputs(monkeypatch, tmp_path)
    with pytest.raises(FrozenRouteError, match="not loadable|required to validate"):
        run_frozen_route(
            freeze,
            assembly,
            snapshot,
            tmp_path / "dummy_output",
            adapters=_adapters(),
        )
    assert not (tmp_path / "dummy_output").exists()


def test_inhouse_label_leakage_and_wrong_locked_ids_fail_before_adapters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = _freeze_fixture(tmp_path / "freeze_leak")
    assembly, snapshot = _patch_formal_inputs(monkeypatch, tmp_path)
    monkeypatch.setattr(
        module._inhouse_features,
        "verify_inhouse_feature_snapshot",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            ValueError("feature-only snapshot contains label")
        ),
    )
    with pytest.raises(ValueError, match="label"):
        build_frozen_route_plan(freeze, assembly, snapshot)

    wrong = (*IDS[:-1], "IHM9999999")
    assembly, snapshot = _patch_formal_inputs(
        monkeypatch, tmp_path / "wrong", snapshot_ids=wrong
    )
    monkeypatch.setattr(
        module,
        "LOCKED_INHOUSE_IDS_SHA256",
        sha256(b"locked-original").hexdigest(),
    )
    with pytest.raises(FrozenRouteError, match="locked 69-ID"):
        build_frozen_route_plan(freeze, assembly, snapshot)
