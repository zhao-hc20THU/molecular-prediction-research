from __future__ import annotations

import importlib.metadata
import json
from hashlib import sha256
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
from test_development import (
    _assembly_fixture,
    _folds,
    early_stopping_factory,
    mean_factory,
)

import expansionrx_gpu.training_tasks as task_module
from expansionrx_gpu.development import (
    DEVELOPMENT_SCHEMA,
    load_development_assembly,
    prepare_feature_pair,
)
from expansionrx_gpu.models import ENDPOINTS, FINAL_ENSEMBLE_SEEDS
from expansionrx_gpu.training_tasks import (
    COMMANDS,
    PUBLIC_VALIDATION_COUNTS,
    TASK_SCHEMA,
    build_parser,
    chemprop_prepare_task,
    freeze_development_task,
    make_folds_task,
    morgan_endpoint_task,
    screen_endpoint_task,
    validate_drop_task,
    xgb_development_task,
)


def synthetic_fold_builder(assembly_dir, *, strict_counts=True):
    assembly = load_development_assembly(assembly_dir, strict_counts=strict_counts)
    return _folds(assembly)


def synthetic_fingerprint(smiles):
    return np.tile(np.asarray([0, 1, 1, 0], dtype=np.uint8), (len(smiles), 1))


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _canonical_hash(value: dict) -> str:
    return sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("ascii")
    ).hexdigest()


def _sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _runner_sha() -> str:
    return _sha(Path(task_module.__file__))


def _write_task(path: Path, content: dict) -> str:
    content_hash = _canonical_hash(content)
    _write_json(path, {**content, "content_hash": content_hash})
    return content_hash


def _ledger(
    root: Path,
    *,
    success_name: str,
    omit: set[str] | None = None,
) -> list[dict]:
    omitted = omit or set()
    records = []
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if (
            relative == success_name
            or path.name == "heartbeat.json"
            or relative in omitted
        ):
            continue
        records.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": _sha(path),
            }
        )
    return records


def _write_success(
    root: Path,
    content_hash: str,
    *,
    success_name: str = "success.json",
    omit: set[str] | None = None,
    **extra,
) -> None:
    _write_json(
        root / success_name,
        {
            "status": "success",
            "content_hash": content_hash,
            "files": _ledger(root, success_name=success_name, omit=omit),
            **extra,
        },
    )


def _fake_gate_output(
    root: Path,
    assembly_sha256: str,
    *,
    groups: tuple[str, ...] = (),
    all_noninferior: bool = True,
) -> Path:
    root.mkdir(parents=True)
    validation_hash = sha256(b"public-validation-gate").hexdigest()
    task_content = {
        "schema": TASK_SCHEMA,
        "kind": "validate_drop",
        "runner_implementation_sha256": _runner_sha(),
        "assembly_manifest_sha256": assembly_sha256,
        "screen_task_hashes": [
            sha256(f"screen-{index}".encode()).hexdigest() for index in range(10)
        ],
        "screen_provenance": [
            {
                "endpoint": endpoint,
                "fold": fold,
                "runner_content_hash": sha256(
                    f"runner:{endpoint}:{fold}".encode()
                ).hexdigest(),
                "screen_task_content_hash": sha256(
                    f"screen:{endpoint}".encode()
                ).hexdigest(),
                "execution_mode": "production",
                "estimator_factory": "default",
            }
            for endpoint in ENDPOINTS
            for fold in range(5)
        ],
        "estimator_factory": "default",
        "strict_counts": True,
        "n_bootstrap": 2000,
        "confidence": 0.95,
        "execution_mode": "production",
    }
    task_hash = _write_task(root / "task.json", task_content)
    _write_json(
        root / "accepted_groups.json",
        {
            "schema": TASK_SCHEMA,
            "kind": "accepted_drop_groups",
            "status": "success",
            "gate_complete": True,
            "candidate_drop_groups": list(groups),
            "accepted_drop_groups": list(groups),
            "all_endpoints_noninferior": all_noninferior,
            "validation_content_hash": validation_hash,
            "empty_is_valid": True,
        },
    )
    pd.DataFrame(
        {
            "endpoint": list(ENDPOINTS),
            "noninferior": [all_noninferior] * len(ENDPOINTS),
        }
    ).to_csv(root / "public_validation_noninferiority.csv", index=False)
    _write_success(
        root,
        task_hash,
        candidate_group_count=len(groups),
        accepted_group_count=len(groups),
        all_endpoints_noninferior=all_noninferior,
        validation_content_hash=validation_hash,
    )
    return root


def _gate_record(gate_root: Path) -> dict:
    task = json.loads((gate_root / "task.json").read_text())
    accepted = gate_root / "accepted_groups.json"
    gate = json.loads(accepted.read_text())
    return {
        "path": str(accepted.resolve()),
        "sha256": _sha(accepted),
        "size_bytes": accepted.stat().st_size,
        "task_content_hash": task["content_hash"],
        "assembly_manifest_sha256": task["assembly_manifest_sha256"],
        "validation_content_hash": gate["validation_content_hash"],
        "accepted_group_count": len(gate["accepted_drop_groups"]),
        "gate_complete": True,
    }


def _fake_screen_grid(root: Path, assembly_dir: Path) -> list[Path]:
    assembly = load_development_assembly(assembly_dir, strict_counts=False)
    train_ids = tuple(np.asarray(assembly.model_ids)[assembly.train_mask])
    validation_ids = tuple(
        np.asarray(assembly.model_ids)[assembly.public_validation_mask]
    )
    prepared = prepare_feature_pair(assembly, train_ids, validation_ids)
    groups = tuple(prepared.group_map["group_id"].drop_duplicates().astype(str))
    assert len(groups) > 1
    task_dirs: list[Path] = []
    for endpoint in ENDPOINTS:
        for fold in range(5):
            task_dir = root / endpoint / f"fold_{fold}"
            task_dir.mkdir(parents=True)
            rows = []
            for seed in FINAL_ENSEMBLE_SEEDS:
                for repeat in range(30):
                    for group_index, group in enumerate(groups):
                        gap = -1.0 if group_index == 0 else 1.0
                        rows.append(
                            {
                                "endpoint": endpoint,
                                "fold": fold,
                                "seed": seed,
                                "repeat": repeat,
                                "group_id": group,
                                "raw": gap + 0.1,
                                "shadow_q95": 0.1,
                                "gap": gap,
                                "width_normalized": gap,
                            }
                        )
            pfi_path = task_dir / "pfi_calibrated.csv"
            pd.DataFrame(rows).to_csv(pfi_path, index=False)
            scientific_content = {
                "schema": DEVELOPMENT_SCHEMA,
                "kind": "screening_fold",
                "implementation_sha256": sha256(b"scientific-screen").hexdigest(),
                "assembly_manifest_sha256": assembly.manifest_sha256,
                "endpoint": endpoint,
                "fold": fold,
                "unit": f"{endpoint}:{fold}",
            }
            scientific_hash = _write_task(task_dir / "task.json", scientific_content)
            _write_json(
                task_dir / "success.json",
                {"status": "success", "content_hash": scientific_hash},
            )
            runner_content = {
                "schema": TASK_SCHEMA,
                "kind": "screen_fold_ledger",
                "runner_implementation_sha256": _runner_sha(),
                "scientific_content_hash": scientific_hash,
                "assembly_manifest_sha256": assembly.manifest_sha256,
                "endpoint": endpoint,
                "fold": fold,
                "pfi_calibrated_sha256": _sha(pfi_path),
            }
            runner_hash = _write_task(task_dir / "runner_task.json", runner_content)
            _write_success(
                task_dir,
                runner_hash,
                success_name="runner_success.json",
                scientific_content_hash=scientific_hash,
            )
            task_dirs.append(task_dir)
    return task_dirs


def _public_ids(endpoint: str, *, count: int | None = None) -> list[str]:
    size = PUBLIC_VALIDATION_COUNTS[endpoint] if count is None else count
    return [f"PV-{index:07d}" for index in range(size)]


def _fake_xgboost_variant(
    root: Path,
    feature_set: str,
    assembly_sha256: str,
    gate_record: dict,
    accepted_groups: tuple[str, ...],
    *,
    drops_override: tuple[str, ...] | None = None,
    short_endpoint: str | None = None,
) -> None:
    drops = (
        drops_override
        if drops_override is not None
        else (accepted_groups if feature_set == "reduced" else ())
    )
    variant = f"xgboost_{feature_set}"
    for endpoint in ENDPOINTS:
        campaign = root / endpoint
        campaign.mkdir(parents=True)
        campaign_content = {
            "schema": TASK_SCHEMA,
            "kind": "xgb_development",
            "runner_implementation_sha256": _runner_sha(),
            "assembly_manifest_sha256": assembly_sha256,
            "endpoint": endpoint,
            "feature_set": feature_set,
            "accepted_group_gate": gate_record,
            "drop_groups": list(drops),
            "seeds": list(FINAL_ENSEMBLE_SEEDS),
                "estimator_factory": "default",
                "canonical_assembly_path": str((root / "canonical_assembly").resolve()),
                "strict_counts": True,
                "execution_mode": "production",
        }
        campaign_hash = _write_task(campaign / "task.json", campaign_content)
        for seed in FINAL_ENSEMBLE_SEEDS:
            member = campaign / f"seed_{seed}"
            member.mkdir()
            scientific_hash = sha256(
                f"{variant}:{endpoint}:{seed}".encode()
            ).hexdigest()
            member_content = {
                "schema": TASK_SCHEMA,
                "kind": "model_member",
                "runner_implementation_sha256": _runner_sha(),
                "parent_content_hash": campaign_hash,
                "model_kind": variant,
                "endpoint": endpoint,
                "seed": seed,
                "execution_mode": "production",
                "strict_counts": True,
            }
            member_hash = _write_task(member / "task.json", member_content)
            (member / "estimator.joblib").write_bytes(b"estimator")
            (member / "preprocessor.joblib").write_bytes(b"preprocessor")
            count = (
                PUBLIC_VALIDATION_COUNTS[endpoint] - 1
                if short_endpoint == endpoint
                else None
            )
            ids = _public_ids(endpoint, count=count)
            pd.DataFrame(
                {
                    "Molecule Name": ids,
                    "endpoint": [endpoint] * len(ids),
                    "prediction": np.linspace(0.0, 1.0, len(ids)),
                }
            ).to_csv(member / "validation_predictions.csv", index=False)
            _write_json(
                member / "metadata.json",
                {
                    "schema": TASK_SCHEMA,
                    "kind": "xgboost_development_member",
                    "model_kind": variant,
                    "endpoint": endpoint,
                    "seed": seed,
                    "feature_set": feature_set,
                    "feature_names": ["rdkit__safe"],
                    "dropped_groups": list(drops),
                    "scientific_content_hash": scientific_hash,
                    "best_iteration": 17,
                    "frozen_parameters": {},
                },
            )
            _write_success(
                member,
                member_hash,
                endpoint=endpoint,
                seed=seed,
                feature_set=feature_set,
                best_iteration=17,
                scientific_content_hash=scientific_hash,
            )
        _write_success(
            campaign,
            campaign_hash,
            endpoint=endpoint,
            seeds=list(FINAL_ENSEMBLE_SEEDS),
            reused_seeds=[],
        )


def _fake_chemprop_variant(
    root: Path,
    feature_set: str,
    assembly_sha256: str,
    gate_record: dict,
    accepted_groups: tuple[str, ...],
    *,
    assembly_override: str | None = None,
) -> None:
    member_assembly = assembly_override or assembly_sha256
    drops = accepted_groups if feature_set == "reduced" else ()
    for seed in FINAL_ENSEMBLE_SEEDS:
        member = root / f"seed_{seed}"
        member.mkdir(parents=True)
        scientific_content = {
            "schema": DEVELOPMENT_SCHEMA,
            "kind": "chemprop_artifacts",
            "implementation_sha256": sha256(b"scientific-chemprop").hexdigest(),
            "assembly_manifest_sha256": member_assembly,
            "variant": feature_set,
            "seed": seed,
            "drop_groups": list(drops),
            "required_chemprop_version": "2.2.4",
        }
        scientific_hash = _write_task(member / "task.json", scientific_content)
        _write_json(
            member / "success.json",
            {
                "status": "success",
                "execution": "not_started",
                "content_hash": scientific_hash,
            },
        )
        pd.DataFrame({"feature_name": ["rdkit__safe"], "family": ["RDKit"]}).to_csv(
            member / "descriptor_features.csv", index=False
        )
        _write_json(
            member / "chemprop_command.json",
            {"execution": "not_started", "argv": ["chemprop", "train"]},
        )
        runner_content = {
            "schema": TASK_SCHEMA,
            "kind": "chemprop_prepare",
            "runner_implementation_sha256": _runner_sha(),
            "assembly_manifest_sha256": member_assembly,
            "feature_set": feature_set,
            "seed": seed,
            "accepted_group_gate": gate_record,
            "drop_groups": list(drops),
            "strict_counts": True,
            "execution": "not_started",
            "execution_mode": "production",
        }
        runner_hash = _write_task(member / "runner_task.json", runner_content)
        _write_success(
            member,
            runner_hash,
            success_name="runner_success.json",
            execution="not_started",
            prepared_content_hash=scientific_hash,
        )

        training_content = {
            "schema": TASK_SCHEMA,
            "kind": "chemprop_development_member",
            "assembly_manifest_sha256": member_assembly,
            "feature_set": feature_set,
            "seed": seed,
            "accepted_group_gate": gate_record,
            "drop_groups": list(drops),
            "endpoints": list(ENDPOINTS),
        }
        training_hash = _write_task(member / "training_task.json", training_content)
        model_dir = member / "model"
        model_dir.mkdir()
        (model_dir / "model.ckpt").write_bytes(b"model")
        prediction_parts = []
        for endpoint in ENDPOINTS:
            ids = _public_ids(endpoint)
            prediction_parts.append(
                pd.DataFrame(
                    {
                        "Molecule Name": ids,
                        "endpoint": [endpoint] * len(ids),
                        "prediction": np.linspace(0.0, 1.0, len(ids)),
                    }
                )
            )
        pd.concat(prediction_parts, ignore_index=True).to_csv(
            member / "validation_predictions.csv", index=False
        )
        _write_success(
            member,
            training_hash,
            success_name="training_success.json",
            execution="completed",
        )


def _fake_four_variants(
    root: Path,
    assembly_sha256: str,
    gate_root: Path,
    accepted_groups: tuple[str, ...],
    *,
    chemprop_full_assembly: str | None = None,
    xgb_reduced_drops: tuple[str, ...] | None = None,
    xgb_full_short_endpoint: str | None = None,
) -> dict[str, Path]:
    gate_record = _gate_record(gate_root)
    variants = {
        "xgboost_full": root / "xgboost_full",
        "xgboost_reduced": root / "xgboost_reduced",
        "chemprop_full": root / "chemprop_full",
        "chemprop_reduced": root / "chemprop_reduced",
    }
    _fake_xgboost_variant(
        variants["xgboost_full"],
        "full",
        assembly_sha256,
        gate_record,
        accepted_groups,
        short_endpoint=xgb_full_short_endpoint,
    )
    _fake_xgboost_variant(
        variants["xgboost_reduced"],
        "reduced",
        assembly_sha256,
        gate_record,
        accepted_groups,
        drops_override=xgb_reduced_drops,
    )
    _fake_chemprop_variant(
        variants["chemprop_full"],
        "full",
        assembly_sha256,
        gate_record,
        accepted_groups,
        assembly_override=chemprop_full_assembly,
    )
    _fake_chemprop_variant(
        variants["chemprop_reduced"],
        "reduced",
        assembly_sha256,
        gate_record,
        accepted_groups,
    )
    return variants


def test_module_cli_exposes_only_strict_single_stage_commands() -> None:
    assert COMMANDS == (
        "make-folds",
        "screen-endpoint",
        "morgan-endpoint",
        "validate-drop",
        "xgb-development",
        "chemprop-prepare",
        "freeze-development",
    )
    parser = build_parser()
    assert (
        parser.parse_args(
            [
                "make-folds",
                "--assembly-dir",
                "assembly",
                "--output-dir",
                "folds",
            ]
        ).command
        == "make-folds"
    )
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "make-folds",
                "--assembly-dir",
                "assembly",
                "--output-dir",
                "folds",
                "--no-strict-counts",
            ]
        )


def test_make_folds_and_screen_endpoint_write_complete_ledgers(
    tmp_path: Path,
) -> None:
    assembly_dir = _assembly_fixture(tmp_path / "assembly")
    fold_output = tmp_path / "fold_task"
    first = make_folds_task(
        assembly_dir,
        fold_output,
        strict_counts=False,
        fold_builder=synthetic_fold_builder,
    )
    assert not first.reused
    assert set(pd.read_csv(fold_output / "folds.csv")["fold"]) == set(range(5))
    assert make_folds_task(
        assembly_dir,
        fold_output,
        strict_counts=False,
        fold_builder=synthetic_fold_builder,
    ).reused

    screen = screen_endpoint_task(
        assembly_dir,
        fold_output / "folds.csv",
        tmp_path / "screen_logd",
        endpoint="LogD",
        estimator_factory=early_stopping_factory,
        strict_counts=False,
    )
    assert not screen.reused
    for fold in range(5):
        member = screen.output / f"fold_{fold}"
        runner_success = json.loads((member / "runner_success.json").read_text())
        assert any(
            record["path"] == "pfi_calibrated.csv" for record in runner_success["files"]
        )
    assert (
        json.loads((screen.output / "heartbeat.json").read_text())["state"]
        == "complete"
    )
    assert screen_endpoint_task(
        assembly_dir,
        fold_output / "folds.csv",
        tmp_path / "screen_logd",
        endpoint="LogD",
        estimator_factory=early_stopping_factory,
        strict_counts=False,
    ).reused


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_reviewed_legacy_runner_is_limited_to_exact_s0_screen_ledgers(
    tmp_path: Path, endpoint: str
) -> None:
    assembly_dir = _assembly_fixture(tmp_path / "assembly")
    screen_dirs = _fake_screen_grid(tmp_path / "screens", assembly_dir)
    fold_dir = next(
        path
        for path in screen_dirs
        if json.loads((path / "task.json").read_text())["endpoint"] == endpoint
        and json.loads((path / "task.json").read_text())["fold"] == 0
    )
    scientific = json.loads((fold_dir / "task.json").read_text())
    scientific.pop("content_hash")
    scientific["assembly_manifest_sha256"] = (
        task_module.S0_LEGACY_SCREEN_ASSEMBLY_SHA256
    )
    scientific_hash = _write_task(fold_dir / "task.json", scientific)
    _write_json(
        fold_dir / "success.json",
        {"status": "success", "content_hash": scientific_hash},
    )
    legacy_sha = task_module.S0_LEGACY_SCREEN_RUNNER_SHA256
    assert isinstance(legacy_sha, str)
    assert len(legacy_sha) == 64

    parent_content = {
        "schema": TASK_SCHEMA,
        "kind": "screen_endpoint",
        "runner_implementation_sha256": legacy_sha,
        "execution_mode": "production",
        "strict_counts": True,
        "estimator_factory": "default",
        "assembly_manifest_sha256": task_module.S0_LEGACY_SCREEN_ASSEMBLY_SHA256,
        "endpoint": endpoint,
        "folds": list(range(5)),
        "model_seeds": list(FINAL_ENSEMBLE_SEEDS),
        "folds_sha256": task_module.S0_LEGACY_SCREEN_FOLDS_SHA256,
    }
    parent_path = fold_dir.parent / "task.json"
    parent_hash = _write_task(parent_path, parent_content)
    assert parent_hash == task_module.S0_LEGACY_SCREEN_PARENT_SHA256[endpoint]

    runner_content = json.loads((fold_dir / "runner_task.json").read_text())
    runner_content.pop("content_hash")
    runner_content.update(
        {
            "runner_implementation_sha256": legacy_sha,
            "scientific_content_hash": scientific_hash,
            "assembly_manifest_sha256": (
                task_module.S0_LEGACY_SCREEN_ASSEMBLY_SHA256
            ),
            "execution_mode": "production",
            "strict_counts": True,
            "estimator_factory": "default",
            "screen_task_content_hash": parent_hash,
        }
    )
    runner_hash = _write_task(fold_dir / "runner_task.json", runner_content)
    _write_success(
        fold_dir,
        runner_hash,
        success_name="runner_success.json",
        scientific_content_hash=runner_content["scientific_content_hash"],
    )

    validated = task_module._validate_screen_fold(fold_dir)
    assert validated["endpoint"] == endpoint
    provenance = task_module._screen_provenance([fold_dir])
    assert provenance == [
        {
            "endpoint": endpoint,
            "fold": 0,
            "runner_content_hash": runner_hash,
            "screen_task_content_hash": parent_hash,
            "execution_mode": "production",
            "estimator_factory": "default",
        }
    ]
    with pytest.raises(ValueError, match="this task-runner version"):
        task_module._require_current_runner(parent_content, parent_path)
    with pytest.raises(ValueError, match="this task-runner version"):
        task_module._ensure_screen_fold_ledger(
            fold_dir,
            execution_mode="production",
            screen_task_content_hash=parent_hash,
            strict_counts=True,
            estimator_factory="default",
        )

    current_parent = dict(parent_content)
    current_parent["runner_implementation_sha256"] = _runner_sha()
    _write_task(parent_path, current_parent)
    with pytest.raises(ValueError, match="runner versions differ"):
        task_module._screen_provenance([fold_dir])
    assert _write_task(parent_path, parent_content) == parent_hash

    unknown = dict(runner_content)
    unknown["runner_implementation_sha256"] = sha256(b"unknown-runner").hexdigest()
    unknown_hash = _write_task(fold_dir / "runner_task.json", unknown)
    _write_success(
        fold_dir,
        unknown_hash,
        success_name="runner_success.json",
        scientific_content_hash=unknown["scientific_content_hash"],
    )
    with pytest.raises(ValueError, match="compatible task-runner"):
        task_module._validate_screen_fold(fold_dir)

    nonproduction = dict(parent_content)
    nonproduction["execution_mode"] = "test_injected"
    with pytest.raises(ValueError, match="exact production contract"):
        task_module._require_screen_compatible_runner(nonproduction, parent_path)
    nonscreen = dict(parent_content)
    nonscreen["kind"] = "validate_drop"
    with pytest.raises(ValueError, match="exact production contract"):
        task_module._require_screen_compatible_runner(nonscreen, parent_path)
    wrong_assembly = dict(parent_content)
    wrong_assembly["assembly_manifest_sha256"] = sha256(b"other-assembly").hexdigest()
    with pytest.raises(ValueError, match="exact production contract"):
        task_module._require_screen_compatible_runner(wrong_assembly, parent_path)
    wrong_folds = {**parent_content, "content_hash": parent_hash}
    wrong_folds["folds_sha256"] = sha256(b"other-folds").hexdigest()
    with pytest.raises(ValueError, match="endpoint contract is incomplete"):
        task_module._require_screen_compatible_runner(wrong_folds, parent_path)
    wrong_parent = dict(runner_content)
    wrong_parent["screen_task_content_hash"] = sha256(b"other-parent").hexdigest()
    with pytest.raises(ValueError, match="fold contract is incomplete"):
        task_module._require_screen_compatible_runner(wrong_parent, parent_path)


def test_validate_drop_gate_is_consumed_by_full_and_reduced_tasks(
    tmp_path: Path,
) -> None:
    assembly_dir = _assembly_fixture(tmp_path / "assembly")
    screen_dirs = _fake_screen_grid(tmp_path / "screens", assembly_dir)
    validated = validate_drop_task(
        assembly_dir,
        screen_dirs,
        tmp_path / "drop_gate",
        estimator_factory=mean_factory,
        strict_counts=False,
        n_bootstrap=30,
    )
    gate = json.loads((validated.output / "accepted_groups.json").read_text())
    assert gate["gate_complete"]
    assert gate["accepted_drop_groups"] == gate["candidate_drop_groups"]

    xgb = xgb_development_task(
        assembly_dir,
        tmp_path / "xgb_reduced",
        endpoint="LogD",
        feature_set="reduced",
        accepted_groups=validated.output,
        estimator_factory=early_stopping_factory,
        strict_counts=False,
    )
    assert all(
        (xgb.output / f"seed_{seed}" / "preprocessor.joblib").is_file()
        for seed in FINAL_ENSEMBLE_SEEDS
    )
    prepared = chemprop_prepare_task(
        assembly_dir,
        tmp_path / "chemprop_full",
        feature_set="full",
        seed=FINAL_ENSEMBLE_SEEDS[0],
        accepted_groups=validated.output,
        strict_counts=False,
    )
    assert (
        json.loads((prepared.output / "runner_success.json").read_text())["execution"]
        == "not_started"
    )

    morgan = morgan_endpoint_task(
        assembly_dir,
        tmp_path / "morgan",
        endpoint="KSOL",
        estimator_factory=mean_factory,
        fingerprint_builder=synthetic_fingerprint,
        strict_counts=False,
    )
    assert all(
        (morgan.output / f"seed_{seed}" / "estimator.joblib").is_file()
        for seed in FINAL_ENSEMBLE_SEEDS
    )


def test_forged_or_noninferiority_failed_gate_is_rejected(tmp_path: Path) -> None:
    assembly_dir = _assembly_fixture(tmp_path / "assembly")
    assembly = load_development_assembly(assembly_dir, strict_counts=False)
    forged = tmp_path / "forged"
    forged.mkdir()
    _write_json(
        forged / "accepted_groups.json",
        {
            "status": "success",
            "gate_complete": True,
            "accepted_drop_groups": [],
        },
    )
    with pytest.raises(ValueError, match="task.json"):
        xgb_development_task(
            assembly_dir,
            tmp_path / "forged_xgb",
            endpoint="LogD",
            feature_set="reduced",
            accepted_groups=forged,
            estimator_factory=mean_factory,
            strict_counts=False,
        )

    failed = _fake_gate_output(
        tmp_path / "failed_gate",
        assembly.manifest_sha256,
        groups=("RDKit::drop",),
        all_noninferior=False,
    )
    with pytest.raises(ValueError, match="noninferiority"):
        chemprop_prepare_task(
            assembly_dir,
            tmp_path / "failed_chemprop",
            feature_set="reduced",
            seed=FINAL_ENSEMBLE_SEEDS[0],
            accepted_groups=failed,
            strict_counts=False,
        )

    empty = _fake_gate_output(tmp_path / "empty_gate", assembly.manifest_sha256)
    empty_prepared = chemprop_prepare_task(
        assembly_dir,
        tmp_path / "empty_reduced_chemprop",
        feature_set="reduced",
        seed=FINAL_ENSEMBLE_SEEDS[0],
        accepted_groups=empty,
        strict_counts=False,
    )
    assert (
        json.loads((empty_prepared.output / "runner_task.json").read_text())[
            "drop_groups"
        ]
        == []
    )

    valid = _fake_gate_output(tmp_path / "tampered_gate", assembly.manifest_sha256)
    gate = json.loads((valid / "accepted_groups.json").read_text())
    gate["accepted_drop_groups"] = ["RDKit::forged"]
    _write_json(valid / "accepted_groups.json", gate)
    with pytest.raises(ValueError, match="payload hash mismatch"):
        xgb_development_task(
            assembly_dir,
            tmp_path / "tampered_xgb",
            endpoint="LogD",
            feature_set="full",
            accepted_groups=valid,
            estimator_factory=mean_factory,
            strict_counts=False,
        )


def test_screen_pfi_tamper_and_incomplete_ledger_are_rejected(
    tmp_path: Path,
) -> None:
    assembly_dir = _assembly_fixture(tmp_path / "assembly")
    tampered = _fake_screen_grid(tmp_path / "tampered", assembly_dir)
    pfi_path = tampered[0] / "pfi_calibrated.csv"
    frame = pd.read_csv(pfi_path)
    frame.loc[0, "gap"] = 999.0
    frame.to_csv(pfi_path, index=False)
    with pytest.raises(ValueError, match="payload hash mismatch"):
        validate_drop_task(
            assembly_dir,
            tampered,
            tmp_path / "tampered_output",
            estimator_factory=mean_factory,
            strict_counts=False,
            n_bootstrap=30,
        )

    incomplete = _fake_screen_grid(tmp_path / "incomplete", assembly_dir)
    success_path = incomplete[0] / "runner_success.json"
    success = json.loads(success_path.read_text())
    success["files"] = [
        record for record in success["files"] if record["path"] != "pfi_calibrated.csv"
    ]
    _write_json(success_path, success)
    with pytest.raises(ValueError, match="ledger is incomplete"):
        validate_drop_task(
            assembly_dir,
            incomplete,
            tmp_path / "incomplete_output",
            estimator_factory=mean_factory,
            strict_counts=False,
            n_bootstrap=30,
        )


def _allow_synthetic_freeze_artifacts(*_args, **_kwargs) -> None:
    """Contract fixtures are not serialized production models."""


def test_chemprop_best_pt_uses_official_portable_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"portable")
    calls: list[Path] = []

    class FakeMPNN:
        pass

    def load_model(path):
        calls.append(Path(path))
        return FakeMPNN()

    chemprop = ModuleType("chemprop")
    chemprop.__path__ = []  # type: ignore[attr-defined]
    models = ModuleType("chemprop.models")
    models.MPNN = FakeMPNN  # type: ignore[attr-defined]
    models.load_model = load_model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "chemprop", chemprop)
    monkeypatch.setitem(sys.modules, "chemprop.models", models)

    result = task_module._load_chemprop_portable_model(checkpoint)
    assert type(result) is FakeMPNN
    assert calls == [checkpoint]

    models.load_model = lambda _path: object()  # type: ignore[attr-defined]
    with pytest.raises(TypeError, match="exact MPNN"):
        task_module._load_chemprop_portable_model(checkpoint)


def test_real_portable_chemprop_artifact_and_runner_success_contract(
    tmp_path: Path,
) -> None:
    pytest.importorskip("chemprop")
    if importlib.metadata.version("chemprop") != "2.2.4":
        pytest.skip("formal artifact regression is pinned to chemprop==2.2.4")
    from chemprop import models, nn
    from chemprop.models import save_model
    from expansionrx_gpu import chemprop_runner

    member = tmp_path / "member"
    checkpoint = member / "model" / "model_0" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    model = models.MPNN(
        nn.BondMessagePassing(),
        nn.NormAggregation(),
        nn.RegressionFFN(n_tasks=2),
    )
    save_model(checkpoint, model, list(ENDPOINTS))
    _write_json(
        member / "chemprop_command.json",
        {"argv": ["chemprop", "train", "--no-descriptor-scaling"]},
    )
    training_task = {
        "runner_implementation_sha256": task_module._sha256_file(
            Path(chemprop_runner.__file__)
        )
    }
    success = {
        "selected_epoch_count": 3,
        "chemprop_version": "2.2.4",
        "public_validation_replay": (
            chemprop_runner.PUBLIC_VALIDATION_REPLAY_CONTRACT
        ),
    }
    task_module._validate_chemprop_member_artifacts(
        member,
        runner_task={},
        training_task=training_task,
        training_success=success,
    )

    missing_contract = dict(success)
    missing_contract.pop("public_validation_replay")
    with pytest.raises(ValueError, match="deferred"):
        task_module._validate_chemprop_member_artifacts(
            member,
            runner_task={},
            training_task=training_task,
            training_success=missing_contract,
        )


def test_freeze_accepts_only_complete_common_provenance_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(task_module, "_load_xgb_replay_assembly", lambda *_: object())
    monkeypatch.setattr(
        task_module, "_validate_xgboost_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    monkeypatch.setattr(
        task_module, "_validate_chemprop_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    assembly_hash = sha256(b"official-assembly").hexdigest()
    accepted_groups = ("RDKit::drop",)
    gate_root = _fake_gate_output(
        tmp_path / "gate",
        assembly_hash,
        groups=accepted_groups,
        all_noninferior=True,
    )
    variants = _fake_four_variants(
        tmp_path / "variants", assembly_hash, gate_root, accepted_groups
    )
    frozen = freeze_development_task(
        variants, gate_root, tmp_path / "development_manifest.json"
    )
    assert not frozen.reused
    manifest = json.loads(frozen.manifest.read_text())
    assert set(manifest["variants"]) == set(variants)
    assert all(
        record["completion"]["assembly_manifest_sha256"] == assembly_hash
        for record in manifest["variants"].values()
    )
    assert freeze_development_task(
        variants, gate_root, tmp_path / "development_manifest.json"
    ).reused


@pytest.mark.parametrize(
    ("case", "match"),
    (
        ("member_ledger", "payload hash mismatch|ledger is incomplete"),
        ("cross_assembly", "assembly manifest"),
        ("wrong_reduced_drop", "campaign contract mismatch"),
        ("short_prediction", "2270 unique"),
    ),
)
def test_freeze_rejects_forged_member_chains(
    tmp_path: Path, case: str, match: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(task_module, "_load_xgb_replay_assembly", lambda *_: object())
    monkeypatch.setattr(
        task_module, "_validate_xgboost_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    monkeypatch.setattr(
        task_module, "_validate_chemprop_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    assembly_hash = sha256(b"official-assembly").hexdigest()
    accepted_groups = ("RDKit::drop",)
    gate_root = _fake_gate_output(
        tmp_path / "gate",
        assembly_hash,
        groups=accepted_groups,
        all_noninferior=True,
    )
    variants = _fake_four_variants(
        tmp_path / "variants",
        assembly_hash,
        gate_root,
        accepted_groups,
        chemprop_full_assembly=(
            sha256(b"other-assembly").hexdigest() if case == "cross_assembly" else None
        ),
        xgb_reduced_drops=(
            ("RDKit::different",) if case == "wrong_reduced_drop" else None
        ),
        xgb_full_short_endpoint=("LogD" if case == "short_prediction" else None),
    )
    if case == "member_ledger":
        member_success = (
            variants["xgboost_full"]
            / "LogD"
            / f"seed_{FINAL_ENSEMBLE_SEEDS[0]}"
            / "success.json"
        )
        success = json.loads(member_success.read_text())
        success["files"] = [
            record for record in success["files"] if record["path"] != "metadata.json"
        ]
        _write_json(member_success, success)
    with pytest.raises(ValueError, match=match):
        freeze_development_task(variants, gate_root, tmp_path / f"{case}_manifest.json")


def test_freeze_rejects_a_different_supplied_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(task_module, "_load_xgb_replay_assembly", lambda *_: object())
    monkeypatch.setattr(
        task_module, "_validate_xgboost_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    monkeypatch.setattr(
        task_module, "_validate_chemprop_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    assembly_hash = sha256(b"official-assembly").hexdigest()
    accepted_groups = ("RDKit::drop",)
    gate_root = _fake_gate_output(
        tmp_path / "gate",
        assembly_hash,
        groups=accepted_groups,
        all_noninferior=True,
    )
    variants = _fake_four_variants(
        tmp_path / "variants", assembly_hash, gate_root, accepted_groups
    )
    other_gate = _fake_gate_output(
        tmp_path / "other_gate",
        assembly_hash,
        groups=accepted_groups,
        all_noninferior=True,
    )
    with pytest.raises(ValueError, match="campaign contract mismatch|prepare contract"):
        freeze_development_task(
            variants, other_gate, tmp_path / "wrong_gate_manifest.json"
        )


def test_freeze_rejects_test_execution_mode_even_with_artifact_validators_patched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assembly_hash = sha256(b"official-assembly").hexdigest()
    gate_root = _fake_gate_output(tmp_path / "gate", assembly_hash)
    variants = _fake_four_variants(tmp_path / "variants", assembly_hash, gate_root, ())
    task_path = gate_root / "task.json"
    task = json.loads(task_path.read_text())
    task["execution_mode"] = "test_injected"
    task.pop("content_hash")
    task_hash = _write_task(task_path, task)
    _write_success(
        gate_root,
        task_hash,
        candidate_group_count=0,
        accepted_group_count=0,
        all_endpoints_noninferior=True,
        validation_content_hash=sha256(b"public-validation-gate").hexdigest(),
    )
    monkeypatch.setattr(task_module, "_load_xgb_replay_assembly", lambda *_: object())
    monkeypatch.setattr(
        task_module, "_validate_xgboost_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    monkeypatch.setattr(
        task_module, "_validate_chemprop_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    with pytest.raises(ValueError, match="test-injected"):
        freeze_development_task(variants, gate_root, tmp_path / "manifest.json")


def test_freeze_rejects_synthetic_factory_and_unloadable_estimator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assembly_hash = sha256(b"official-assembly").hexdigest()
    gate_root = _fake_gate_output(tmp_path / "gate", assembly_hash)
    variants = _fake_four_variants(tmp_path / "variants", assembly_hash, gate_root, ())
    monkeypatch.setattr(task_module, "_load_xgb_replay_assembly", lambda *_: object())
    with pytest.raises(ValueError, match="joblib artifact cannot be loaded"):
        freeze_development_task(variants, gate_root, tmp_path / "bad_estimator.json")

    campaign_path = variants["xgboost_full"] / "LogD" / "task.json"
    campaign = json.loads(campaign_path.read_text())
    campaign["estimator_factory"] = "synthetic.factory"
    campaign.pop("content_hash")
    _write_task(campaign_path, campaign)
    with pytest.raises(ValueError, match="default estimator_factory"):
        freeze_development_task(variants, gate_root, tmp_path / "synthetic_factory.json")


def test_freeze_rejects_dummy_chemprop_best_pt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assembly_hash = sha256(b"official-assembly").hexdigest()
    gate_root = _fake_gate_output(tmp_path / "gate", assembly_hash)
    variants = _fake_four_variants(tmp_path / "variants", assembly_hash, gate_root, ())
    monkeypatch.setattr(task_module, "_load_xgb_replay_assembly", lambda *_: object())
    monkeypatch.setattr(
        task_module, "_validate_xgboost_member_artifacts", _allow_synthetic_freeze_artifacts
    )
    with pytest.raises(ValueError, match="best.pt"):
        freeze_development_task(variants, gate_root, tmp_path / "dummy_best_pt.json")
