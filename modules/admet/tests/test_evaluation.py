from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

import expansionrx_gpu.evaluation as module
from expansionrx_gpu.evaluation import (
    CONSUMPTION_MARKER_BASENAME,
    INHOUSE_TARGET_SCALE,
    REVIEW_GATE_BASENAME,
    REVIEW_GATE_SCHEMA,
    TEST_CONSUMPTION_SCHEMA,
    VARIANTS,
    TestBoundaryError,
    _id_set_sha256,
    _reserve_consumption_marker,
    evaluate_inhouse_once,
)


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ids() -> list[str]:
    values = [f"IHM{i:07d}" for i in range(69)]
    values[7] = "IHM0001917"
    return sorted(values)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )


def _labels(path: Path, ids: list[str]) -> Path:
    missing = set(ids[:7])
    pd.DataFrame(
        {
            "IHM_ID": ids,
            "LogD": [
                "" if value in missing else index / 10
                for index, value in enumerate(ids)
            ],
            "KSOL_log10_uM": [index / 20 for index in range(69)],
        }
    ).to_csv(path, index=False)
    return path


def _fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, output_name: str = "evaluation"
) -> SimpleNamespace:
    ids = _ids()
    locked_hash = _id_set_sha256(ids)
    freeze = tmp_path / "freeze.json"
    _write_json(freeze, {"fixture": "fully verified by patched strict verifier"})
    freeze_hash = hashlib.sha256(b"verified development freeze").hexdigest()
    snapshot_hash = hashlib.sha256(b"verified feature snapshot").hexdigest()
    route_hash = hashlib.sha256(b"verified frozen route").hexdigest()

    snapshot = (tmp_path / "feature_snapshot").resolve()
    snapshot.mkdir()
    _write_json(snapshot / "metadata.json", {"IHM_ID": ids})
    route = (tmp_path / "frozen_route").resolve()
    (route / "predictions").mkdir(parents=True)
    prediction_hashes: dict[str, str] = {}
    prediction_paths: dict[str, Path] = {}
    for offset, variant in enumerate(VARIANTS):
        path = route / "predictions" / f"{variant}.csv"
        pd.DataFrame(
            {
                "IHM_ID": ids,
                "LogD_prediction": [index / 10 + offset / 100 for index in range(69)],
                "KSOL_prediction": [index / 20 - offset / 100 for index in range(69)],
            }
        ).to_csv(path, index=False, lineterminator="\n")
        prediction_paths[variant] = path
        prediction_hashes[variant] = _hash(path)
    _write_json(
        route / "plan.json",
        {
            "freeze_manifest_sha256": freeze_hash,
            "feature_snapshot_manifest_sha256": snapshot_hash,
            "inhouse": {
                "molecule_ids": ids,
                "molecule_ids_sha256": locked_hash,
            },
        },
    )
    _write_json(
        route / "success.json",
        {
            "status": "success",
            "content_hash": route_hash,
            "prediction_sha256": prediction_hashes,
        },
    )
    calls = {"freeze": 0, "route": 0, "snapshot": 0}

    def verify_freeze(value):
        calls["freeze"] += 1
        assert Path(value).resolve() == freeze.resolve()
        return SimpleNamespace(
            path=freeze.resolve(),
            manifest_sha256=freeze_hash,
            manifest={"manifest_sha256": freeze_hash},
        )

    def verify_route(value):
        calls["route"] += 1
        assert Path(value).resolve() == route
        return SimpleNamespace(output_dir=route, content_hash=route_hash)

    def verify_snapshot(value, *, verify_sources):
        calls["snapshot"] += 1
        assert verify_sources is False
        assert Path(value).resolve() == snapshot
        return SimpleNamespace(
            output_dir=snapshot,
            manifest_sha256=snapshot_hash,
            molecule_count=69,
        )

    monkeypatch.setattr(module, "LOCKED_INHOUSE_IDS_SHA256", locked_hash)
    monkeypatch.setattr(
        module._frozen_route, "verify_development_freeze", verify_freeze
    )
    monkeypatch.setattr(
        module._frozen_route, "verify_frozen_route_output", verify_route
    )
    monkeypatch.setattr(
        module._inhouse_features,
        "verify_inhouse_feature_snapshot",
        verify_snapshot,
    )
    monkeypatch.setattr(
        module._inhouse_features,
        "validate_inhouse_ids",
        lambda values: tuple(sorted(str(value) for value in values)),
    )
    labels = _labels(tmp_path / "labels.csv", ids)
    output = (tmp_path / output_name).resolve()
    marker = route / CONSUMPTION_MARKER_BASENAME

    def write_gate(
        *,
        evaluation_output: Path = output,
        updates: dict | None = None,
        path: Path | None = None,
    ) -> Path:
        value = {
            "schema": REVIEW_GATE_SCHEMA,
            "decision": "approved",
            "fresh_nonforked_task": True,
            "review_task_id": "fresh-independent-review-task",
            "checks": {
                "code_tests": True,
                "server_smoke": True,
                "resource_contract": True,
                "data_boundary": True,
                "snapshot_integrity": True,
            },
            "freeze_manifest_sha256": freeze_hash,
            "freeze_manifest_file_sha256": _hash(freeze),
            "frozen_route_content_hash": route_hash,
            "frozen_route_success_sha256": _hash(route / "success.json"),
            "frozen_route_output": str(route),
            "feature_snapshot_directory": str(snapshot),
            "feature_snapshot_sha256": snapshot_hash,
            "prediction_sha256": prediction_hashes,
            "inhouse_ids_sha256": locked_hash,
            "target_scale": INHOUSE_TARGET_SCALE,
            "logd_missing_ids_sha256": _id_set_sha256(ids[:7]),
            "evaluation_output_directory": str(evaluation_output),
            "canonical_consumption_marker": str(marker),
        }
        if updates:
            value.update(updates)
        destination = path or route / REVIEW_GATE_BASENAME
        _write_json(destination, value)
        return destination

    gate = write_gate()
    return SimpleNamespace(
        ids=ids,
        route=route,
        snapshot=snapshot,
        freeze=freeze,
        labels=labels,
        output=output,
        marker=marker,
        gate=gate,
        predictions=prediction_paths,
        prediction_hashes=prediction_hashes,
        write_gate=write_gate,
        calls=calls,
    )


def _evaluate(fixture: SimpleNamespace, **updates):
    arguments = {
        "frozen_route_output": fixture.route,
        "feature_snapshot_dir": fixture.snapshot,
        "labels_path": fixture.labels,
        "review_gate_path": fixture.gate,
        "freeze_manifest_path": fixture.freeze,
        "output_directory": fixture.output,
        "consumption_marker": fixture.marker,
        "n_bootstrap": 3,
    }
    arguments.update(updates)
    return evaluate_inhouse_once(**arguments)


def test_formal_evaluation_reverifies_route_freeze_snapshot_and_canonical_csvs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    result = _evaluate(fixture)
    metrics = json.loads(result.metrics_path.read_text())
    reservation = json.loads(fixture.marker.read_text())
    completion = json.loads(
        (result.output_directory / "consumption_completion.json").read_text()
    )
    assert fixture.calls == {"freeze": 2, "route": 2, "snapshot": 1}
    assert metrics["prediction_rows"] == 69 * 2 * 4
    assert reservation["state"] == "reserved"
    assert reservation["frozen_route_content_hash"]
    assert "labels_sha256" not in reservation
    assert completion["state"] == "completed"
    assert completion["prediction_sha256"] == fixture.prediction_hashes


def test_arbitrary_prediction_csvs_and_tampered_canonical_csv_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    with pytest.raises(TestBoundaryError, match="Arbitrary prediction_paths"):
        _evaluate(fixture, prediction_paths=fixture.predictions)
    assert not fixture.marker.exists()

    fixture.predictions["xgboost_full"].write_text("forged\n", encoding="ascii")
    with pytest.raises(TestBoundaryError, match="prediction hash changed"):
        _evaluate(fixture)
    assert not fixture.marker.exists()


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("freeze_manifest_sha256", "1" * 64),
        ("frozen_route_content_hash", "2" * 64),
        ("frozen_route_success_sha256", "3" * 64),
        ("feature_snapshot_sha256", "4" * 64),
        ("inhouse_ids_sha256", "5" * 64),
        ("decision", "rejected"),
        ("review_task_id", ""),
    ),
)
def test_review_gate_exactly_binds_all_approved_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    fixture.write_gate(updates={field: value})
    with pytest.raises(TestBoundaryError):
        _evaluate(fixture)
    assert not fixture.marker.exists()


def test_review_gate_binds_every_canonical_prediction_byte_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    forged = dict(fixture.prediction_hashes)
    forged["chemprop_reduced"] = "6" * 64
    fixture.write_gate(updates={"prediction_sha256": forged})
    with pytest.raises(TestBoundaryError, match="verified evidence"):
        _evaluate(fixture)
    assert not fixture.marker.exists()


def test_gate_and_marker_paths_are_fixed_and_output_change_cannot_reconsume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    alternate_gate = (tmp_path / "alternate_review.json").resolve()
    fixture.write_gate(path=alternate_gate)
    with pytest.raises(TestBoundaryError, match="fixed frozen-route review gate"):
        _evaluate(fixture, review_gate_path=alternate_gate)
    assert not fixture.marker.exists()

    wrong_marker = (tmp_path / "alternate_consumption.json").resolve()
    with pytest.raises(TestBoundaryError, match="fixed frozen-route marker"):
        _evaluate(fixture, consumption_marker=wrong_marker)
    assert not fixture.marker.exists()

    _evaluate(fixture)
    second_output = (tmp_path / "different_evaluation_output").resolve()
    fixture.write_gate(evaluation_output=second_output)
    with pytest.raises(TestBoundaryError, match="consumed or reserved"):
        _evaluate(fixture, output_directory=second_output)


def test_marker_is_reserved_before_any_label_content_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    missing = tmp_path / "missing_labels.csv"
    with pytest.raises(TestBoundaryError, match="label file is unreadable"):
        _evaluate(fixture, labels_path=missing)
    assert json.loads(fixture.marker.read_text())["state"] == "reserved"


def test_marker_reservation_is_concurrency_safe(tmp_path: Path) -> None:
    marker = (tmp_path / CONSUMPTION_MARKER_BASENAME).resolve()
    payload = {"schema": TEST_CONSUMPTION_SCHEMA, "state": "reserved"}

    def reserve() -> str:
        try:
            _reserve_consumption_marker(marker, payload)
            return "won"
        except TestBoundaryError:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda _: reserve(), range(2)))
    assert sorted(outcomes) == ["rejected", "won"]


def test_invalid_labels_fail_only_after_irreversible_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _fixture(tmp_path, monkeypatch)
    labels = pd.read_csv(fixture.labels, keep_default_na=False)
    labels.loc[7, "LogD"] = "not-a-number"
    labels.to_csv(fixture.labels, index=False)
    with pytest.raises(TestBoundaryError, match="non-empty non-numeric"):
        _evaluate(fixture)
    assert fixture.marker.exists()
