import numpy as np
import pandas as pd
import pytest

from expansionrx_gpu.models import (
    CHEMPROP_MASKED_MULTITASK_CONFIG,
    FINAL_ENSEMBLE_SEEDS,
    MODEL_VARIANTS,
    XGBOOST_GPU_CONFIG,
    aggregate_seed_predictions,
    assert_shadow_free,
    chemprop_masked_multitask_config,
    is_mae_noninferior,
    masked_multitask_mae,
    multitask_regression_metrics,
    paired_metric_difference_bootstrap,
    paired_molecule_bootstrap,
    validate_variant_contract,
    xgboost_gpu_config,
)
from expansionrx_gpu.screening import (
    FEATURE_FAMILIES,
    SCREENING_CONFIG,
    add_matched_group_shadows,
    assign_empirical_states,
    calibrate_grouped_pfi,
    common_reduced_groups,
)


def _five_family_data():
    base = np.arange(8, dtype=float)
    train = pd.DataFrame(
        {
            "rd_a": base,
            "rd_b": base + 100.0,
            "recon": base + 200.0,
            "e3fp": base % 2,
            "soap": base + 300.0,
            "qm": base + 400.0,
        }
    )
    evaluation = train + 1000.0
    group_map = pd.DataFrame(
        {
            "feature_name": list(train),
            "family": ["RDKit", "RDKit", "RECON6", "E3FP", "SOAP", "QM"],
            "group_id": ["rd_group", "rd_group", "recon_group", "e3fp_group", "soap_group", "qm_group"],
        }
    )
    return train, evaluation, group_map


def test_screening_protocol_is_five_by_five_by_thirty():
    assert FEATURE_FAMILIES == ("RDKit", "RECON6", "E3FP", "SOAP", "QM")
    assert SCREENING_CONFIG.n_folds == 5
    assert len(SCREENING_CONFIG.seeds) == 5
    assert SCREENING_CONFIG.n_repeats == 30
    assert SCREENING_CONFIG.n_permutations_per_group == 5 * 5 * 30


def test_matched_shadows_preserve_width_and_use_partition_specific_permutations():
    train, evaluation, group_map = _five_family_data()
    result = add_matched_group_shadows(
        train, evaluation, group_map, random_state=17
    )
    assert len(result.train.columns) == 2 * len(train.columns)
    assert result.shadow_pairs.set_index("real_group_id").loc["rd_group", "group_width"] == 2
    rd_shadow_group = result.shadow_pairs.set_index("real_group_id").loc[
        "rd_group", "shadow_group_id"
    ]
    rd_shadow_columns = result.group_map.loc[
        result.group_map["group_id"].eq(rd_shadow_group), "feature_name"
    ].tolist()
    np.testing.assert_allclose(
        result.train[rd_shadow_columns[1]] - result.train[rd_shadow_columns[0]],
        100.0,
    )
    assert (
        result.train_permutations["rd_group"]
        != result.evaluation_permutations["rd_group"]
    )


def test_pfi_calibration_emits_raw_shadow_gap_width_and_fold_seed():
    rows = []
    for fold in (0, 1):
        for seed in (11, 12):
            for repeat, real, shadow in ((0, 1.0, 0.1), (1, 0.8, 0.2)):
                rows.extend(
                    [
                        {
                            "fold": fold,
                            "seed": seed,
                            "repeat": repeat,
                            "group_id": "real",
                            "group_width": 2,
                            "raw": real,
                        },
                        {
                            "fold": fold,
                            "seed": seed,
                            "repeat": repeat,
                            "group_id": "shadow",
                            "group_width": 2,
                            "raw": shadow,
                        },
                    ]
                )
    pairs = pd.DataFrame(
        {
            "real_group_id": ["real"],
            "shadow_group_id": ["shadow"],
            "family": ["RDKit"],
            "group_width": [2],
        }
    )
    result = calibrate_grouped_pfi(pd.DataFrame(rows), pairs)
    assert set(result) >= {
        "fold",
        "seed",
        "raw",
        "shadow_q95",
        "gap",
        "width_normalized",
    }
    np.testing.assert_allclose(result["width_normalized"], result["gap"] / 2)


def test_empirical_states_and_conservative_common_reduced_rule():
    calibrated = pd.DataFrame(
        {
            "endpoint": ["LogD"] * 8,
            "fold": np.repeat([0, 1], 4),
            "seed": np.tile(np.repeat([1, 2], 2), 2),
            "repeat": [0, 1] * 4,
            "group_id": ["strong"] * 8,
            "raw": [1.0] * 8,
            "shadow_q95": [0.1] * 8,
            "gap": [0.9] * 8,
            "width_normalized": [0.45] * 8,
        }
    )
    state = assign_empirical_states(
        calibrated,
        n_bootstrap=50,
        random_state=1,
        minimum_folds=2,
        minimum_seeds=2,
    )
    assert state.loc[0, "state"] == "keep"

    endpoint_states = {
        "LogD": {"both_drop": "drop", "review_one": "review", "kept": "keep"},
        "KSOL": {"both_drop": "drop", "review_one": "drop", "kept": "drop"},
    }
    assert common_reduced_groups(endpoint_states) == ("review_one", "kept")


def test_fixed_model_contracts_are_shadow_free_and_optional_import_free():
    validate_variant_contract(MODEL_VARIANTS)
    assert len(MODEL_VARIANTS) == 4
    assert XGBOOST_GPU_CONFIG["tree_method"] == "hist"
    assert XGBOOST_GPU_CONFIG["device"] == "cuda"
    assert xgboost_gpu_config(FINAL_ENSEMBLE_SEEDS[0])["random_state"] == FINAL_ENSEMBLE_SEEDS[0]
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["message_hidden_dim"] == 300
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["depth"] == 3
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["ffn_num_layers"] == 1
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["ffn_hidden_dim"] == 300
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["aggregation"] == "norm"
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["dropout"] == 0.0
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["batch_size"] == 32
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["epochs"] == 200
    assert CHEMPROP_MASKED_MULTITASK_CONFIG["patience"] == 20
    assert (
        CHEMPROP_MASKED_MULTITASK_CONFIG["init_lr"],
        CHEMPROP_MASKED_MULTITASK_CONFIG["max_lr"],
        CHEMPROP_MASKED_MULTITASK_CONFIG["final_lr"],
    ) == (1e-4, 1e-3, 1e-4)
    assert chemprop_masked_multitask_config(FINAL_ENSEMBLE_SEEDS[0])[
        "missing_target_policy"
    ] == "mask"
    with pytest.raises(ValueError, match="shadow-free"):
        assert_shadow_free(["rdkit_a", "shadow__deadbeef__00000"])


def test_masked_metrics_noninferiority_and_five_seed_ensemble():
    actual = np.array([[1.0, np.nan], [2.0, 4.0], [3.0, 6.0]])
    predicted = np.array([[1.2, 99.0], [2.1, 4.5], [2.7, 5.5]])
    assert np.isclose(masked_multitask_mae(actual, predicted), 0.32)
    table = multitask_regression_metrics(actual, predicted)
    assert table.set_index("endpoint").loc["LogD", "n"] == 3
    assert table.set_index("endpoint").loc["KSOL", "n"] == 2
    assert is_mae_noninferior(0.55, 0.50)
    assert not is_mae_noninferior(0.551, 0.50)

    predictions = {
        seed: np.array([index, index + 2.0])
        for index, seed in enumerate(FINAL_ENSEMBLE_SEEDS)
    }
    np.testing.assert_allclose(aggregate_seed_predictions(predictions), [2.0, 4.0])


def test_bootstrap_interfaces_resample_molecule_rows_and_support_paired_gap():
    actual = np.arange(10, dtype=float)
    candidate = actual + 0.2
    reference = actual + 0.1
    interval = paired_molecule_bootstrap(
        actual, candidate, n_bootstrap=30, seed=4
    )
    assert np.isclose(interval.estimate, 0.2)
    gap = paired_metric_difference_bootstrap(
        actual, candidate, reference, n_bootstrap=30, seed=4
    )
    assert np.isclose(gap.estimate, 0.1)
