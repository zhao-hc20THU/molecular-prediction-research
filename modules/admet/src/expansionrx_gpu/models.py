"""Frozen model, ensemble, metric, and uncertainty contracts.

Importing this module does not import XGBoost, Chemprop, or PyTorch.  Optional
GPU dependencies are loaded only by their explicit builder functions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from types import MappingProxyType

import numpy as np
import pandas as pd

from .screening import FIXED_SCREENING_SEEDS, is_shadow_name


FINAL_ENSEMBLE_SEEDS = FIXED_SCREENING_SEEDS
NONINFERIORITY_MARGIN_LOG_UNIT = 0.05
XGBOOST_REQUIRED_VERSION = "3.2.0"
CHEMPROP_REQUIRED_VERSION = "2.2.4"
ENDPOINTS = ("LogD", "KSOL")


XGBOOST_GPU_CONFIG = MappingProxyType(
    {
        "objective": "reg:squarederror",
        "eval_metric": "mae",
        "booster": "gbtree",
        "tree_method": "hist",
        "device": "cuda",
        "n_estimators": 3000,
        "learning_rate": 0.03,
        "max_depth": 6,
        "min_child_weight": 5.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "early_stopping_rounds": 100,
        "n_jobs": 2,
        "verbosity": 1,
    }
)
"""Fixed XGBoost 3.2.0 GPU parameters; only ``random_state`` varies by seed."""


CHEMPROP_MASKED_MULTITASK_CONFIG = MappingProxyType(
    {
        "chemprop_version": CHEMPROP_REQUIRED_VERSION,
        "task_type": "regression",
        "target_columns": ENDPOINTS,
        "missing_target_policy": "mask",
        "loss_function": "mae",
        "message_hidden_dim": 300,
        "depth": 3,
        "ffn_num_layers": 1,
        "ffn_hidden_dim": 300,
        "aggregation": "norm",
        "dropout": 0.0,
        "batch_size": 32,
        "epochs": 200,
        "patience": 20,
        "init_lr": 1.0e-4,
        "max_lr": 1.0e-3,
        "final_lr": 1.0e-4,
    }
)
"""Chemprop v2.2.4 dual-task masked-MAE training contract."""


@dataclass(frozen=True)
class VariantSpec:
    """One cell in the 2-model-family x 2-feature-set comparison."""

    name: str
    model_family: str
    feature_set: str
    endpoints: tuple[str, ...] = ENDPOINTS
    final_model: bool = True
    allows_shadow_features: bool = False


MODEL_VARIANTS = (
    VariantSpec("xgboost_full", "xgboost", "full"),
    VariantSpec("xgboost_reduced", "xgboost", "reduced"),
    VariantSpec("chemprop_full", "chemprop", "full"),
    VariantSpec("chemprop_reduced", "chemprop", "reduced"),
)
VARIANT_BY_NAME = MappingProxyType({variant.name: variant for variant in MODEL_VARIANTS})


def validate_variant_contract(
    variants: Sequence[VariantSpec] = MODEL_VARIANTS,
) -> tuple[VariantSpec, ...]:
    """Validate and return the complete four-cell, shadow-free contract."""
    result = tuple(variants)
    expected = {
        ("xgboost", "full"),
        ("xgboost", "reduced"),
        ("chemprop", "full"),
        ("chemprop", "reduced"),
    }
    observed = {(item.model_family, item.feature_set) for item in result}
    if len(result) != 4 or observed != expected:
        raise ValueError("Variants must cover exactly the four model/feature-set cells")
    if len({item.name for item in result}) != len(result):
        raise ValueError("Variant names must be unique")
    if any(item.allows_shadow_features or not item.final_model for item in result):
        raise ValueError("All four comparison variants must be final and shadow-free")
    if any(tuple(item.endpoints) != ENDPOINTS for item in result):
        raise ValueError(f"Every variant must cover endpoints {ENDPOINTS}")
    return result


validate_variant_contract()


def assert_shadow_free(feature_names: Sequence[object]) -> tuple[str, ...]:
    """Return normalized feature names or raise on any shadow/noise control."""
    names = tuple(str(name) for name in feature_names)
    if len(set(names)) != len(names):
        raise ValueError("Final feature names must be unique")
    shadows = [name for name in names if is_shadow_name(name)]
    if shadows:
        raise ValueError(
            "Final models must be shadow-free; forbidden features: "
            f"{shadows[:5]}"
        )
    return names


def validate_final_feature_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Validate a final feature matrix without copying its values."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Final engineered features must be a pandas DataFrame")
    assert_shadow_free(X.columns)
    return X


def xgboost_gpu_config(
    seed: int,
    *,
    feature_names: Sequence[object] | None = None,
) -> dict[str, object]:
    """Return one seed-specific copy of the fixed XGBoost GPU configuration."""
    if int(seed) not in FINAL_ENSEMBLE_SEEDS:
        raise ValueError(f"seed must be one of the fixed seeds: {FINAL_ENSEMBLE_SEEDS}")
    if feature_names is not None:
        assert_shadow_free(feature_names)
    config = dict(XGBOOST_GPU_CONFIG)
    config["random_state"] = int(seed)
    return config


def build_xgboost_regressor(
    seed: int,
    *,
    feature_names: Sequence[object],
):
    """Build, but do not fit, the fixed optional XGBoost GPU regressor."""
    names = assert_shadow_free(feature_names)
    if not names:
        raise ValueError("At least one final feature is required")
    try:
        import xgboost
    except ImportError as error:
        raise ImportError(
            "build_xgboost_regressor requires the optional boost dependency "
            f"(xgboost=={XGBOOST_REQUIRED_VERSION})"
        ) from error
    if xgboost.__version__ != XGBOOST_REQUIRED_VERSION:
        raise RuntimeError(
            f"Expected xgboost=={XGBOOST_REQUIRED_VERSION}, found "
            f"{xgboost.__version__}"
        )
    return xgboost.XGBRegressor(**xgboost_gpu_config(seed, feature_names=names))


def chemprop_masked_multitask_config(
    seed: int,
    *,
    feature_names: Sequence[object] | None = None,
) -> dict[str, object]:
    """Return the frozen Chemprop v2.2.4 dual-task configuration.

    ``feature_names`` refers to optional molecule-level engineered descriptors
    concatenated to the learned graph representation.  SMILES/graph inputs are
    not feature-name columns and need not be supplied.
    """
    if int(seed) not in FINAL_ENSEMBLE_SEEDS:
        raise ValueError(f"seed must be one of the fixed seeds: {FINAL_ENSEMBLE_SEEDS}")
    if feature_names is not None:
        assert_shadow_free(feature_names)
    config = dict(CHEMPROP_MASKED_MULTITASK_CONFIG)
    config["target_columns"] = list(ENDPOINTS)
    config["data_seed"] = int(seed)
    config["pytorch_seed"] = int(seed)
    return config


def chemprop_cli_arguments(
    seed: int,
    *,
    feature_names: Sequence[object] | None = None,
) -> tuple[str, ...]:
    """Render the frozen model fields as Chemprop v2.2.4 training arguments.

    Missing targets are represented by blank/NaN target cells in the caller's
    development table; no flag is required to turn that masking into labels.
    Data paths, split files, output paths, accelerator, and device assignment
    remain runtime concerns and are intentionally absent.
    """
    config = chemprop_masked_multitask_config(seed, feature_names=feature_names)
    return (
        "--task-type",
        str(config["task_type"]),
        "--target-columns",
        *ENDPOINTS,
        "--loss-function",
        str(config["loss_function"]),
        "--message-hidden-dim",
        str(config["message_hidden_dim"]),
        "--depth",
        str(config["depth"]),
        "--ffn-num-layers",
        str(config["ffn_num_layers"]),
        "--ffn-hidden-dim",
        str(config["ffn_hidden_dim"]),
        "--aggregation",
        str(config["aggregation"]),
        "--dropout",
        str(config["dropout"]),
        "--batch-size",
        str(config["batch_size"]),
        "--epochs",
        str(config["epochs"]),
        "--patience",
        str(config["patience"]),
        "--init-lr",
        str(config["init_lr"]),
        "--max-lr",
        str(config["max_lr"]),
        "--final-lr",
        str(config["final_lr"]),
        "--data-seed",
        str(config["data_seed"]),
        "--pytorch-seed",
        str(config["pytorch_seed"]),
    )


def verify_chemprop_version() -> str:
    """Verify the optional Chemprop version without constructing a model."""
    try:
        import chemprop
    except ImportError as error:
        raise ImportError(
            "Chemprop is optional; install "
            f"chemprop=={CHEMPROP_REQUIRED_VERSION} for graph training"
        ) from error
    version = str(getattr(chemprop, "__version__", "unknown"))
    if version != CHEMPROP_REQUIRED_VERSION:
        raise RuntimeError(
            f"Expected chemprop=={CHEMPROP_REQUIRED_VERSION}, found {version}"
        )
    return version


def masked_multitask_mae(y_true, y_pred) -> float:
    """Mean absolute error over observed target cells only."""
    actual, predicted = _paired_arrays(y_true, y_pred)
    mask = np.isfinite(actual)
    if not mask.any():
        raise ValueError("At least one observed target is required")
    if not np.isfinite(predicted[mask]).all():
        raise ValueError("Predictions for observed targets must be finite")
    return float(np.mean(np.abs(actual[mask] - predicted[mask])))


def taskwise_masked_mae(
    y_true,
    y_pred,
    *,
    task_names: Sequence[str] = ENDPOINTS,
) -> dict[str, float]:
    """Return one masked MAE per task."""
    actual, predicted = _paired_arrays(y_true, y_pred)
    actual = _as_2d(actual)
    predicted = _as_2d(predicted)
    names = _task_names(task_names, actual.shape[1])
    result: dict[str, float] = {}
    for index, name in enumerate(names):
        mask = np.isfinite(actual[:, index])
        result[name] = (
            float(np.mean(np.abs(actual[mask, index] - predicted[mask, index])))
            if mask.any() and np.isfinite(predicted[mask, index]).all()
            else math.nan
        )
    return result


@dataclass(frozen=True)
class NoninferiorityResult:
    """MAE noninferiority result in endpoint log units."""

    candidate_mae: float
    reference_mae: float
    difference: float
    margin: float
    decision_value: float
    upper_confidence_bound: float | None
    is_noninferior: bool


def mae_noninferiority(
    candidate_mae: float,
    reference_mae: float,
    *,
    upper_confidence_bound: float | None = None,
    margin: float = NONINFERIORITY_MARGIN_LOG_UNIT,
) -> NoninferiorityResult:
    """Evaluate the project 0.05-log-unit MAE noninferiority rule.

    MAE is lower-is-better.  With paired-bootstrap inference, pass the upper
    confidence bound for ``candidate_mae - reference_mae``; otherwise the point
    difference is used and the result is descriptive only.
    """
    candidate = float(candidate_mae)
    reference = float(reference_mae)
    margin = float(margin)
    if not all(np.isfinite(value) for value in (candidate, reference, margin)):
        raise ValueError("MAEs and margin must be finite")
    if candidate < 0.0 or reference < 0.0 or margin <= 0.0:
        raise ValueError("MAEs must be nonnegative and margin must be positive")
    difference = candidate - reference
    if upper_confidence_bound is None:
        decision_value = difference
        upper = None
    else:
        upper = float(upper_confidence_bound)
        if not np.isfinite(upper):
            raise ValueError("upper_confidence_bound must be finite")
        decision_value = upper
    roundoff = np.finfo(float).eps * max(1.0, abs(decision_value), abs(margin)) * 8
    passed = decision_value <= margin + roundoff
    return NoninferiorityResult(
        candidate_mae=candidate,
        reference_mae=reference,
        difference=difference,
        margin=margin,
        decision_value=decision_value,
        upper_confidence_bound=upper,
        is_noninferior=bool(passed),
    )


def is_mae_noninferior(
    candidate_mae: float,
    reference_mae: float,
    *,
    upper_confidence_bound: float | None = None,
    margin: float = NONINFERIORITY_MARGIN_LOG_UNIT,
) -> bool:
    """Boolean convenience wrapper for :func:`mae_noninferiority`."""
    return mae_noninferiority(
        candidate_mae,
        reference_mae,
        upper_confidence_bound=upper_confidence_bound,
        margin=margin,
    ).is_noninferior


def stack_seed_predictions(
    predictions: Mapping[int, object] | Sequence[object],
    *,
    seeds: Sequence[int] = FINAL_ENSEMBLE_SEEDS,
) -> np.ndarray:
    """Validate and stack five seed predictions on axis zero."""
    expected = tuple(int(seed) for seed in seeds)
    if expected != FINAL_ENSEMBLE_SEEDS:
        raise ValueError(f"Ensemble seeds are frozen at {FINAL_ENSEMBLE_SEEDS}")
    if isinstance(predictions, Mapping):
        observed = {int(seed) for seed in predictions}
        if observed != set(expected):
            raise ValueError(
                f"Prediction seeds must be exactly {expected}; observed {sorted(observed)}"
            )
        arrays = [np.asarray(predictions[seed], dtype=float) for seed in expected]
    else:
        arrays = [np.asarray(value, dtype=float) for value in predictions]
        if len(arrays) != len(expected):
            raise ValueError(f"Exactly {len(expected)} seed predictions are required")
    first_shape = arrays[0].shape
    if any(array.shape != first_shape for array in arrays):
        raise ValueError("All seed predictions must have identical shapes")
    stacked = np.stack(arrays, axis=0)
    if not np.isfinite(stacked).all():
        raise ValueError("Seed predictions must be finite")
    return stacked


def aggregate_seed_predictions(
    predictions: Mapping[int, object] | Sequence[object],
    *,
    seeds: Sequence[int] = FINAL_ENSEMBLE_SEEDS,
) -> np.ndarray:
    """Return the arithmetic mean of exactly five fixed-seed predictions."""
    return stack_seed_predictions(predictions, seeds=seeds).mean(axis=0)


@dataclass
class FiveSeedEnsemble:
    """Minimal inference interface over five fitted estimators or callables."""

    members: Mapping[int, object]

    def __post_init__(self) -> None:
        observed = {int(seed) for seed in self.members}
        if observed != set(FINAL_ENSEMBLE_SEEDS):
            raise ValueError(
                f"members must use exactly the seeds {FINAL_ENSEMBLE_SEEDS}"
            )

    def predict_matrix(self, X) -> np.ndarray:
        predictions: dict[int, np.ndarray] = {}
        for seed in FINAL_ENSEMBLE_SEEDS:
            member = self.members[seed]
            if hasattr(member, "predict"):
                value = member.predict(X)
            elif callable(member):
                value = member(X)
            else:
                raise TypeError(f"Ensemble member {seed} is not a predictor")
            predictions[seed] = np.asarray(value, dtype=float)
        return stack_seed_predictions(predictions)

    def predict(self, X) -> np.ndarray:
        return self.predict_matrix(X).mean(axis=0)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return masked MAE, RMSE, R2, RAE, and observed count for one task."""
    actual, predicted = _paired_arrays(y_true, y_pred)
    actual = actual.reshape(-1)
    predicted = predicted.reshape(-1)
    mask = np.isfinite(actual)
    if not mask.any():
        raise ValueError("At least one observed target is required")
    actual = actual[mask]
    predicted = predicted[mask]
    if not np.isfinite(predicted).all():
        raise ValueError("Predictions for observed targets must be finite")
    residual = actual - predicted
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(np.square(residual))))
    centered = actual - np.mean(actual)
    total_squared = float(np.sum(np.square(centered)))
    absolute_denominator = float(np.sum(np.abs(centered)))
    r2 = (
        float(1.0 - np.sum(np.square(residual)) / total_squared)
        if len(actual) >= 2 and total_squared > 0.0
        else math.nan
    )
    rae = (
        float(np.sum(np.abs(residual)) / absolute_denominator)
        if absolute_denominator > 0.0
        else math.nan
    )
    return {"mae": mae, "rmse": rmse, "r2": r2, "rae": rae, "n": int(len(actual))}


def multitask_regression_metrics(
    y_true,
    y_pred,
    *,
    task_names: Sequence[str] = ENDPOINTS,
) -> pd.DataFrame:
    """Return one masked metric row per endpoint."""
    actual, predicted = _paired_arrays(y_true, y_pred)
    actual = _as_2d(actual)
    predicted = _as_2d(predicted)
    names = _task_names(task_names, actual.shape[1])
    rows = []
    for index, name in enumerate(names):
        row: dict[str, object] = {"endpoint": name}
        row.update(regression_metrics(actual[:, index], predicted[:, index]))
        rows.append(row)
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class BootstrapInterval:
    """Point estimate and row-level nonparametric bootstrap interval."""

    estimate: float
    lower: float
    upper: float
    confidence: float
    n_bootstrap: int
    n_valid_bootstrap: int
    seed: int
    unit: str = "molecule_row"


def paired_molecule_bootstrap(
    y_true,
    y_pred,
    *,
    metric: Callable[[object, object], float] = masked_multitask_mae,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 20260730,
) -> BootstrapInterval:
    """Bootstrap a metric by resampling molecule rows jointly across tasks."""
    actual, predicted = _paired_arrays(y_true, y_pred)
    if actual.ndim == 0 or len(actual) < 2:
        raise ValueError("At least two molecule rows are required for bootstrap")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    estimate = float(metric(actual, predicted))
    if not np.isfinite(estimate):
        raise ValueError("metric returned a non-finite point estimate")
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(int(n_bootstrap)):
        indices = rng.integers(0, len(actual), size=len(actual))
        try:
            value = float(metric(actual[indices], predicted[indices]))
        except ValueError:
            continue
        if np.isfinite(value):
            samples.append(value)
    if not samples:
        raise ValueError("No finite bootstrap replicate was produced")
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(samples, [alpha, 1.0 - alpha])
    return BootstrapInterval(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        confidence=float(confidence),
        n_bootstrap=int(n_bootstrap),
        n_valid_bootstrap=len(samples),
        seed=int(seed),
    )


def paired_metric_difference_bootstrap(
    y_true,
    candidate_prediction,
    reference_prediction,
    *,
    metric: Callable[[object, object], float] = masked_multitask_mae,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    seed: int = 20260730,
) -> BootstrapInterval:
    """Bootstrap candidate-minus-reference metric on paired molecule rows."""
    actual, candidate = _paired_arrays(y_true, candidate_prediction)
    actual_again, reference = _paired_arrays(y_true, reference_prediction)
    if not np.array_equal(actual, actual_again, equal_nan=True):
        raise RuntimeError("Internal target alignment failure")

    # Resample one molecule index vector for both models and every endpoint.
    estimate = float(metric(actual, candidate) - metric(actual, reference))
    if len(actual) < 2:
        raise ValueError("At least two molecule rows are required for bootstrap")
    if n_bootstrap < 1 or not 0.0 < confidence < 1.0:
        raise ValueError("Invalid bootstrap configuration")
    rng = np.random.default_rng(seed)
    samples: list[float] = []
    for _ in range(int(n_bootstrap)):
        indices = rng.integers(0, len(actual), size=len(actual))
        try:
            value = float(
                metric(actual[indices], candidate[indices])
                - metric(actual[indices], reference[indices])
            )
        except ValueError:
            continue
        if np.isfinite(value):
            samples.append(value)
    if not samples:
        raise ValueError("No finite paired bootstrap replicate was produced")
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(samples, [alpha, 1.0 - alpha])
    return BootstrapInterval(
        estimate=estimate,
        lower=float(lower),
        upper=float(upper),
        confidence=float(confidence),
        n_bootstrap=int(n_bootstrap),
        n_valid_bootstrap=len(samples),
        seed=int(seed),
    )


def _paired_arrays(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(
            f"Target and prediction shapes differ: {actual.shape} != {predicted.shape}"
        )
    return actual, predicted


def _as_2d(values: np.ndarray) -> np.ndarray:
    if values.ndim == 1:
        return values[:, None]
    if values.ndim != 2:
        raise ValueError("Expected one- or two-dimensional target arrays")
    return values


def _task_names(task_names: Sequence[str], n_tasks: int) -> tuple[str, ...]:
    names = tuple(str(name) for name in task_names)
    if len(names) != n_tasks:
        raise ValueError(f"Expected {n_tasks} task names, received {len(names)}")
    if len(set(names)) != len(names):
        raise ValueError("Task names must be unique")
    return names
