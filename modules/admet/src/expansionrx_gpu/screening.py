"""Leakage-safe feature-group screening contracts.

The functions in this module deliberately operate only on caller-supplied
development data.  They do not know any in-house label path or label column.
Optional model packages are not imported here.

The shadow calibration is an empirical negative control.  It is not a
hypothesis test, a p-value, or an FDR procedure.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import zlib

import numpy as np
import pandas as pd


FEATURE_FAMILIES = ("RDKit", "RECON6", "E3FP", "SOAP", "QM")
"""The five and only five real feature families in the Pass1 screen."""

FIXED_SCREENING_SEEDS = (20260730, 20260731, 20260732, 20260733, 20260734)
N_SCREENING_FOLDS = 5
N_PERMUTATION_REPEATS = 30
SHADOW_QUANTILE = 0.95

_GROUP_REQUIRED_COLUMNS = ("feature_name", "family", "group_id")
_PFI_UNIT_COLUMNS = ("fold", "seed")


@dataclass(frozen=True)
class ScreeningConfig:
    """Frozen 5-fold x 5-seed x 30-repeat screening protocol."""

    n_folds: int = N_SCREENING_FOLDS
    seeds: tuple[int, ...] = FIXED_SCREENING_SEEDS
    n_repeats: int = N_PERMUTATION_REPEATS
    shadow_quantile: float = SHADOW_QUANTILE

    def __post_init__(self) -> None:
        seeds = tuple(int(seed) for seed in self.seeds)
        object.__setattr__(self, "seeds", seeds)
        if self.n_folds != N_SCREENING_FOLDS:
            raise ValueError(f"The screening contract requires {N_SCREENING_FOLDS} folds")
        if seeds != FIXED_SCREENING_SEEDS:
            raise ValueError(
                "The screening seeds are frozen; use FIXED_SCREENING_SEEDS exactly"
            )
        if self.n_repeats != N_PERMUTATION_REPEATS:
            raise ValueError(
                f"The screening contract requires {N_PERMUTATION_REPEATS} repeats"
            )
        if not np.isclose(self.shadow_quantile, SHADOW_QUANTILE):
            raise ValueError(f"The matched-shadow quantile is frozen at {SHADOW_QUANTILE}")

    @property
    def n_fold_seed_units(self) -> int:
        return self.n_folds * len(self.seeds)

    @property
    def n_permutations_per_group(self) -> int:
        return self.n_fold_seed_units * self.n_repeats


SCREENING_CONFIG = ScreeningConfig()


@dataclass(frozen=True)
class MatchedShadowGroups:
    """Feature matrices plus one width-matched shadow for every real group."""

    train: pd.DataFrame
    evaluation: pd.DataFrame
    group_map: pd.DataFrame
    shadow_pairs: pd.DataFrame
    train_permutations: Mapping[str, tuple[int, ...]]
    evaluation_permutations: Mapping[str, tuple[int, ...]]

    @property
    def control_group_ids(self) -> tuple[str, ...]:
        return tuple(self.shadow_pairs["shadow_group_id"].astype(str))


def validate_five_family_group_map(
    group_map: pd.DataFrame,
    feature_names: Sequence[str] | None = None,
    *,
    require_all_families: bool = True,
) -> pd.DataFrame:
    """Validate the feature-to-group map used by screening and final variants.

    Additional metadata columns from :mod:`expansionrx_fe` are preserved.  A
    real group cannot mix families because its matched shadow would otherwise
    have an ambiguous family identity.
    """
    if not isinstance(group_map, pd.DataFrame):
        raise TypeError("group_map must be a pandas DataFrame")
    missing = [column for column in _GROUP_REQUIRED_COLUMNS if column not in group_map]
    if missing:
        raise ValueError(f"group_map is missing columns: {missing}")
    out = group_map.copy()
    for column in _GROUP_REQUIRED_COLUMNS:
        if out[column].isna().any():
            raise ValueError(f"group_map contains missing values in {column}")
        out[column] = out[column].astype(str)
        if out[column].str.len().eq(0).any():
            raise ValueError(f"group_map contains empty values in {column}")
    if out["feature_name"].duplicated().any():
        duplicated = out.loc[out["feature_name"].duplicated(), "feature_name"].tolist()
        raise ValueError(f"Features occur more than once: {duplicated[:5]}")
    invalid = sorted(set(out["family"]) - set(FEATURE_FAMILIES))
    if invalid:
        raise ValueError(f"Unsupported real feature families: {invalid}")
    mixed = out.groupby("group_id", sort=False)["family"].nunique()
    if mixed.gt(1).any():
        raise ValueError(
            "A feature group cannot mix families: "
            f"{mixed[mixed.gt(1)].index.astype(str).tolist()[:5]}"
        )
    if require_all_families:
        absent = [family for family in FEATURE_FAMILIES if family not in set(out["family"])]
        if absent:
            raise ValueError(f"group_map does not contain all five feature families: {absent}")
    if feature_names is not None:
        expected = [str(name) for name in feature_names]
        missing_features = sorted(set(expected) - set(out["feature_name"]))
        extra_features = sorted(set(out["feature_name"]) - set(expected))
        if missing_features or extra_features:
            raise ValueError(
                "group_map and matrix columns differ: "
                f"missing={missing_features[:5]}, extra={extra_features[:5]}"
            )
        out = out.set_index("feature_name").loc[expected].reset_index()
    return out.reset_index(drop=True)


def add_matched_group_shadows(
    X_train: pd.DataFrame,
    X_evaluation: pd.DataFrame,
    group_map: pd.DataFrame,
    *,
    random_state: int,
    require_all_families: bool = True,
) -> MatchedShadowGroups:
    """Append a width-matched shadow block for each real feature group.

    One shared row permutation is applied to every column in a group, retaining
    the group's within-row covariance.  Training and evaluation use independent
    deterministic random streams.  Shadows must be created inside each
    development fold; they must never be included in a final model.
    """
    if not isinstance(X_train, pd.DataFrame) or not isinstance(
        X_evaluation, pd.DataFrame
    ):
        raise TypeError("X_train and X_evaluation must be pandas DataFrames")
    if X_train.columns.has_duplicates or X_evaluation.columns.has_duplicates:
        raise ValueError("Feature matrix columns must be unique")
    if list(X_train.columns) != list(X_evaluation.columns):
        raise ValueError("Training and evaluation columns must match in the same order")
    mapping = validate_five_family_group_map(
        group_map,
        [str(column) for column in X_train.columns],
        require_all_families=require_all_families,
    )
    if len(X_train) < 2 or len(X_evaluation) < 2:
        raise ValueError("At least two rows are required to create row-permuted shadows")

    train_shadow_frames: list[pd.DataFrame] = []
    evaluation_shadow_frames: list[pd.DataFrame] = []
    shadow_map_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    train_permutations: dict[str, tuple[int, ...]] = {}
    evaluation_permutations: dict[str, tuple[int, ...]] = {}

    for group_id, members in mapping.groupby("group_id", sort=False):
        columns = members["feature_name"].tolist()
        family = str(members["family"].iloc[0])
        digest = hashlib.sha256(str(group_id).encode("utf-8")).hexdigest()[:12]
        shadow_group_id = f"shadow__{digest}"
        seed_material = np.random.SeedSequence(
            [int(random_state), int(digest[:8], 16), len(columns)]
        )
        train_stream, evaluation_stream = seed_material.spawn(2)
        train_order = np.random.default_rng(train_stream).permutation(len(X_train))
        evaluation_order = np.random.default_rng(evaluation_stream).permutation(
            len(X_evaluation)
        )
        # Independent streams may legitimately produce the same order.  Avoid
        # that visually confusing result when the two partitions have equal
        # size without coupling either shadow to the other partition's values.
        if (
            len(train_order) == len(evaluation_order)
            and np.array_equal(train_order, evaluation_order)
        ):
            evaluation_order = np.roll(evaluation_order, 1)

        shadow_columns = [
            f"{shadow_group_id}__{column_index:05d}"
            for column_index in range(len(columns))
        ]
        train_shadow_frames.append(
            pd.DataFrame(
                X_train.iloc[train_order][columns].to_numpy(copy=True),
                columns=shadow_columns,
                index=X_train.index,
            )
        )
        evaluation_shadow_frames.append(
            pd.DataFrame(
                X_evaluation.iloc[evaluation_order][columns].to_numpy(copy=True),
                columns=shadow_columns,
                index=X_evaluation.index,
            )
        )
        for source, shadow_name in zip(columns, shadow_columns, strict=True):
            row = {
                "feature_name": shadow_name,
                "family": "SHADOW",
                "group_id": shadow_group_id,
                "source_feature_name": source,
                "source_group_id": str(group_id),
                "source_family": family,
                "is_shadow": True,
            }
            if "block" in mapping:
                row["block"] = "matched_shadow"
            if "group_type" in mapping:
                row["group_type"] = "matched_shadow_control"
            shadow_map_rows.append(row)
        pair_rows.append(
            {
                "real_group_id": str(group_id),
                "shadow_group_id": shadow_group_id,
                "family": family,
                "group_width": len(columns),
            }
        )
        train_permutations[str(group_id)] = tuple(int(i) for i in train_order)
        evaluation_permutations[str(group_id)] = tuple(
            int(i) for i in evaluation_order
        )

    real_map = mapping.copy()
    real_map["is_shadow"] = False
    real_map["source_feature_name"] = real_map["feature_name"]
    real_map["source_group_id"] = real_map["group_id"]
    real_map["source_family"] = real_map["family"]
    combined_map = pd.concat(
        [real_map, pd.DataFrame(shadow_map_rows)], ignore_index=True, sort=False
    )
    return MatchedShadowGroups(
        train=pd.concat([X_train, *train_shadow_frames], axis=1),
        evaluation=pd.concat([X_evaluation, *evaluation_shadow_frames], axis=1),
        group_map=combined_map,
        shadow_pairs=pd.DataFrame(pair_rows),
        train_permutations=train_permutations,
        evaluation_permutations=evaluation_permutations,
    )


def add_group_matched_shadow_controls(
    X_train: pd.DataFrame,
    X_evaluation: pd.DataFrame,
    group_map: pd.DataFrame,
    *,
    random_state: int = FIXED_SCREENING_SEEDS[0],
    require_all_families: bool = True,
) -> MatchedShadowGroups:
    """Compatibility wrapper using the frozen first screening seed by default."""
    return add_matched_group_shadows(
        X_train,
        X_evaluation,
        group_map,
        random_state=random_state,
        require_all_families=require_all_families,
    )


def heldout_grouped_permutation_importance(
    fitted_estimator,
    X_evaluation: pd.DataFrame,
    y_evaluation,
    group_map: pd.DataFrame,
    *,
    fold: int,
    seed: int,
    n_repeats: int = N_PERMUTATION_REPEATS,
    scoring: Callable | None = None,
    endpoint: str | None = None,
) -> pd.DataFrame:
    """Return unaggregated held-out marginal grouped PFI.

    The default score is negative masked MAE, so ``raw`` is the increase in MAE
    after permutation and larger values indicate greater model reliance.  A
    separate deterministic permutation is generated for each
    group/fold/seed/repeat, and all columns within that group share it.
    """
    if not hasattr(fitted_estimator, "predict"):
        raise TypeError("fitted_estimator must expose predict")
    if not isinstance(X_evaluation, pd.DataFrame):
        raise TypeError("X_evaluation must be a pandas DataFrame")
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least one")
    mapping = _validate_pfi_group_map(group_map, X_evaluation.columns)
    groups = {
        str(group_id): frame["feature_name"].tolist()
        for group_id, frame in mapping.groupby("group_id", sort=False)
    }
    y_array = np.asarray(y_evaluation, dtype=float)
    baseline_prediction = np.asarray(fitted_estimator.predict(X_evaluation), dtype=float)
    baseline_score = _call_score(scoring, fitted_estimator, X_evaluation, y_array, baseline_prediction)

    rows: list[dict[str, object]] = []
    fold_hash = zlib.crc32(str(fold).encode("utf-8"))
    for repeat in range(int(n_repeats)):
        for group_id, columns in groups.items():
            group_hash = zlib.crc32(group_id.encode("utf-8"))
            rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), fold_hash, repeat, group_hash])
            )
            order = rng.permutation(len(X_evaluation))
            permuted = X_evaluation.copy()
            permuted.loc[:, columns] = (
                X_evaluation.iloc[order][columns].to_numpy(copy=True)
            )
            prediction = np.asarray(fitted_estimator.predict(permuted), dtype=float)
            permuted_score = _call_score(
                scoring, fitted_estimator, permuted, y_array, prediction
            )
            raw = float(baseline_score - permuted_score)
            row = {
                "fold": fold,
                "seed": int(seed),
                "repeat": repeat,
                "group_id": group_id,
                "group_width": len(columns),
                "n_group_features": len(columns),
                "baseline_score": baseline_score,
                "permuted_score": permuted_score,
                "raw": raw,
                "importance_raw": raw,
                "importance": raw,
                "importance_type": "heldout_marginal_grouped_permutation",
            }
            if endpoint is not None:
                row["endpoint"] = str(endpoint)
            rows.append(row)
    return pd.DataFrame(rows)


def calibrate_grouped_pfi(
    raw_importances: pd.DataFrame,
    shadow_pairs: pd.DataFrame | Mapping[str, str],
    *,
    shadow_quantile: float = SHADOW_QUANTILE,
) -> pd.DataFrame:
    """Attach matched-shadow Q95, gap, and width-normalized PFI outputs.

    One row is retained for every real group/fold/seed/repeat.  ``shadow_q95``
    is calculated from the matched shadow's repeats within the same endpoint,
    fold, and seed.  ``width_normalized`` is ``gap / group_width``; raw and
    shadow-normalized columns are also emitted so downstream reports need not
    infer which numerator was normalized.
    """
    if not 0.0 < shadow_quantile < 1.0:
        raise ValueError("shadow_quantile must be between zero and one")
    data = _normalise_raw_importance_table(raw_importances)
    pairs = _normalise_shadow_pairs(shadow_pairs)
    pair_lookup = pairs.set_index("real_group_id")
    missing_real = sorted(set(pairs["real_group_id"]) - set(data["group_id"]))
    missing_shadow = sorted(set(pairs["shadow_group_id"]) - set(data["group_id"]))
    if missing_real or missing_shadow:
        raise ValueError(
            "PFI table is missing paired groups: "
            f"real={missing_real[:5]}, shadow={missing_shadow[:5]}"
        )

    unit_columns = [
        column for column in ("endpoint", "fold", "seed") if column in data
    ]
    shadow_data = data.merge(
        pairs,
        left_on="group_id",
        right_on="shadow_group_id",
        how="inner",
        suffixes=("", "_pair"),
    )
    quantiles = (
        shadow_data.groupby([*unit_columns, "real_group_id"], sort=False)["raw"]
        .quantile(shadow_quantile)
        .rename("shadow_q95")
        .reset_index()
    )
    real_data = data[data["group_id"].isin(pairs["real_group_id"])].copy()
    real_data = real_data.merge(
        pairs,
        left_on="group_id",
        right_on="real_group_id",
        how="left",
        suffixes=("", "_pair"),
        validate="many_to_one",
    )
    real_data = real_data.merge(
        quantiles,
        on=[*unit_columns, "real_group_id"],
        how="left",
        validate="many_to_one",
    )
    if real_data["shadow_q95"].isna().any():
        raise ValueError("Could not resolve a matched shadow Q95 for every real PFI row")
    if "group_width_pair" in real_data:
        pair_width = pd.to_numeric(real_data["group_width_pair"], errors="coerce")
        if pair_width.notna().any() and pair_width.isna().any():
            raise ValueError("Matched-pair group_width must be complete when supplied")
        if pair_width.notna().all() and "group_width" in real_data:
            observed = pd.to_numeric(real_data["group_width"], errors="raise")
            if not np.array_equal(observed.to_numpy(), pair_width.to_numpy()):
                raise ValueError("Observed and matched-pair group widths differ")
        if pair_width.notna().all():
            real_data["group_width"] = pair_width
        real_data = real_data.drop(columns=["group_width_pair"])
    elif "group_width" not in real_data:
        real_data["group_width"] = real_data["group_id"].map(
            pair_lookup["group_width"]
        )
    widths = pd.to_numeric(real_data["group_width"], errors="raise")
    if not np.isfinite(widths).all() or widths.le(0).any():
        raise ValueError("group_width must be finite and positive")

    real_data["gap"] = real_data["raw"] - real_data["shadow_q95"]
    real_data["raw_width_normalized"] = real_data["raw"] / widths
    real_data["shadow_q95_width_normalized"] = real_data["shadow_q95"] / widths
    real_data["gap_width_normalized"] = real_data["gap"] / widths
    real_data["width_normalized"] = real_data["gap_width_normalized"]
    real_data["shadow_quantile"] = float(shadow_quantile)
    ordered = [
        *unit_columns,
        *(["repeat"] if "repeat" in real_data else []),
        "group_id",
        "family",
        "group_width",
        "raw",
        "shadow_q95",
        "gap",
        "raw_width_normalized",
        "shadow_q95_width_normalized",
        "gap_width_normalized",
        "width_normalized",
        "shadow_group_id",
        "shadow_quantile",
    ]
    extras = [column for column in real_data if column not in ordered]
    return real_data.loc[:, [column for column in ordered if column in real_data] + extras]


def grouped_pfi_with_shadow_calibration(
    fitted_estimator,
    shadow_data: MatchedShadowGroups,
    y_evaluation,
    *,
    fold: int,
    seed: int,
    n_repeats: int = N_PERMUTATION_REPEATS,
    scoring: Callable | None = None,
    endpoint: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute raw PFI and its matched-shadow calibration for one held-out unit."""
    raw = heldout_grouped_permutation_importance(
        fitted_estimator,
        shadow_data.evaluation,
        y_evaluation,
        shadow_data.group_map,
        fold=fold,
        seed=seed,
        n_repeats=n_repeats,
        scoring=scoring,
        endpoint=endpoint,
    )
    return raw, calibrate_grouped_pfi(raw, shadow_data.shadow_pairs)


def assign_empirical_states(
    calibrated_importances: pd.DataFrame,
    *,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    random_state: int = 20260730,
    minimum_folds: int = N_SCREENING_FOLDS,
    minimum_seeds: int = len(FIXED_SCREENING_SEEDS),
) -> pd.DataFrame:
    """Assign descriptive ``keep``/``review``/``drop`` states.

    Fold-seed medians are the resampling units, preventing the 30 permutation
    repeats from being treated as 30 independent fitted models.  ``keep`` means
    the empirical bootstrap interval for median shadow gap is wholly above
    zero; ``drop`` means it is at or below zero; overlap or coverage below the
    frozen five-fold/five-seed protocol is ``review``.  These are engineering
    states, not significance labels.
    """
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be at least one")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if minimum_folds < 1 or minimum_seeds < 1:
        raise ValueError("minimum_folds and minimum_seeds must be positive")
    required = {"group_id", "gap", "raw", "shadow_q95", "width_normalized"}
    missing = required - set(calibrated_importances)
    if missing:
        raise ValueError(f"calibrated_importances is missing columns: {sorted(missing)}")
    data = calibrated_importances.copy()
    for column in ("gap", "raw", "shadow_q95", "width_normalized"):
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not np.isfinite(data[column]).all():
            raise ValueError(f"{column} must contain only finite values")
    if "fold" not in data:
        data["fold"] = 0
    if "seed" not in data:
        data["seed"] = 0
    strata = ["group_id"]
    if "endpoint" in data:
        strata.insert(0, "endpoint")
    unit_columns = [*strata, "fold", "seed"]
    unit = (
        data.groupby(unit_columns, sort=False, dropna=False)
        .agg(
            raw=("raw", "median"),
            shadow_q95=("shadow_q95", "median"),
            gap=("gap", "median"),
            width_normalized=("width_normalized", "median"),
        )
        .reset_index()
    )
    rng = np.random.default_rng(random_state)
    alpha = (1.0 - confidence) / 2.0
    rows: list[dict[str, object]] = []
    group_key = strata[0] if len(strata) == 1 else strata
    for key, frame in unit.groupby(group_key, sort=False, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        values = frame["gap"].to_numpy(dtype=float)
        samples = np.empty(n_bootstrap, dtype=float)
        for iteration in range(n_bootstrap):
            samples[iteration] = float(
                np.median(rng.choice(values, size=len(values), replace=True))
            )
        lower, upper = np.quantile(samples, [alpha, 1.0 - alpha])
        state = _three_state(float(lower), float(upper))
        n_folds = int(frame["fold"].nunique())
        n_seeds = int(frame["seed"].nunique())
        if n_folds < minimum_folds or n_seeds < minimum_seeds:
            state = "review"
        row = dict(zip(strata, key, strict=True))
        row.update(
            {
                "raw": float(frame["raw"].median()),
                "shadow_q95": float(frame["shadow_q95"].median()),
                "gap": float(np.median(values)),
                "width_normalized": float(frame["width_normalized"].median()),
                "gap_ci_lower": float(lower),
                "gap_ci_upper": float(upper),
                "state": state,
                "n_folds": n_folds,
                "n_seeds": n_seeds,
                "n_fold_seed_units": len(frame),
                "stability_above_shadow": float(np.mean(values > 0.0)),
                "interpretation": "empirical_engineering_state_not_significance",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


empirical_keep_review_drop = assign_empirical_states


def common_reduced_state_table(
    endpoint_states: pd.DataFrame | Mapping[str, object],
) -> pd.DataFrame:
    """Combine endpoint states; drop a group only when every endpoint drops it.

    At least two endpoint state sets are required.  Any ``review`` state is
    retained in the common reduced set.
    """
    data = _normalise_endpoint_states(endpoint_states)
    endpoints = tuple(data["endpoint"].drop_duplicates())
    if len(endpoints) < 2:
        raise ValueError("At least two endpoints are required for a common reduced set")
    expected = set(endpoints)
    rows: list[dict[str, object]] = []
    for group_id, frame in data.groupby("group_id", sort=False):
        observed = set(frame["endpoint"])
        if observed != expected:
            raise ValueError(
                f"Group {group_id!r} has endpoint coverage {sorted(observed)}, "
                f"expected {sorted(expected)}"
            )
        states = {
            str(row.endpoint): str(row.state)
            for row in frame.loc[:, ["endpoint", "state"]].itertuples(index=False)
        }
        drop = all(state == "drop" for state in states.values())
        row: dict[str, object] = {
            "group_id": str(group_id),
            "common_state": "drop" if drop else "retain",
            "retain": not drop,
            "rule": "drop_only_if_all_endpoints_drop_review_is_retained",
        }
        row.update({f"state__{endpoint}": states[str(endpoint)] for endpoint in endpoints})
        rows.append(row)
    return pd.DataFrame(rows)


def common_reduced_groups(
    endpoint_states: pd.DataFrame | Mapping[str, object],
) -> tuple[str, ...]:
    """Return group IDs retained by the conservative common-endpoint rule."""
    table = common_reduced_state_table(endpoint_states)
    return tuple(table.loc[table["retain"], "group_id"].astype(str))


def select_common_reduced_features(
    endpoint_states: pd.DataFrame | Mapping[str, object],
    group_map: pd.DataFrame,
) -> tuple[str, ...]:
    """Return shadow-free feature names for the common reduced group set."""
    retained = set(common_reduced_groups(endpoint_states))
    if not {"feature_name", "group_id"}.issubset(group_map):
        raise ValueError("group_map must contain feature_name and group_id")
    data = group_map.copy()
    if "is_shadow" in data:
        shadow_flag = data["is_shadow"].map(
            lambda value: (
                value
                if isinstance(value, (bool, np.bool_))
                else str(value).strip().lower() in {"1", "true", "yes"}
            )
        )
        data = data[~shadow_flag]
    data = data[~data["feature_name"].astype(str).map(is_shadow_name)]
    return tuple(
        data.loc[data["group_id"].astype(str).isin(retained), "feature_name"].astype(str)
    )


def is_shadow_name(value: object) -> bool:
    """Return whether a feature/group name is reserved for a shadow control."""
    name = str(value).lower()
    return name.startswith(("shadow__", "noise__")) or "__shadow_" in name


def _validate_pfi_group_map(
    group_map: pd.DataFrame, feature_names: Sequence[object]
) -> pd.DataFrame:
    if not isinstance(group_map, pd.DataFrame):
        raise TypeError("group_map must be a pandas DataFrame")
    if not {"feature_name", "group_id"}.issubset(group_map):
        raise ValueError("group_map must contain feature_name and group_id")
    out = group_map.copy()
    out["feature_name"] = out["feature_name"].astype(str)
    out["group_id"] = out["group_id"].astype(str)
    expected = [str(column) for column in feature_names]
    if out["feature_name"].duplicated().any():
        raise ValueError("group_map feature names must be unique")
    if set(out["feature_name"]) != set(expected):
        raise ValueError("group_map must cover every feature matrix column exactly")
    return out.set_index("feature_name").loc[expected].reset_index()


def _call_score(
    scoring: Callable | None,
    estimator,
    X: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    if scoring is None:
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        if not mask.any():
            raise ValueError("No finite target/prediction pairs are available")
        return -float(np.mean(np.abs(y_true[mask] - y_pred[mask])))
    try:
        value = scoring(y_true, y_pred)
    except TypeError:
        value = scoring(estimator, X, y_true)
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("scoring must return a finite scalar")
    return value


def _normalise_raw_importance_table(raw_importances: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(raw_importances, pd.DataFrame):
        raise TypeError("raw_importances must be a pandas DataFrame")
    if "group_id" not in raw_importances:
        raise ValueError("raw_importances must contain group_id")
    data = raw_importances.copy()
    source = next(
        (
            column
            for column in ("raw", "importance_raw", "importance")
            if column in data
        ),
        None,
    )
    if source is None:
        raise ValueError("raw_importances must contain raw or importance")
    data["raw"] = pd.to_numeric(data[source], errors="raise")
    if not np.isfinite(data["raw"]).all():
        raise ValueError("raw importance values must be finite")
    data["group_id"] = data["group_id"].astype(str)
    return data


def _normalise_shadow_pairs(
    shadow_pairs: pd.DataFrame | Mapping[str, str],
) -> pd.DataFrame:
    if isinstance(shadow_pairs, Mapping):
        pairs = pd.DataFrame(
            {
                "real_group_id": [str(key) for key in shadow_pairs],
                "shadow_group_id": [str(value) for value in shadow_pairs.values()],
            }
        )
    elif isinstance(shadow_pairs, pd.DataFrame):
        pairs = shadow_pairs.copy()
    else:
        raise TypeError("shadow_pairs must be a DataFrame or real-to-shadow mapping")
    required = {"real_group_id", "shadow_group_id"}
    if not required.issubset(pairs):
        raise ValueError(f"shadow_pairs is missing columns: {sorted(required - set(pairs))}")
    pairs["real_group_id"] = pairs["real_group_id"].astype(str)
    pairs["shadow_group_id"] = pairs["shadow_group_id"].astype(str)
    if pairs["real_group_id"].duplicated().any():
        raise ValueError("Each real group must have exactly one matched shadow")
    if pairs["shadow_group_id"].duplicated().any():
        raise ValueError("A matched shadow cannot calibrate more than one real group")
    if "group_width" not in pairs:
        pairs["group_width"] = np.nan
    if "family" not in pairs:
        pairs["family"] = "unknown"
    return pairs


def _normalise_endpoint_states(
    endpoint_states: pd.DataFrame | Mapping[str, object],
) -> pd.DataFrame:
    if isinstance(endpoint_states, pd.DataFrame):
        data = endpoint_states.copy()
    elif isinstance(endpoint_states, Mapping):
        rows: list[dict[str, str]] = []
        for endpoint, values in endpoint_states.items():
            if isinstance(values, pd.DataFrame):
                if not {"group_id", "state"}.issubset(values):
                    raise ValueError(
                        f"State table for {endpoint!r} needs group_id and state"
                    )
                rows.extend(
                    {
                        "endpoint": str(endpoint),
                        "group_id": str(row.group_id),
                        "state": str(row.state),
                    }
                    for row in values.loc[:, ["group_id", "state"]].itertuples(
                        index=False
                    )
                )
            elif isinstance(values, Mapping):
                rows.extend(
                    {
                        "endpoint": str(endpoint),
                        "group_id": str(group_id),
                        "state": str(state),
                    }
                    for group_id, state in values.items()
                )
            else:
                raise TypeError(
                    "Endpoint state values must be DataFrames or group-to-state mappings"
                )
        data = pd.DataFrame(rows)
    else:
        raise TypeError("endpoint_states must be a DataFrame or mapping")
    required = {"endpoint", "group_id", "state"}
    if not required.issubset(data):
        raise ValueError(f"endpoint_states is missing columns: {sorted(required - set(data))}")
    data = data.loc[:, ["endpoint", "group_id", "state"]].copy()
    for column in data:
        data[column] = data[column].astype(str)
    invalid = sorted(set(data["state"]) - {"keep", "review", "drop"})
    if invalid:
        raise ValueError(f"Invalid empirical states: {invalid}")
    if data.duplicated(["endpoint", "group_id"]).any():
        raise ValueError("Each endpoint/group pair must occur exactly once")
    return data


def _three_state(lower: float, upper: float) -> str:
    if lower > 0.0:
        return "keep"
    if upper <= 0.0:
        return "drop"
    return "review"
