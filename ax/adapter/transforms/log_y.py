#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

from __future__ import annotations

from collections.abc import Callable, Iterable
from logging import Logger
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from ax.adapter.data_utils import ExperimentData
from ax.adapter.transforms.base import Transform
from ax.adapter.transforms.utils import match_ci_width, T_MATCH_CI_WIDTH
from ax.core.observation import ObservationData, ObservationFeatures
from ax.core.optimization_config import (
    MultiObjectiveOptimizationConfig,
    OptimizationConfig,
)
from ax.core.outcome_constraint import OutcomeConstraint
from ax.core.search_space import SearchSpace
from ax.core.types import ComparisonOp
from ax.generators.types import TConfig
from ax.utils.common.logger import get_logger
from ax.utils.common.sympy import build_constraint_expression_str
from pyre_extensions import assert_is_instance


if TYPE_CHECKING:
    # import as module to make sphinx-autodoc-typehints happy
    from ax.adapter import base as base_adapter  # noqa F401


logger: Logger = get_logger(__name__)


class LogY(Transform):
    """Apply (natural) log-transform to Y.

    By default, match the first two moments of a log-normal observation to
    those of its underlying normal distribution. Set ``match_ci_width=True``
    to match the width of the transformed confidence interval instead.

    Transform is applied only for the metrics specified in the transform config.
    Transform is done in-place.

    NOTE: If the observation noise is not provided, we simply log-transform the
    mean as if the observation noise was zero. This can be inaccurate when the
    unknown observation noise is large.
    """

    def __init__(
        self,
        search_space: SearchSpace | None = None,
        experiment_data: ExperimentData | None = None,
        adapter: base_adapter.Adapter | None = None,
        config: TConfig | None = None,
    ) -> None:
        super().__init__(
            search_space=search_space,
            experiment_data=experiment_data,
            adapter=adapter,
            config=config,
        )
        self.metric_signatures: list[str] = [
            assert_is_instance(m, str)
            for m in list(assert_is_instance(self.config.get("metrics", []), Iterable))
        ]
        self._match_ci_width = self.config.get("match_ci_width", False)
        if self._match_ci_width:
            # perform moment-matching to compute variance that results in a CI
            # of same width as the when transforming the moments
            self._transform: T_MATCH_CI_WIDTH = lambda m, v: match_ci_width(
                mean=m, sem=None, variance=v, transform=np.log
            )
            self._untransform: T_MATCH_CI_WIDTH = lambda m, v: match_ci_width(
                mean=m, sem=None, variance=v, transform=np.exp
            )
        else:
            self._transform = lognorm_to_norm
            self._untransform = norm_to_lognorm

    def _check_scalarized_constraint(
        self,
        c: OutcomeConstraint,
        *,
        untransform: bool = False,
    ) -> None:
        """Raise if a scalarized constraint involves any log-transformed metric."""
        intersection = set(c.metric_signatures) & set(self.metric_signatures)
        if not intersection:
            return
        if untransform:
            raise ValueError(
                f"LogY cannot untransform scalarized outcome constraint "
                f"involving metric(s) {intersection}."
            )
        raise NotImplementedError(
            f"LogY cannot be used for metric(s) {intersection} "
            "that are part of a scalarized outcome constraint."
        )

    def transform_optimization_config(
        self,
        optimization_config: OptimizationConfig,
        adapter: base_adapter.Adapter | None = None,
        fixed_features: ObservationFeatures | None = None,
    ) -> OptimizationConfig:
        new_outcome_constraints = []
        for c in optimization_config.outcome_constraints:
            if c.is_scalarized:
                self._check_scalarized_constraint(c)
                new_outcome_constraints.append(c)
                continue
            sig = c.metric_signatures[0]
            if sig in self.metric_signatures:
                base_str = (
                    f"LogY transform cannot be applied to metric {c.metric_names[0]}"
                )
                if c.relative:
                    raise ValueError(
                        f"{base_str} since it is subject to a relative constraint."
                    )
                elif c.bound <= 0:
                    raise ValueError(
                        f"{base_str} since the bound isn't positive, got: {c.bound}."
                    )
                else:
                    new_expr = build_constraint_expression_str(
                        metric_weights=c.metric_weights,
                        op=">=" if c.op == ComparisonOp.GEQ else "<=",
                        bound=np.log(c.bound),
                        relative=c.relative,
                    )
                    new_outcome_constraints.append(
                        OutcomeConstraint(
                            expression=new_expr,
                            metric_name_to_signature=c.metric_name_to_signature,
                        )
                    )
            else:
                new_outcome_constraints.append(c)
        optimization_config.outcome_constraints = new_outcome_constraints

        if isinstance(optimization_config, MultiObjectiveOptimizationConfig):
            new_thresholds = []
            for c in optimization_config.objective_thresholds:
                if c.is_scalarized:
                    self._check_scalarized_constraint(c)
                    new_thresholds.append(c)
                    continue
                sig = c.metric_signatures[0]
                if sig in self.metric_signatures:
                    base_str = (
                        f"LogY transform cannot be applied to metric "
                        f"{c.metric_names[0]}"
                    )
                    if c.relative:
                        raise ValueError(
                            f"{base_str} since it is subject to a relative constraint."
                        )
                    elif c.bound <= 0:
                        raise ValueError(
                            f"{base_str} since the bound isn't positive, "
                            f"got: {c.bound}."
                        )
                    else:
                        metric_name_weights = [
                            (name, w)
                            for name, (_, w) in zip(c.metric_names, c.metric_weights)
                        ]
                        new_expr = build_constraint_expression_str(
                            metric_weights=metric_name_weights,
                            op=">=" if c.op == ComparisonOp.GEQ else "<=",
                            bound=np.log(c.bound),
                            relative=c.relative,
                        )
                        new_thresholds.append(
                            OutcomeConstraint(
                                expression=new_expr,
                                metric_name_to_signature=c.metric_name_to_signature,
                            )
                        )
                else:
                    new_thresholds.append(c)
            optimization_config.objective_thresholds = new_thresholds

        return optimization_config

    def _tf_obs_data(
        self,
        observation_data: list[ObservationData],
        transform: Callable[
            [npt.NDArray, npt.NDArray], tuple[npt.NDArray, npt.NDArray]
        ],
    ) -> list[ObservationData]:
        if len(self.metric_signatures) == 0:
            return observation_data
        for obsd in observation_data:
            cov = obsd.covariance
            # Check for correlations in the covariance matrix
            diff = cov - np.diag(np.diag(cov))
            if not np.all(np.isnan(diff) | (diff == 0)):
                raise NotImplementedError(
                    "LogY transform does not support correlated observations"
                )

            idcs = [
                i
                for i, m in enumerate(obsd.metric_signatures)
                if m in self.metric_signatures
            ]
            if len(idcs) != len(obsd.metric_signatures):
                for i, m in enumerate(obsd.metric_signatures):
                    if m in self.metric_signatures:
                        mean_i = np.array(obsd.means[i], ndmin=1)
                        var_i = np.array([obsd.covariance[i, i]])
                        transformed_mean, transformed_var = transform(mean_i, var_i)
                        obsd.means[i] = transformed_mean[0]
                        obsd.covariance[i, i] = transformed_var[0]
            else:
                # All metrics are being transformed
                variance = np.diag(cov)
                obsd.means, transformed_var = transform(obsd.means, variance)
                obsd.covariance = np.diag(transformed_var)
        return observation_data

    def _transform_observation_data(
        self,
        observation_data: list[ObservationData],
    ) -> list[ObservationData]:
        return self._tf_obs_data(observation_data, self._transform)

    def _untransform_observation_data(
        self,
        observation_data: list[ObservationData],
    ) -> list[ObservationData]:
        return self._tf_obs_data(observation_data, self._untransform)

    def untransform_outcome_constraints(
        self,
        outcome_constraints: list[OutcomeConstraint],
        fixed_features: ObservationFeatures | None = None,
    ) -> list[OutcomeConstraint]:
        result = []
        for c in outcome_constraints:
            if c.is_scalarized:
                self._check_scalarized_constraint(c, untransform=True)
                result.append(c)
                continue
            sig = c.metric_signatures[0]
            if sig in self.metric_signatures:
                if c.relative:
                    raise ValueError("Unexpected relative transform.")
                new_expr = build_constraint_expression_str(
                    metric_weights=c.metric_weights,
                    op=">=" if c.op == ComparisonOp.GEQ else "<=",
                    bound=np.exp(c.bound),
                    relative=c.relative,
                )
                result.append(
                    OutcomeConstraint(
                        expression=new_expr,
                        metric_name_to_signature=c.metric_name_to_signature,
                    )
                )
            else:
                result.append(c)
        return result

    def transform_experiment_data(
        self, experiment_data: ExperimentData
    ) -> ExperimentData:
        if len(self.metric_signatures) == 0:
            return experiment_data
        obs_data = experiment_data.observation_data
        for metric in self.metric_signatures:
            means = obs_data["mean", metric].to_numpy()
            sems = obs_data["sem", metric].to_numpy()
            if self._match_ci_width:
                transformed_means, transformed_sems = match_ci_width(
                    mean=means, sem=sems, variance=None, transform=np.log
                )
            else:
                transformed_means, transformed_sems = _lognorm_to_norm_sem(means, sems)
            obs_data["mean", metric] = transformed_means
            obs_data["sem", metric] = transformed_sems
        return ExperimentData(
            arm_data=experiment_data.arm_data, observation_data=obs_data
        )


def _normal_moments(
    log_mean: npt.NDArray,
    log_relative_variance: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Compute normal moments without materializing variance / mean**2."""
    # logaddexp(0, x) evaluates log(1 + exp(x)) without losing small
    # relative variances to rounding or overflowing for large ones.
    # Zero noise corresponds to x = -inf. Missing noise should give the
    # same mean adjustment as zero noise, but retain a NaN variance.
    missing = np.isnan(log_relative_variance)
    with np.errstate(under="ignore"):
        variance = np.logaddexp(0.0, np.where(missing, -np.inf, log_relative_variance))
        normal_mean = log_mean - 0.5 * variance
    return normal_mean, np.where(missing, np.nan, variance)


def _lognorm_to_norm_sem(
    mean: npt.NDArray,
    sem: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Transform experiment data without squaring the original SEM."""
    log_mean = np.log(mean)
    with np.errstate(divide="ignore"):
        log_ratio = np.log(sem) - log_mean
    normal_mean, variance = _normal_moments(log_mean, 2 * log_ratio)

    # When the variance becomes subnormal, taking its square root can
    # lose precision or give zero for a representable SEM. At this scale
    # sqrt(log1p(r**2)) rounds to r, where r = sem / mean.
    normal_sem = np.sqrt(variance)
    with np.errstate(under="ignore"):
        np.divide(
            sem,
            mean,
            out=normal_sem,
            where=variance < np.finfo(variance.dtype).tiny,
        )
    return normal_mean, normal_sem


def lognorm_to_norm(
    mu_ln: npt.NDArray,
    var_ln: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Compute mean and variance of a MVN from those of the associated log-MVN.

    If `Y` is log-normal with mean mu_ln and variance var_ln, then
    `X ~ N(mu_n, var_n)` with

        var_n_{i} = log(1 + var_ln_{i} / mu_ln_{i}**2)
        mu_n_{i} = log(mu_ln_{i}) - 0.5 * var_n_{i}

    NOTE: If the observation noise is not provided, we simply log-transform the
    mean as if the observation noise was zero. This can be inaccurate when the
    unknown observation noise is large.
    """
    log_mean = np.log(mu_ln)
    # log(0) = -inf represents a deterministic observation.
    with np.errstate(divide="ignore"):
        log_relative_variance = np.log(var_ln) - 2 * log_mean
    return _normal_moments(log_mean, log_relative_variance)


def norm_to_lognorm(
    mu_n: npt.NDArray,
    var_n: npt.NDArray,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Compute mean and variance of a log-MVN from its MVN sufficient statistics.

    If `X ~ N(mu_n, var_n)` and `Y = exp(X)`, then `Y` is log-normal with

        mu_ln_{i} = exp(mu_n_{i} + 0.5 * var_n_{i})
        var_ln_{i} = (exp(var_n_{i}) - 1) * exp(2 * mu_n_{i} + var_n_{i})

    NOTE: If the observation noise is not provided, we simply take the exponent of the
    mean as if the observation noise was zero. This can be inaccurate when the
    unknown observation noise is large.
    """
    missing = np.isnan(var_n)
    variance = np.where(missing, 0.0, var_n)
    # A subnormal variance can lose a bit when halved for the mean.
    # Keep the full variance for the second moment below.
    with np.errstate(under="ignore"):
        correction = 0.5 * variance
    mu_ln = np.exp(mu_n + correction)

    # Rearrange the variance as
    #   (1 - exp(-v)) * exp(2 * (mu + v)).
    # expm1 preserves small v. Combining the factors in log space keeps
    # the product finite even when the exponential alone would overflow.
    # For v = 0 the log factor is -inf, giving exactly zero variance.
    # expm1 can signal underflow for subnormal v even when the final variance is normal.
    with np.errstate(divide="ignore", under="ignore"):
        log_factor = np.log(-np.expm1(-variance))
    var_ln = np.exp(log_factor + 2 * (mu_n + variance))
    return mu_ln, np.where(missing, np.nan, var_ln)
