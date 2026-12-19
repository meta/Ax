#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import math
from copy import deepcopy

import numpy as np
import numpy.typing as npt
import torch
from ax.adapter.base import DataLoaderConfig
from ax.adapter.data_utils import extract_experiment_data
from ax.adapter.torch import TorchAdapter
from ax.adapter.transforms.log_y import (
    lognorm_to_norm,
    LogY,
    match_ci_width,
    norm_to_lognorm,
)
from ax.core.metric import Metric
from ax.core.objective import MultiObjective, Objective
from ax.core.observation import ObservationData
from ax.core.optimization_config import (
    MultiObjectiveOptimizationConfig,
    OptimizationConfig,
)
from ax.core.outcome_constraint import ObjectiveThreshold, OutcomeConstraint
from ax.generators.torch.botorch_modular.generator import BoTorchGenerator
from ax.generators.types import TConfig
from ax.utils.common.testutils import TestCase
from ax.utils.testing.core_stubs import (
    get_experiment_with_observations,
    get_outcome_constraint,
)
from ax.utils.testing.mock import mock_botorch_optimize
from pandas.testing import assert_frame_equal


class LogYTransformTest(TestCase):
    def test_Init(self) -> None:
        # test default init with no config (no-op transform)
        tf = LogY()
        self.assertEqual(len(tf.metric_signatures), 0)
        # test init with empty metrics list (no-op transform)
        tf = LogY(config={"metrics": []})
        self.assertEqual(len(tf.metric_signatures), 0)
        # test default init
        tf = LogY(config={"metrics": ["m1"]})
        self.assertEqual(tf._transform, lognorm_to_norm)
        self.assertEqual(tf._untransform, norm_to_lognorm)
        # test match_ci_width init
        tf = LogY(
            config={"metrics": ["m1"], "match_ci_width": True},
        )
        self.assertTrue("<lambda>" in tf._transform.__name__)
        self.assertTrue("<lambda>" in tf._untransform.__name__)
        # Test with variance (1D array)
        test_mean = np.array([1.0])
        test_var = np.array([0.1])
        expected_mean, expected_var = match_ci_width(
            mean=test_mean, sem=None, variance=test_var, transform=np.log
        )
        self.assertEqual(
            tf._transform(test_mean, test_var),
            (expected_mean, expected_var),
        )
        test_mean_exp = np.array([0.0])
        test_var_exp = np.array([0.1])
        expected_mean_exp, expected_var_exp = match_ci_width(
            mean=test_mean_exp, sem=None, variance=test_var_exp, transform=np.exp
        )
        self.assertEqual(
            tf._untransform(test_mean_exp, test_var_exp),
            (expected_mean_exp, expected_var_exp),
        )

    def test_TransformObservations(self) -> None:
        obsd_with_noise = ObservationData(
            metric_signatures=["m1", "m2", "m3"],
            means=np.array([0.5, 1.0, 1.0]),
            covariance=np.diag(np.array([1.0, 1.0, np.exp(1) - 1])),
        )
        # test default transform
        obsd1_t = ObservationData(
            metric_signatures=["m1", "m2", "m3"],
            means=np.array([0.5, 1.0, -0.5]),
            covariance=np.diag(np.array([1.0, 1.0, 1.0])),
        )
        tf = LogY(config={"metrics": ["m3"]})
        obsd1 = deepcopy(obsd_with_noise)
        obsd1_ = tf._transform_observation_data([obsd1])
        self.assertTrue(np.allclose(obsd1_[0].means, obsd1_t.means))
        self.assertTrue(np.allclose(obsd1_[0].covariance, obsd1_t.covariance))

        obsd1 = tf._untransform_observation_data(obsd1_)
        self.assertTrue(np.allclose(obsd1[0].means, obsd_with_noise.means))
        self.assertTrue(np.allclose(obsd1[0].covariance, obsd_with_noise.covariance))

        # test raise on non-independent noise
        obsd1_ = deepcopy(obsd_with_noise)
        obsd1_.covariance[0, 2] = 0.1
        obsd1_.covariance[2, 0] = 0.1
        with self.assertRaises(NotImplementedError):
            tf._transform_observation_data([obsd1_])
        # test raise on full covariance for single metric (no longer supported)
        Z = np.zeros((3, 3))
        Z[0, 2] = np.sqrt(np.exp(1)) - 1
        Z[2, 0] = np.sqrt(np.exp(1)) - 1
        obsd1 = ObservationData(
            metric_signatures=["m3", "m3", "m3"],
            means=np.ones(3),
            covariance=np.diag(np.ones(3) * (np.exp(1) - 1)) + Z,
        )
        with self.assertRaises(NotImplementedError):
            tf._transform_observation_data([obsd1])

        # Test with unknown noise.
        obsd_without_noise = ObservationData(
            metric_signatures=["m1", "m2"],
            means=np.array([1.0, 2.0]),
            covariance=np.diag(np.array([float("nan"), float("nan")])),
        )
        tf = LogY(config={"metrics": ["m1", "m2"]})
        tf_obsd = tf._transform_observation_data([deepcopy(obsd_without_noise)])
        expected_mean = np.log(obsd_without_noise.means)
        self.assertTrue(np.allclose(tf_obsd[0].means, expected_mean))
        self.assertTrue(
            np.array_equal(
                tf_obsd[0].covariance, obsd_without_noise.covariance, equal_nan=True
            )
        )

    def test_TransformOptimizationConfig(self) -> None:
        # basic test
        m1 = Metric(name="m1")
        objective_m1 = Objective(metric=m1, minimize=False)
        oc = OptimizationConfig(objective=objective_m1, outcome_constraints=[])
        tf = LogY(search_space=None, config={"metrics": ["m1"]})
        oc_tf = tf.transform_optimization_config(deepcopy(oc), None, None)
        self.assertEqual(oc_tf, oc)
        # output constraint on a different metric should work
        m2 = Metric(name="m2")
        oc = OptimizationConfig(
            objective=objective_m1,
            outcome_constraints=[
                get_outcome_constraint(metric=m2, bound=-1, relative=False)
            ],
        )
        oc_tf = tf.transform_optimization_config(deepcopy(oc), None, None)
        self.assertEqual(oc_tf, oc)
        # output constraint with a negative bound should fail
        objective_m2 = Objective(metric=m2, minimize=False)
        oc = OptimizationConfig(
            objective=objective_m2,
            outcome_constraints=[
                get_outcome_constraint(metric=m1, bound=-1.234, relative=False)
            ],
        )
        with self.assertRaises(ValueError) as cm:
            #  `None`.
            tf.transform_optimization_config(oc, None, None)
        self.assertEqual(
            "LogY transform cannot be applied to metric m1 since the "
            "bound isn't positive, got: -1.234.",
            str(cm.exception),
        )
        # output constraint with a zero bound should also fail
        oc = OptimizationConfig(
            objective=objective_m2,
            outcome_constraints=[
                get_outcome_constraint(metric=m1, bound=0, relative=False)
            ],
        )
        with self.assertRaises(ValueError) as cm:
            #  `None`.
            tf.transform_optimization_config(oc, None, None)
        self.assertEqual(
            "LogY transform cannot be applied to metric m1 since the "
            "bound isn't positive, got: 0.0.",
            str(cm.exception),
        )
        # output constraint with a positive bound should work
        oc = OptimizationConfig(
            objective=objective_m2,
            outcome_constraints=[
                get_outcome_constraint(metric=m1, bound=2.345, relative=False)
            ],
        )
        oc_tf = tf.transform_optimization_config(deepcopy(oc), None, None)
        oc.outcome_constraints[0] = OutcomeConstraint(
            metric=m1,
            op=oc.outcome_constraints[0].op,
            bound=math.log(2.345),
            relative=oc.outcome_constraints[0].relative,
        )
        self.assertEqual(oc_tf, oc)
        # output constraint with a relative bound should fail
        oc = OptimizationConfig(
            objective=objective_m2,
            outcome_constraints=[
                get_outcome_constraint(metric=m1, bound=2.345, relative=True)
            ],
        )
        with self.assertRaises(ValueError) as cm:
            #  `None`.
            tf.transform_optimization_config(oc, None, None)
        self.assertEqual(
            "LogY transform cannot be applied to metric m1 since it is "
            "subject to a relative constraint.",
            str(cm.exception),
        )

        # Multi-metric constraint involving a log-transformed metric fails even
        # when the transformed metric is not first.
        scalarized_with_m1 = OutcomeConstraint(
            expression="m3 + m1 <= 5.0",
            metric_name_to_signature={"m3": "m3", "m1": "m1"},
        )
        with self.assertRaisesRegex(
            NotImplementedError, "LogY cannot be used for metric"
        ):
            tf.transform_optimization_config(
                OptimizationConfig(
                    objective=objective_m2,
                    outcome_constraints=[scalarized_with_m1],
                ),
                None,
                None,
            )
        with self.assertRaisesRegex(
            ValueError, "LogY cannot untransform scalarized outcome constraint"
        ):
            tf.untransform_outcome_constraints([scalarized_with_m1])

        # Multi-metric constraint on non-transformed metrics passes through.
        scalarized_unrelated = OutcomeConstraint(
            expression="m3 + m4 <= 5.0",
            metric_name_to_signature={"m3": "m3", "m4": "m4"},
        )
        oc_unrelated = OptimizationConfig(
            objective=objective_m2,
            outcome_constraints=[scalarized_unrelated],
        )
        self.assertEqual(
            tf.transform_optimization_config(deepcopy(oc_unrelated), None, None),
            oc_unrelated,
        )
        self.assertEqual(
            tf.untransform_outcome_constraints([scalarized_unrelated]),
            [scalarized_unrelated],
        )

    def test_TransformOptimizationConfigMOO(self) -> None:
        m1 = Metric(name="m1", lower_is_better=False)
        m2 = Metric(name="m2", lower_is_better=True)
        mo = MultiObjective(
            objectives=[
                Objective(metric=m1, minimize=False),
                Objective(metric=m2, minimize=True),
            ],
        )
        objective_thresholds: list[OutcomeConstraint] = [
            ObjectiveThreshold(metric=m1, bound=1.234, relative=False),
            ObjectiveThreshold(metric=m2, bound=3.456, relative=False),
        ]
        oc = MultiObjectiveOptimizationConfig(
            objective=mo,
            objective_thresholds=objective_thresholds,
        )
        tf = LogY(search_space=None, config={"metrics": ["m1"]})
        oc_tf = tf.transform_optimization_config(deepcopy(oc), None, None)
        oc.objective_thresholds[0] = ObjectiveThreshold(
            metric=m1, bound=math.log(1.234), relative=False
        )
        self.assertEqual(oc_tf, oc)

        # Scalarized objective threshold touching a log-transformed metric fails;
        # one on unrelated metrics passes through.
        scalarized_thresh_m1 = OutcomeConstraint(
            expression="m3 + m1 >= 1.0",
            metric_name_to_signature={"m3": "m3", "m1": "m1"},
        )
        with self.assertRaisesRegex(
            NotImplementedError, "LogY cannot be used for metric"
        ):
            tf.transform_optimization_config(
                MultiObjectiveOptimizationConfig(
                    objective=mo, objective_thresholds=[scalarized_thresh_m1]
                ),
                None,
                None,
            )
        scalarized_thresh_other = OutcomeConstraint(
            expression="m2 + m3 <= 1.0",
            metric_name_to_signature={"m2": "m2", "m3": "m3"},
        )
        oc_other = MultiObjectiveOptimizationConfig(
            objective=mo, objective_thresholds=[scalarized_thresh_other]
        )
        self.assertEqual(
            tf.transform_optimization_config(deepcopy(oc_other), None, None),
            oc_other,
        )

    def _base_test_transform_experiment_data(
        self,
        config: TConfig,
        observations: list[list[float]],
        sems: list[list[float]],
        expected_m1_means: npt.NDArray[np.float64],
        expected_m1_sems: npt.NDArray[np.float64],
        expected_m2_means: npt.NDArray[np.float64],
        expected_m2_sems: npt.NDArray[np.float64],
    ) -> None:
        # Setup: Create experiment data with observations
        experiment_data = extract_experiment_data(
            experiment=get_experiment_with_observations(
                observations=observations, sems=sems
            ),
            data_loader_config=DataLoaderConfig(),
        )

        # Execute: Transform the experiment data
        tf = LogY(config=config)
        transformed_data = tf.transform_experiment_data(
            experiment_data=deepcopy(experiment_data)
        )

        # Assert: Arm data should be identical
        assert_frame_equal(
            experiment_data.arm_data,
            transformed_data.arm_data,
        )

        # Assert: Observation data should be transformed correctly
        observation_data = transformed_data.observation_data

        # Check m1 transformation
        self.assertTrue(
            np.allclose(
                observation_data["mean", "m1"].values,
                expected_m1_means,
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.allclose(
                observation_data["sem", "m1"].values,
                expected_m1_sems,
                equal_nan=True,
            )
        )

        # Check m2 transformation
        self.assertTrue(
            np.allclose(
                observation_data["mean", "m2"].values,
                expected_m2_means,
                equal_nan=True,
            )
        )
        self.assertTrue(
            np.allclose(
                observation_data["sem", "m2"].values,
                expected_m2_sems,
                equal_nan=True,
            )
        )

    def test_log_y_preserves_small_noise_in_observations(self) -> None:
        # Exercise both the vectorized and the selected-metric paths.
        for metrics in (["m1"], ["m1", "m2"]):
            with self.subTest(metrics=metrics):
                transform = LogY(config={"metrics": metrics})
                data = ObservationData(
                    metric_signatures=["m1", "m2"],
                    means=np.array([1e9, 2.0]),
                    covariance=np.diag([1.0, 0.25]),
                )
                original = deepcopy(data)
                transform._transform_observation_data([data])
                self.assertAlmostEqual(data.means[0], math.log(1e9))
                np.testing.assert_allclose(data.covariance[0, 0], 1e-18, atol=0)
                if "m2" not in metrics:
                    self.assertEqual(data.means[1], 2.0)
                    self.assertEqual(data.covariance[1, 1], 0.25)

                transform._untransform_observation_data([data])
                np.testing.assert_allclose(data.means, original.means)
                np.testing.assert_allclose(data.covariance, original.covariance)

    def test_experiment_data_in_different_units(self) -> None:
        # Rescaling a measurement and its SEM together shifts only the log
        # mean. Neither the original variance nor the squared mean has to fit.
        scales = np.array([1e-200, 1.0, 1e200])
        experiment = get_experiment_with_observations(
            observations=[[s, 3.0] for s in scales.tolist()],
            sems=[[s / 2, 0.2] for s in scales.tolist()],
        )
        data = extract_experiment_data(
            experiment=experiment, data_loader_config=DataLoaderConfig()
        )
        transform = LogY(config={"metrics": ["m1"]})
        with np.errstate(all="raise"):
            result = transform.transform_experiment_data(data).observation_data

        expected_variance = math.log1p(0.25)
        np.testing.assert_allclose(
            result["mean", "m1"], np.log(scales) - expected_variance / 2
        )
        np.testing.assert_allclose(result["sem", "m1"], math.sqrt(expected_variance))
        np.testing.assert_array_equal(result["mean", "m2"], 3.0)
        np.testing.assert_array_equal(result["sem", "m2"], 0.2)

    def test_match_ci_width_in_different_units(self) -> None:
        # Both endpoints are positive and finite. Squaring the SEM before
        # computing them would collapse one interval and overflow the other.
        scales = np.array([1e-200, 1e200])
        experiment = get_experiment_with_observations(
            observations=[[s, 1.0] for s in scales.tolist()],
            sems=[[s / 4, np.nan] for s in scales.tolist()],
        )
        data = extract_experiment_data(
            experiment=experiment, data_loader_config=DataLoaderConfig()
        )
        transform = LogY(config={"metrics": ["m1"], "match_ci_width": True})
        with np.errstate(all="raise"):
            result = transform.transform_experiment_data(data).observation_data

        # The common scale cancels in the log of the endpoint ratio.
        z = 1.959963984540054
        width = math.log((1 + z / 4) / (1 - z / 4))
        np.testing.assert_allclose(result["mean", "m1"], np.log(scales))
        np.testing.assert_allclose(result["sem", "m1"], width / (2 * z))
        self.assertTrue(result["sem", "m2"].isna().all())

    def test_experiment_data_mixed_noise(self) -> None:
        # The transformed SEM can be representable even if its square isn't.
        experiment = get_experiment_with_observations(
            observations=[[1.0, 1e-200], [1.0, 1.0], [1.0, 2.0]],
            sems=[[1e-200, 1e200], [0.0, 1e-9], [np.nan, np.nan]],
        )
        data = extract_experiment_data(
            experiment=experiment, data_loader_config=DataLoaderConfig()
        )
        transform = LogY(config={"metrics": ["m1", "m2"]})
        with np.errstate(all="raise"):
            result = transform.transform_experiment_data(data).observation_data

        np.testing.assert_allclose(result["sem", "m1"], [1e-200, 0.0, np.nan], atol=0)
        # log(1 + 10**800) rounds to 800 log(10).
        np.testing.assert_allclose(
            result["sem", "m2"],
            [math.sqrt(800 * math.log(10)), 1e-9, np.nan],
            atol=0,
        )
        np.testing.assert_allclose(
            result["mean", "m2"],
            [-600 * math.log(10), -5e-19, math.log(2)],
            atol=0,
        )

    def test_transform_experiment_data(self) -> None:
        # For m1: means are [1.0, 1.0], variances are [0.25, 0.25]
        m1_var = 0.25
        m1_mean = 1.0
        expected_m1_mean = np.log(m1_mean) - 0.5 * np.log(1 + m1_var / (m1_mean**2))
        expected_m1_var = np.log(1 + m1_var / (m1_mean**2))

        # For m2: means are [2.0, 3.0], variances are [1.0, 2.25]
        m2_mean_0 = 2.0
        m2_var_0 = 1.0
        expected_m2_mean_0 = np.log(m2_mean_0) - 0.5 * np.log(
            1 + m2_var_0 / (m2_mean_0**2)
        )
        expected_m2_var_0 = np.log(1 + m2_var_0 / (m2_mean_0**2))

        m2_mean_1 = 3.0
        m2_var_1 = 2.25
        expected_m2_mean_1 = np.log(m2_mean_1) - 0.5 * np.log(
            1 + m2_var_1 / (m2_mean_1**2)
        )
        expected_m2_var_1 = np.log(1 + m2_var_1 / (m2_mean_1**2))

        self._base_test_transform_experiment_data(
            config={"metrics": ["m1", "m2"]},
            observations=[[1.0, 2.0], [1.0, 3.0]],
            sems=[[0.5, 1.0], [0.5, 1.5]],
            expected_m1_means=np.array([expected_m1_mean, expected_m1_mean]),
            expected_m1_sems=np.array(
                [np.sqrt(expected_m1_var), np.sqrt(expected_m1_var)]
            ),
            expected_m2_means=np.array([expected_m2_mean_0, expected_m2_mean_1]),
            expected_m2_sems=np.array(
                [np.sqrt(expected_m2_var_0), np.sqrt(expected_m2_var_1)]
            ),
        )

    def test_transform_experiment_data_with_match_ci_width(self) -> None:
        # m1 should be transformed using match_ci_width
        expected_m1_mean, expected_m1_var = match_ci_width(
            mean=np.array([1.0]),
            sem=None,
            variance=np.array([0.25]),
            transform=np.log,
        )

        self._base_test_transform_experiment_data(
            config={"metrics": ["m1"], "match_ci_width": True},
            observations=[[1.0, 2.0]],
            sems=[[0.5, 1.0]],
            expected_m1_means=expected_m1_mean,
            expected_m1_sems=np.sqrt(expected_m1_var),
            expected_m2_means=np.array([2.0]),  # m2 should remain unchanged
            expected_m2_sems=np.array([1.0]),
        )

    def test_transform_experiment_data_with_all_nan_sems(self) -> None:
        # When SEM is NaN, the transform should use zero variance
        self._base_test_transform_experiment_data(
            config={"metrics": ["m1", "m2"]},
            observations=[[1.0, 2.0], [np.e, 3.0]],
            sems=[[np.nan, np.nan], [np.nan, np.nan]],
            expected_m1_means=np.array([0.0, 1.0]),  # log([1.0, e]) = [0.0, 1.0]
            expected_m1_sems=np.array([np.nan, np.nan]),
            expected_m2_means=np.log(np.array([2.0, 3.0])),
            expected_m2_sems=np.array([np.nan, np.nan]),
        )

    @mock_botorch_optimize
    def test_gen_with_log_y_transform(self) -> None:
        observations = [[1.0, 2.0], [1.0, 3.0]]
        experiment = get_experiment_with_observations(
            observations=observations, scalarized=True
        )
        generator = BoTorchGenerator()
        adapter = TorchAdapter(
            experiment=experiment,
            generator=generator,
            transforms=[LogY],
            transform_configs={
                "LogY": {"metrics": ["m1", "m2"]},
            },
        )
        adapter.gen(n=1)
        # Check that model training data is log-transformed.
        model = generator.surrogate.model
        self.assertAllClose(
            model.train_targets, torch.tensor(observations, dtype=torch.float64).log().T
        )


class LogNormTest(TestCase):
    def test_lognorm_to_norm(self) -> None:
        # Test with variance (diagonal elements only)
        mu_ln = np.ones(3)
        var_ln = mu_ln * (np.exp(1) - 1)
        mu_n, var_n = lognorm_to_norm(mu_ln, var_ln)
        self.assertTrue(np.allclose(mu_n, -0.5 * np.ones_like(mu_n)))
        self.assertTrue(np.allclose(var_n, np.ones(3)))

    def test_norm_to_lognorm(self) -> None:
        # Test with variance (diagonal elements only)
        mu_n = np.asarray(-0.5 * np.ones(3))
        var_n = np.ones(3)
        mu_ln, var_ln = norm_to_lognorm(mu_n, var_n)
        self.assertTrue(np.allclose(mu_ln, np.ones(3)))
        self.assertTrue(np.allclose(var_ln, (np.exp(1) - 1) * np.ones(3)))

    def test_small_relative_variance(self) -> None:
        for dtype, variance in ((np.float32, 1e-9), (np.float64, 1e-20)):
            with self.subTest(dtype=dtype):
                mean = np.ones(1, dtype=dtype)
                noise = np.array([variance], dtype=dtype)
                # Check each direction independently. An absolute tolerance
                # would let zero pass for these variances.
                log_mean, log_var = lognorm_to_norm(mean, noise)
                expected = math.log1p(variance)
                np.testing.assert_allclose(log_mean, -expected / 2, rtol=2e-6, atol=0)
                np.testing.assert_allclose(log_var, expected, rtol=2e-6, atol=0)

                _, restored = norm_to_lognorm(np.zeros_like(mean), noise)
                np.testing.assert_allclose(
                    restored,
                    math.expm1(variance) * math.exp(variance),
                    rtol=2e-6,
                    atol=0,
                )

    def test_finite_moments_with_extreme_scales(self) -> None:
        # The squared means, and in the last case the relative variance,
        # are outside the range of float64.
        means = np.array([1e200, 1e-200, 1e-200])
        variances = np.array([1e300, 1e-300, 1e100])
        expected = np.array([1e-100, 100 * math.log(10), 500 * math.log(10)])
        with np.errstate(all="raise"):
            log_means, log_vars = lognorm_to_norm(means, variances)
            restored_means, restored_vars = norm_to_lognorm(log_means, log_vars)
        np.testing.assert_allclose(log_vars, expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(log_means, np.log(means) - expected / 2, rtol=1e-12)
        np.testing.assert_allclose(restored_means, means, rtol=1e-12, atol=0)
        np.testing.assert_allclose(restored_vars, variances, rtol=1e-12, atol=0)

    def test_prediction_variance_with_extreme_exponents(self) -> None:
        # The first variance is 1 - exp(-800). In the second prediction
        # exp(2 * mean) overflows but its product with the noise is finite.
        with np.errstate(all="raise"):
            means, variances = norm_to_lognorm(
                np.array([-800.0, 400.0]), np.array([800.0, 1e-100])
            )
        np.testing.assert_allclose(means, [math.exp(-400), math.exp(400)])
        np.testing.assert_allclose(
            variances, [1.0, math.exp(800 - 100 * math.log(10))], rtol=1e-12
        )

    def test_zero_and_unknown_noise_at_extreme_scales(self) -> None:
        means = np.array([1e-200, 1e200, 1e200, 1.0])
        variances = np.array([0.0, 0.0, np.nan, 1e-20])
        with np.errstate(all="raise"):
            log_means, log_vars = lognorm_to_norm(means, variances)
            np.testing.assert_allclose(log_means[:3], np.log(means[:3]))
            np.testing.assert_allclose(log_vars, variances, atol=0)
            restored_means, restored_vars = norm_to_lognorm(log_means, log_vars)
        np.testing.assert_allclose(restored_means, means, atol=0)
        np.testing.assert_allclose(restored_vars, variances, atol=0)

    def test_subnormal_log_variance(self) -> None:
        # The mean correction can round away while the variance still
        # carries enough precision to recover the original unit variance.
        means = np.array([1e154, 1e155])
        with np.errstate(all="raise"):
            log_means, log_vars = lognorm_to_norm(means, np.ones_like(means))
            restored_means, restored_vars = norm_to_lognorm(log_means, log_vars)

        np.testing.assert_allclose(log_vars, [1e-308, 1e-310], atol=0, rtol=1e-12)
        np.testing.assert_allclose(restored_means, means, rtol=1e-12)
        np.testing.assert_allclose(restored_vars, np.ones_like(means), rtol=1e-12)
