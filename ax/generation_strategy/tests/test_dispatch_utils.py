#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from ax.generation_strategy.dispatch_utils import calculate_num_initialization_trials
from ax.utils.common.testutils import TestCase


class TestDispatchUtils(TestCase):
    def test_calculate_num_initialization_trials(self) -> None:
        for parameters, trials, batch, expected in [
            (2, None, True, 1),
            (2, None, False, 5),
            (10, None, False, 20),
            (10, 200, False, 20),
            (10, 50, False, 10),
            (10, 10, False, 5),
        ]:
            with self.subTest(parameters=parameters, trials=trials, batch=batch):
                self.assertEqual(
                    calculate_num_initialization_trials(
                        num_tunable_parameters=parameters,
                        num_trials=trials,
                        use_batch_trials=batch,
                    ),
                    expected,
                )
