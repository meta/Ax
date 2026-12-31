#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


# Used by the internal AxSweep integration.
DEFAULT_BAYESIAN_CONCURRENCY: int = 3
MAX_DISCRETE_ENUMERATIONS_MIXED: int = 65


def calculate_num_initialization_trials(
    num_tunable_parameters: int,
    num_trials: int | None,
    use_batch_trials: bool = False,
) -> int:
    """
    Applies rules from high to low priority
     - 1 for batch trials.
     - At least 5
     - At most 1/5th of num_trials.
     - Twice the number of tunable parameters
    """
    if use_batch_trials:
        return 1

    ret = 2 * num_tunable_parameters
    if num_trials is not None:
        ret = min(ret, num_trials // 5)
    return max(ret, 5)


def get_derelativize_config(
    derelativize_with_raw_status_quo: bool,
) -> dict[str, dict[str, bool]]:
    """Configure the transforms that need to use the raw status quo."""
    if not derelativize_with_raw_status_quo:
        return {}
    return {
        "Derelativize": {"use_raw_status_quo": True},
        "Winsorize": {"derelativize_with_raw_status_quo": True},
        "BilogY": {"derelativize_with_raw_status_quo": True},
    }
