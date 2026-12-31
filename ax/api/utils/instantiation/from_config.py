# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict


from decimal import Context, Decimal, localcontext
from typing import cast

import numpy as np
from ax.api.configs import (
    ChoiceParameterConfig,
    DerivedParameterConfig,
    RangeParameterConfig,
)
from ax.core.parameter import (
    ChoiceParameter,
    DerivedParameter,
    FixedParameter,
    MAX_VALUES_CHOICE_PARAM,
    Parameter,
    ParameterType as CoreParameterType,
    RangeParameter,
)
from ax.core.types import TParamValue
from ax.exceptions.core import UserInputError


def parameter_from_config(
    config: RangeParameterConfig | ChoiceParameterConfig | DerivedParameterConfig,
) -> Parameter:
    """
    Create a RangeParameter, ChoiceParameter, FixedParameter or DerivedParameter
    from a ParameterConfig.
    """

    if isinstance(config, RangeParameterConfig):
        lower, upper = config.bounds

        # TODO[mpolson64] Add support for RangeParameterConfig.step_size native to
        # RangeParameter instead of converting to ChoiceParameter
        if (step_size := config.step_size) is not None:
            if not (config.scaling == "linear" or config.scaling is None):
                raise UserInputError(
                    "Non-linear parameter scaling is not supported when using "
                    "step_size."
                )

            remainder = (upper - lower) % step_size
            # Use tolerance-based comparison to handle floating point precision issues
            if not np.isclose(remainder, 0) and not np.isclose(remainder, step_size):
                raise UserInputError(
                    "The range of the parameter must be evenly divisible by the "
                    "step size."
                )

            step_count = (upper - lower) / step_size
            # The choice count is the rounded step count plus the lower endpoint.
            if step_count >= MAX_VALUES_CHOICE_PARAM - 0.5:
                raise UserInputError(
                    f"A stepped range supports at most {MAX_VALUES_CHOICE_PARAM} "
                    "choices. Increase the step size or narrow the bounds."
                )

            indices = range(round(step_count) + 1)
            parameter_type = _parameter_type_converter(config.parameter_type)
            is_int = parameter_type == CoreParameterType.INT
            values: list[TParamValue]
            if is_int and lower == int(lower) and step_size == int(step_size):
                int_lower, int_step = int(lower), int(step_size)
                values = [int_lower + i * int_step for i in indices]
            else:
                d_lower, d_step = Decimal(str(lower)), Decimal(str(step_size))
                convert = int if is_int else float
                # Cover the decimal exponent span of finite floats (-324 to 308)
                # plus the digits needed for multiplication by the step index.
                with localcontext(Context(prec=650)):
                    values = [convert(d_lower + i * d_step) for i in indices]
            return ChoiceParameter(
                name=config.name,
                parameter_type=parameter_type,
                values=values,
                is_ordered=True,
            )

        return RangeParameter(
            name=config.name,
            parameter_type=_parameter_type_converter(config.parameter_type),
            lower=lower,
            upper=upper,
            log_scale=config.scaling == "log",
        )
    elif isinstance(config, DerivedParameterConfig):
        return DerivedParameter(
            name=config.name,
            parameter_type=_parameter_type_converter(config.parameter_type),
            expression_str=config.expression_str,
        )
    else:
        # If there is only one value, create a FixedParameter instead of a
        # ChoiceParameter
        if len(config.values) == 1:
            return FixedParameter(
                name=config.name,
                parameter_type=_parameter_type_converter(config.parameter_type),
                value=config.values[0],
                dependents=cast(
                    dict[TParamValue, list[str]] | None,
                    config.dependent_parameters,
                ),
            )

        return ChoiceParameter(
            name=config.name,
            parameter_type=_parameter_type_converter(config.parameter_type),
            values=cast(list[TParamValue], config.values),
            is_ordered=config.is_ordered,
            log_scale=config.log_scale,
            dependents=cast(
                dict[TParamValue, list[str]] | None,
                config.dependent_parameters,
            ),
            sort_values=config.parameter_type != "str",  # Matches default behavior.
        )


def _parameter_type_converter(parameter_type: str) -> CoreParameterType:
    """
    Convert from an API ParameterType to a core Ax ParameterType.
    """

    if parameter_type == "bool":
        return CoreParameterType.BOOL
    elif parameter_type == "float":
        return CoreParameterType.FLOAT
    elif parameter_type == "int":
        return CoreParameterType.INT
    elif parameter_type == "str":
        return CoreParameterType.STRING
    else:
        raise UserInputError(f"Unsupported parameter type {parameter_type}.")
