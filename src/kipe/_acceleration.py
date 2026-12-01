"""Run SciPy acceleration with a fixed budget of map evaluations."""

import logging
from collections.abc import Callable

import numpy as np
from scipy.optimize import anderson

from kipe._types import NDArray_f64
from kipe.options import AccelerationOptions

logger = logging.getLogger(__name__)


class InvalidAccelerationPoint(Exception):
    """The map cannot be evaluated at the proposed input."""


class _EvaluationBudgetReached(Exception):
    """The requested number of successful map evaluations has been reached."""


class InvalidAccelerationMapOutput(ValueError):
    """The acceleration map returned a NaN or infinity."""


def run_acceleration(
    evaluate_map: Callable[[NDArray_f64], NDArray_f64],
    initial_point: NDArray_f64,
    options: AccelerationOptions,
    evaluations: int,
) -> None:
    """Run a fixed-point map x = G(x) for a fixed budget of successful evaluations.

    SciPy's Anderson method selects each input after the initial one. If it
    proposes an inadmissible input after a successful evaluation, restart from
    that evaluation's output with fresh acceleration history.

    Args:
        evaluate_map: Callable returning G(x); raises InvalidAccelerationPoint when x
        is inadmissible.
        initial_point: First input vector supplied to the map.
        options: Anderson memory and regularization settings.
        evaluations: Number of successful map calls, including the initial input.

    Raises:
        InvalidAccelerationPoint: If the initial input or fallback input is inadmissible.
        ValueError: If the map returns a nonfinite output.
    """
    successful_evaluations = 0
    last_map_output: NDArray_f64 | None = None

    def compute_residual(input_vector: NDArray_f64) -> NDArray_f64:
        """Compute the residual r(x) = G(x) - x for the given input vector.

        Args:
            input_vector: The input vector x at which to evaluate the residual.

        Returns:
            The residual vector r(x).

        Raises:
            InvalidAccelerationPoint: If the input vector is inadmissible.
            ValueError: If the map returns a nonfinite output.
        """

        nonlocal successful_evaluations, last_map_output

        if last_map_output is not None and np.allclose(input_vector, last_map_output):
            # If the proposed input is identical to the last successful output, return
            # zero residual.
            return np.zeros_like(input_vector)

        if not np.all(np.isfinite(input_vector)):
            raise InvalidAccelerationPoint
        map_output = evaluate_map(input_vector)

        if not np.all(np.isfinite(map_output)):
            raise InvalidAccelerationMapOutput
        last_map_output = map_output.copy()
        successful_evaluations += 1

        # Stop inside the evaluation to avoid an extra expensive map call or an unused step.
        if successful_evaluations == evaluations:
            raise _EvaluationBudgetReached

        return map_output - input_vector

    next_input = initial_point.copy()
    while successful_evaluations < evaluations:
        evaluations_before_restart = successful_evaluations
        try:
            anderson(
                compute_residual,
                next_input,
                alpha=1,
                M=options.memory,
                w0=options.regularization,
                iter=evaluations,
                maxiter=evaluations + 1,
                line_search=None,
            )
        except _EvaluationBudgetReached:
            return
        except InvalidAccelerationPoint:
            if last_map_output is None or successful_evaluations == evaluations_before_restart:
                raise
            logger.warning("invalid acceleration extrapolation; using the unaccelerated output")
        # On an invalid input, restart from the last ordinary output with fresh history.
        # At an exact root SciPy returns early; continue to honor the evaluation budget.
        assert last_map_output is not None
        next_input = last_map_output.copy()
